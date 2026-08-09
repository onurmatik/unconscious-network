"""Run the multilingual semantic-geometry benchmark.

Usage:
    .venv/bin/python -m evals.semantic_geometry.evaluate \
        --providers openai,cohere --profile full --feature-study
"""

from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .datasets import DATASETS, EvalDataset, EvalTerm
from .metrics import GEOMETRY_METHODS, evaluate_layout, feature_variants
from .providers import EmbeddingConfig, configs_for_profile, load_embeddings


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "output/semantic-geometry/latest"
DEFAULT_CACHE = ROOT / "output/semantic-geometry/cache"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--providers", default="openai,cohere")
    parser.add_argument("--profile", choices=("core", "full"), default="core")
    parser.add_argument(
        "--geometry",
        choices=("current", "all"),
        default="all",
        help="current evaluates the raw cosine layout target; all compares distance transforms.",
    )
    parser.add_argument("--feature-study", action="store_true")
    parser.add_argument(
        "--cluster-thresholds",
        default="0.08",
        help="Comma-separated minimum silhouette values; pass several for a threshold sweep.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--dataset", action="append", dest="datasets")
    parser.add_argument(
        "--ai-context-file",
        type=Path,
        help="Use saved application-generated descriptions as the only input mode.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    providers = [value.strip() for value in args.providers.split(",") if value.strip()]
    configs = configs_for_profile(args.profile, providers)
    datasets = select_datasets(args.datasets)
    if args.ai_context_file:
        datasets = apply_ai_context(datasets, args.ai_context_file)
    geometry_methods = ("raw_cosine",) if args.geometry == "current" else GEOMETRY_METHODS
    cluster_thresholds = tuple(
        float(value.strip())
        for value in args.cluster_thresholds.split(",")
        if value.strip()
    )
    if not cluster_thresholds or any(value < 0.0 or value >= 1.0 for value in cluster_thresholds):
        raise SystemExit("Cluster thresholds must be within [0, 1).")
    args.output.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    layouts: list[dict[str, object]] = []
    for position, config in enumerate(configs, start=1):
        active_datasets = [
            dataset for dataset in datasets if config.supports_language(dataset.language)
        ]
        texts = ordered_unique(
            text
            for dataset in active_datasets
            for input_mode in dataset.input_modes
            for text in dataset.texts(input_mode)
        )
        print(
            f"[{position}/{len(configs)}] {config.key}: "
            f"{len(active_datasets)} datasets, {len(texts)} unique inputs",
            flush=True,
        )
        vectors = load_embeddings(
            config,
            texts,
            cache_dir=args.cache,
            env_path=ROOT / ".env",
        )
        vector_by_text = {
            text: np.asarray(vector, dtype=float)
            for text, vector in zip(texts, vectors, strict=True)
        }
        run_config(
            config,
            active_datasets,
            vector_by_text,
            geometry_methods,
            cluster_thresholds,
            include_feature_study=args.feature_study and is_feature_reference(config),
            rows=rows,
            layouts=layouts,
        )

    metrics = pd.DataFrame(rows)
    metrics.sort_values(
        [
            "provider",
            "model",
            "embedding_dimensions",
            "input_type",
            "dataset",
            "input_mode",
            "feature_method",
            "geometry_method",
            "cluster_min_silhouette",
        ],
        inplace=True,
        kind="stable",
    )
    metrics.to_csv(args.output / "metrics.csv", index=False)
    summary = summarize(metrics)
    summary.to_csv(args.output / "summary.csv", index=False)
    with gzip.open(args.output / "layouts.json.gz", "wt", encoding="utf-8") as handle:
        json.dump(layouts, handle, ensure_ascii=False, separators=(",", ":"))
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "profile": args.profile,
        "providers": providers,
        "geometry_methods": list(geometry_methods),
        "cluster_thresholds": list(cluster_thresholds),
        "feature_study": args.feature_study,
        "ai_context_file": str(args.ai_context_file) if args.ai_context_file else "",
        "dataset_count": len(datasets),
        "datasets": [
            {
                "name": dataset.name,
                "family": dataset.family,
                "language": dataset.language,
                "size": dataset.size,
                "input_modes": list(dataset.input_modes),
                "expected_structure": dataset.expected_structure,
                "notes": dataset.notes,
            }
            for dataset in datasets
        ],
        "configs": [asdict(config) | {"key": config.key} for config in configs],
        "row_count": len(metrics),
        "official_sources": [
            "https://developers.openai.com/api/reference/resources/embeddings",
            "https://developers.openai.com/api/docs/models/text-embedding-3-large",
            "https://docs.cohere.com/docs/cohere-embed",
            "https://docs.cohere.com/v1/docs/embeddings",
        ],
    }
    (args.output / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(metrics)} metric rows to {args.output}", flush=True)


def run_config(
    config: EmbeddingConfig,
    datasets: list[EvalDataset],
    vector_by_text: dict[str, np.ndarray],
    geometry_methods: tuple[str, ...],
    cluster_thresholds: tuple[float, ...],
    *,
    include_feature_study: bool,
    rows: list[dict[str, object]],
    layouts: list[dict[str, object]],
) -> None:
    for dataset in datasets:
        for input_mode in dataset.input_modes:
            texts = dataset.texts(input_mode)
            vectors = np.vstack([vector_by_text[text] for text in texts])
            variants = feature_variants(vectors, include_feature_study)
            for feature_method, feature_vectors in variants.items():
                methods = geometry_methods if feature_method == "identity" else ("centered_angular",)
                for geometry_method in methods:
                    for cluster_threshold in cluster_thresholds:
                        evaluation = evaluate_layout(
                            dataset,
                            feature_vectors,
                            geometry_method,
                            min_cluster_silhouette=cluster_threshold,
                        )
                        row = {
                            "provider": config.provider,
                            "model": config.model,
                            "embedding_dimensions": config.dimensions,
                            "input_type": config.input_type or "default",
                            "config_key": config.key,
                            "input_mode": input_mode,
                            "feature_method": feature_method,
                            "feature_dimensions": feature_vectors.shape[1],
                            "size_band": size_band(dataset.size),
                            **evaluation.metrics,
                        }
                        row_id = f"layout-{len(layouts):06d}"
                        row["layout_id"] = row_id
                        rows.append(row)
                        layouts.append(
                            {
                                "layout_id": row_id,
                                "config_key": config.key,
                                "dataset": dataset.name,
                                "input_mode": input_mode,
                                "feature_method": feature_method,
                                "geometry_method": geometry_method,
                                "cluster_min_silhouette": cluster_threshold,
                                "labels": [term.label for term in dataset.terms],
                                "groups": dataset.groups,
                                "coordinates": evaluation.coordinates.round(10).tolist(),
                                "predicted_clusters": evaluation.predicted_clusters.tolist(),
                            }
                        )


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    identity = metrics[metrics["feature_method"] == "identity"].copy()
    grouping = [
        "provider",
        "model",
        "embedding_dimensions",
        "input_type",
        "config_key",
        "input_mode",
        "geometry_method",
        "feature_method",
        "cluster_min_silhouette",
    ]
    structured = identity[identity["expected_structure"]]
    aggregate = structured.groupby(grouping, dropna=False).agg(
        dataset_count=("dataset", "nunique"),
        mean_overall=("overall_score", "mean"),
        worst_overall=("overall_score", "min"),
        mean_semantic=("semantic_score", "mean"),
        mean_visual=("visual_score", "mean"),
        mean_pair_auc=("pair_auc", "mean"),
        mean_purity_at_1=("purity_at_1", "mean"),
        mean_purity_at_3=("purity_at_3", "mean"),
        mean_adjusted_rand=("adjusted_rand", "mean"),
        mean_neighbor_preservation=("neighbor_preservation_at_3", "mean"),
        mean_projection_stress=("projection_stress", "mean"),
    ).reset_index()

    unstructured = identity[~identity["expected_structure"]]
    noise_grouping = [column for column in grouping if column != "input_mode"]
    noise = unstructured.groupby(noise_grouping, dropna=False).agg(
        unstructured_score=("unstructured_score", "mean"),
        unstructured_cluster_count=("cluster_count", "mean"),
    ).reset_index()
    # The deliberately meaningless set has no contextual description. Reuse
    # its bare-input false-cluster check for both input-mode summaries so the
    # contextual rows are not rewarded or penalized merely for lacking a
    # duplicate nonsense dataset.
    summary = aggregate.merge(noise, how="left", on=noise_grouping)
    summary["unstructured_score"] = summary["unstructured_score"].fillna(0.5)
    summary["robust_score"] = (
        0.65 * summary["mean_overall"]
        + 0.25 * summary["worst_overall"]
        + 0.10 * summary["unstructured_score"]
    )
    summary.sort_values(
        ["robust_score", "mean_overall"],
        ascending=[False, False],
        inplace=True,
        kind="stable",
    )
    summary.insert(0, "rank", range(1, len(summary) + 1))
    return summary


def select_datasets(names: list[str] | None) -> list[EvalDataset]:
    if not names:
        return list(DATASETS)
    selected = [dataset for dataset in DATASETS if dataset.name in set(names)]
    missing = sorted(set(names) - {dataset.name for dataset in selected})
    if missing:
        raise SystemExit(f"Unknown datasets: {', '.join(missing)}")
    return selected


def apply_ai_context(datasets: list[EvalDataset], path: Path) -> list[EvalDataset]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    saved = payload.get("datasets", {})
    contextual: list[EvalDataset] = []
    for dataset in datasets:
        record = saved.get(dataset.name)
        if not record:
            continue
        saved_terms = record.get("terms", [])
        description_by_label = {
            str(term.get("label")): str(term.get("description") or "")
            for term in saved_terms
        }
        expected_labels = [term.label for term in dataset.terms]
        if set(description_by_label) != set(expected_labels):
            raise ValueError(f"AI context labels do not match {dataset.name}.")
        contextual.append(
            EvalDataset(
                name=dataset.name,
                family=dataset.family,
                language=dataset.language,
                terms=tuple(
                    EvalTerm(
                        label=term.label,
                        group=term.group,
                        description=description_by_label[term.label],
                    )
                    for term in dataset.terms
                ),
                expected_structure=dataset.expected_structure,
                input_modes=("ai_contextual",),
                notes=dataset.notes,
            )
        )
    if not contextual:
        raise ValueError("The AI context file did not match any selected datasets.")
    return contextual


def ordered_unique(values) -> list[str]:
    return list(dict.fromkeys(values))


def is_feature_reference(config: EmbeddingConfig) -> bool:
    return (
        (config.model == "text-embedding-3-small" and config.dimensions == 1536)
        or (config.model == "text-embedding-3-large" and config.dimensions == 3072)
        or (config.model == "embed-v4.0" and config.dimensions == 1536 and config.input_type == "clustering")
        or config.model in {"embed-multilingual-v3.0", "embed-english-v3.0"}
    )


def size_band(size: int) -> str:
    if size <= 8:
        return "small_4_8"
    if size <= 16:
        return "medium_9_16"
    return "large_17_plus"


if __name__ == "__main__":
    main()
