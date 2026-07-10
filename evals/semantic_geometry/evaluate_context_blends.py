"""Evaluate stable label/context embedding blends across prompt replicates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .datasets import DATASETS
from .metrics import evaluate_layout
from .providers import EmbeddingConfig, load_embeddings


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "output/semantic-geometry/context-blends"
CACHE = ROOT / "output/semantic-geometry/cache"
CONTEXT_FILES = {
    "replicate_1": ROOT / "output/semantic-geometry/ai-context/descriptions-all-complete.json",
    "replicate_2": ROOT / "output/semantic-geometry/ai-context/descriptions-all-complete-r2.json",
}
CONFIGS = (
    EmbeddingConfig("openai", "text-embedding-3-small", 1536),
    EmbeddingConfig("openai", "text-embedding-3-large", 1024),
)
LABEL_WEIGHTS = (0.0, 0.25, 0.50, 0.75, 1.0)


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("Cannot blend a zero embedding vector.")
    return vectors / norms


def load_contexts() -> dict[str, dict[str, dict[str, str]]]:
    contexts: dict[str, dict[str, dict[str, str]]] = {}
    for replicate, path in CONTEXT_FILES.items():
        payload = json.loads(path.read_text(encoding="utf-8"))["datasets"]
        contexts[replicate] = {
            dataset_name: {
                term["label"]: term["description"]
                for term in record["terms"]
            }
            for dataset_name, record in payload.items()
        }
    return contexts


def main() -> None:
    contexts = load_contexts()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for config_index, config in enumerate(CONFIGS, start=1):
        texts = list(dict.fromkeys(
            [term.label for dataset in DATASETS for term in dataset.terms]
            + [
                f"{term.label}: {contexts[replicate][dataset.name][term.label]}"
                for replicate in contexts
                for dataset in DATASETS
                for term in dataset.terms
            ]
        ))
        print(
            f"[{config_index}/{len(CONFIGS)}] {config.key}: {len(texts)} unique label/context inputs",
            flush=True,
        )
        vectors = load_embeddings(
            config,
            texts,
            cache_dir=CACHE,
            env_path=ROOT / ".env",
        )
        by_text = {
            text: np.asarray(vector, dtype=float)
            for text, vector in zip(texts, vectors, strict=True)
        }
        for replicate in contexts:
            for dataset in DATASETS:
                bare = normalize_rows(np.vstack([by_text[term.label] for term in dataset.terms]))
                contextual = normalize_rows(np.vstack([
                    by_text[f"{term.label}: {contexts[replicate][dataset.name][term.label]}"]
                    for term in dataset.terms
                ]))
                for label_weight in LABEL_WEIGHTS:
                    blended = normalize_rows(
                        label_weight * bare + (1.0 - label_weight) * contextual
                    )
                    evaluation = evaluate_layout(
                        dataset,
                        blended,
                        "centered_angular",
                        min_cluster_silhouette=0.10,
                    )
                    rows.append({
                        "replicate": replicate,
                        "provider": config.provider,
                        "model": config.model,
                        "embedding_dimensions": config.dimensions,
                        "config_key": config.key,
                        "label_weight": label_weight,
                        "context_weight": 1.0 - label_weight,
                        **evaluation.metrics,
                    })

    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUTPUT / "metrics.csv", index=False)
    structured = metrics[metrics["expected_structure"]]
    grouping = [
        "replicate",
        "provider",
        "model",
        "embedding_dimensions",
        "config_key",
        "label_weight",
        "context_weight",
    ]
    summary = structured.groupby(grouping).agg(
        dataset_count=("dataset", "nunique"),
        mean_overall=("overall_score", "mean"),
        worst_overall=("overall_score", "min"),
        mean_pair_auc=("pair_auc", "mean"),
        mean_adjusted_rand=("adjusted_rand", "mean"),
        mean_neighbor_preservation=("neighbor_preservation_at_3", "mean"),
    ).reset_index()
    noise = metrics[~metrics["expected_structure"]].groupby(grouping).agg(
        unstructured_score=("unstructured_score", "mean"),
        unstructured_cluster_count=("cluster_count", "mean"),
    ).reset_index()
    summary = summary.merge(noise, on=grouping, how="left")
    summary["robust_score"] = (
        0.65 * summary["mean_overall"]
        + 0.25 * summary["worst_overall"]
        + 0.10 * summary["unstructured_score"]
    )
    summary.sort_values(
        ["replicate", "robust_score"],
        ascending=[True, False],
        inplace=True,
    )
    summary.to_csv(OUTPUT / "summary.csv", index=False)

    aggregate_grouping = [
        "provider",
        "model",
        "embedding_dimensions",
        "config_key",
        "label_weight",
        "context_weight",
    ]
    aggregate = summary.groupby(aggregate_grouping).agg(
        replicate_count=("replicate", "nunique"),
        mean_robust=("robust_score", "mean"),
        worst_replicate_robust=("robust_score", "min"),
        robust_std=("robust_score", "std"),
        mean_overall=("mean_overall", "mean"),
        mean_pair_auc=("mean_pair_auc", "mean"),
        mean_adjusted_rand=("mean_adjusted_rand", "mean"),
        mean_neighbor_preservation=("mean_neighbor_preservation", "mean"),
        worst_dataset_overall=("worst_overall", "min"),
        mean_unstructured_score=("unstructured_score", "mean"),
    ).reset_index()
    aggregate["replicate_robustness"] = (
        0.60 * aggregate["mean_robust"]
        + 0.30 * aggregate["worst_replicate_robust"]
        + 0.10 * aggregate["mean_unstructured_score"]
    )
    aggregate.sort_values(
        ["replicate_robustness", "mean_robust"],
        ascending=False,
        inplace=True,
    )
    aggregate.insert(0, "rank", range(1, len(aggregate) + 1))
    aggregate.to_csv(OUTPUT / "aggregate.csv", index=False)
    print(f"Wrote {len(metrics)} metric rows to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
