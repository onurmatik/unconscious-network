"""Build and execute the semantic-geometry evaluation notebook."""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "docs/semantic-geometry-evaluation.ipynb"


def markdown(value: str):
    return nbformat.v4.new_markdown_cell(dedent(value).strip())


def code(value: str):
    return nbformat.v4.new_code_cell(dedent(value).strip())


def build_notebook():
    cells = [
        markdown(
            """
            # Semantic geometry evaluation

            **Decision:** use Cohere `embed-multilingual-v3.0` at its fixed 1024 dimensions with
            `input_type=clustering` as the one-size embedding path. Keep set-centered angular distance,
            deterministic classical MDS, and a minimum accepted cluster silhouette of `0.08`.

            AI helper descriptions must have exact label coverage, be non-empty, short, single-sense,
            cross-lingually consistent, and neutral for unknown tokens. Hand-selecting embedding axes or
            blending separate bare-label vectors into contextual vectors is not reliable enough for production.
            """
        ),
        markdown(
            """
            ## Context and methods

            The benchmark contains 16 human-reviewed sets spanning English, Turkish, mixed-language labels,
            public figures, historical events, ambiguous words, small sets, and invented tokens. The final
            provider comparison repeats the application's real AI-description path three independent times;
            each replicate contains all 16 sets and 322 element rows (318 unique input strings).

            `robust_score = 0.65 × mean_overall + 0.25 × worst_overall + 0.10 × nonsense_pass`.
            `replicate_robustness = 0.60 × mean_robust + 0.30 × worst_replicate + 0.10 × nonsense_pass`.
            Gold groups are evaluation aids, not claims that only one semantic reading is valid.
            """
        ),
        code(
            """
            from pathlib import Path
            import json
            import numpy as np
            import pandas as pd
            import matplotlib.pyplot as plt
            from IPython.display import Image, display
            from evals.semantic_geometry.datasets import DATASETS

            ROOT = Path.cwd()
            assert (ROOT / "manage.py").exists(), "Run from the repository root."
            OUT = ROOT / "output/semantic-geometry"

            full_metrics = pd.read_csv(OUT / "full/metrics.csv")
            full_summary = pd.read_csv(OUT / "full/summary.csv")
            production_metrics = pd.read_csv(OUT / "production-threshold-sweep/metrics.csv")
            production_sweep = pd.read_csv(OUT / "production-threshold-sweep/summary.csv")
            before_metrics = pd.read_csv(OUT / "ai-context/eval/metrics.csv")
            context_blends = pd.read_csv(OUT / "context-blends/aggregate.csv")
            label_metrics = pd.read_csv(OUT / "label-layout/metrics.csv")
            label_summary = json.loads((OUT / "label-layout/summary.json").read_text())
            responsive_label_summary = pd.DataFrame(
                json.loads((OUT / "label-layout/responsive_summary.json").read_text())
            )

            replicate_sources = {
                "replicate_1": OUT / "production-threshold-sweep/summary.csv",
                "replicate_2": OUT / "production-threshold-r2/summary.csv",
                "replicate_3": OUT / "production-core-r3/summary.csv",
            }
            replicate_frames = []
            for replicate, path in replicate_sources.items():
                frame = pd.read_csv(path)
                frame = frame[frame.cluster_min_silhouette == 0.08].copy()
                frame["replicate"] = replicate
                replicate_frames.append(frame)
            replicate_summary = pd.concat(replicate_frames, ignore_index=True)

            finalists = [
                "cohere__embed-multilingual-v3.0__1024__clustering",
                "openai__text-embedding-3-large__1024",
                "openai__text-embedding-3-small__1536",
                "openai__text-embedding-3-large__3072",
                "cohere__embed-v4.0__1024__clustering",
            ]
            finalist_rows = replicate_summary[replicate_summary.config_key.isin(finalists)]
            provider_aggregate = finalist_rows.groupby("config_key").agg(
                replicates=("replicate", "nunique"),
                mean_robust=("robust_score", "mean"),
                worst_replicate=("robust_score", "min"),
                robust_std=("robust_score", "std"),
                mean_overall=("mean_overall", "mean"),
                mean_pair_auc=("mean_pair_auc", "mean"),
                mean_adjusted_rand=("mean_adjusted_rand", "mean"),
                mean_neighbor_preservation=("mean_neighbor_preservation", "mean"),
                worst_dataset=("worst_overall", "min"),
                nonsense_pass=("unstructured_score", "mean"),
            ).reset_index()
            provider_aggregate["replicate_robustness"] = (
                .60 * provider_aggregate.mean_robust
                + .30 * provider_aggregate.worst_replicate
                + .10 * provider_aggregate.nonsense_pass
            )
            provider_aggregate.sort_values("replicate_robustness", ascending=False, inplace=True)

            manifest = json.loads((OUT / "full/run_manifest.json").read_text())
            pd.DataFrame({
                "measure": ["datasets", "embedding configurations", "transform-grid rows", "production prompt replicates", "languages"],
                "value": [
                    len(manifest["datasets"]),
                    len(manifest["configs"]),
                    manifest["row_count"],
                    3,
                    ", ".join(sorted({d["language"] for d in manifest["datasets"]})),
                ],
            })
            """
        ),
        markdown("## One-size model choice"),
        code(
            """
            display(provider_aggregate[[
                "config_key", "replicate_robustness", "mean_robust", "worst_replicate",
                "robust_std", "mean_pair_auc", "mean_adjusted_rand",
                "mean_neighbor_preservation", "worst_dataset", "nonsense_pass"
            ]].round(4))

            fig, ax = plt.subplots(figsize=(10, 5.4))
            plot = provider_aggregate.iloc[::-1]
            colors = ["#0f766e" if "multilingual-v3.0" in key else "#94a3b8" for key in plot.config_key]
            ax.barh(plot.config_key.str.replace("__", " · ", regex=False), plot.replicate_robustness, color=colors)
            ax.set_xlim(0.76, 0.81)
            ax.set_xlabel("Replicate robustness (higher is better)")
            ax.set_title("Three production-context replicates · centered angular · threshold 0.08")
            ax.grid(axis="x", alpha=.2)
            plt.tight_layout()
            plt.show()
            """
        ),
        markdown(
            """
            Cohere multilingual v3/1024 ranks first across three independent production-description replicates.
            It has the highest pair AUC and strongest worst-dataset score while keeping nonsense as one cluster
            in every run. OpenAI large/1024 is the closest alternative; Cohere v4 is materially weaker here.
            """
        ),
        markdown("## Distance transforms: structured quality versus false structure"),
        code(
            """
            current = full_summary[
                (full_summary.config_key == "openai__text-embedding-3-small__1536")
                & (full_summary.input_mode == "contextual")
            ].copy().sort_values("robust_score", ascending=False)
            display(current[[
                "geometry_method", "robust_score", "mean_overall", "mean_pair_auc",
                "mean_adjusted_rand", "mean_projection_stress", "unstructured_score",
                "unstructured_cluster_count"
            ]].round(4))

            fig, ax = plt.subplots(figsize=(9, 5))
            colors = ["#dc2626" if score < 1 else "#0f766e" for score in current.unstructured_score]
            ax.bar(current.geometry_method, current.robust_score, color=colors)
            ax.tick_params(axis="x", rotation=35)
            ax.set_ylabel("Robust score")
            ax.set_title("Squared/cosine transforms score well on structure but hallucinate nonsense clusters")
            ax.grid(axis="y", alpha=.2)
            plt.tight_layout()
            plt.show()
            """
        ),
        markdown(
            """
            `d`, `log(d)`, and `d²` are monotone transforms, so they cannot improve nearest-neighbor ordering.
            They can still change MDS stress and linkage behavior. In this benchmark, squared centered distance
            creates six clusters in a flat nonsense set; centered angular keeps it as one cluster while preserving
            excellent structured-set scores.
            """
        ),
        markdown("## Cluster confidence threshold"),
        code(
            """
            eligible = production_sweep[production_sweep.unstructured_cluster_count.notna()]
            sweep = eligible.groupby("cluster_min_silhouette").agg(
                mean_robust=("robust_score", "mean"),
                best_robust=("robust_score", "max"),
                mean_ari=("mean_adjusted_rand", "mean"),
                mean_noise_pass=("unstructured_score", "mean"),
                false_cluster_configs=("unstructured_score", lambda values: int((values < 1).sum())),
            ).reset_index()
            display(sweep.round(4))

            fig, ax = plt.subplots(figsize=(8.5, 4.5))
            ax.plot(sweep.cluster_min_silhouette, sweep.mean_robust, marker="o", label="mean robust")
            ax.plot(sweep.cluster_min_silhouette, sweep.mean_ari, marker="o", label="mean ARI")
            ax.axvline(0.08, color="#0f766e", linestyle="--", label="recommended 0.08")
            ax.set_xlabel("Minimum accepted silhouette")
            ax.grid(alpha=.2)
            ax.legend()
            plt.tight_layout()
            plt.show()
            """
        ),
        markdown(
            """
            `0.08` is the production optimum. At `0.06`, most configurations hallucinate nonsense clusters.
            At `0.10`, real groups in global history, mixed living things, and US public figures are suppressed.
            Every finalist keeps nonsense as one cluster at `0.08`; only a low-ranked Cohere v4/256 classification
            variant fails in the full grid.
            """
        ),
        markdown("## Set size and language cuts"),
        code(
            """
            scoped = production_metrics[
                (production_metrics.cluster_min_silhouette == 0.08)
                & production_metrics.expected_structure
            ]
            def top_by(field, n=4):
                table = scoped.groupby([field, "config_key"], dropna=False).agg(
                    datasets=("dataset", "nunique"),
                    mean_overall=("overall_score", "mean"),
                    mean_auc=("pair_auc", "mean"),
                    mean_ari=("adjusted_rand", "mean"),
                ).reset_index()
                return table.sort_values([field, "mean_overall"], ascending=[True, False]).groupby(field).head(n)

            display(top_by("size_band").round(4))
            display(top_by("language").round(4))
            """
        ),
        markdown(
            """
            English-only Cohere v3 is strong on its supported subset but cannot cover Turkish or mixed labels.
            The small-set cut contains only one six-item dataset. Subgroup sample sizes do not justify a dynamic
            size/language router; multilingual v3 is the simpler one-size path.
            """
        ),
        markdown("## Local dimension selection and weighting"),
        code(
            """
            feature_rows = full_metrics[
                (full_metrics.config_key == "openai__text-embedding-3-small__1536")
                & (full_metrics.input_mode == "contextual")
                & (full_metrics.geometry_method == "centered_angular")
                & full_metrics.expected_structure
            ]
            pivot = feature_rows.pivot(index="dataset", columns="feature_method", values="overall_score")
            effects = []
            for method in pivot.columns:
                delta = pivot[method] - pivot["identity"]
                effects.append({
                    "feature_method": method,
                    "mean_delta": delta.mean(),
                    "worst_delta": delta.min(),
                    "worst_dataset": delta.idxmin(),
                    "best_delta": delta.max(),
                })
            display(pd.DataFrame(effects).sort_values("mean_delta", ascending=False).round(4))

            display(context_blends[[
                "config_key", "label_weight", "context_weight", "replicate_robustness",
                "mean_robust", "worst_replicate_robust", "mean_pair_auc", "mean_adjusted_rand"
            ]].round(4))
            """
        ),
        markdown(
            """
            Top-variance 256 dimensions improve the synthetic mean by about 0.005, but hurt the mixed living-things
            case by about 0.010. Prefix slicing, standardization, variance weighting, and per-set PCA are similarly
            inconsistent. Raw axes are not stable semantic coordinates under rotation. Separately embedding bare
            labels and blending them into contextual vectors at 25/50/75% also underperforms context-only in both
            OpenAI finalists. Production therefore adds neither local axis surgery nor a second embedding call.
            """
        ),
        markdown("## Production AI description contract"),
        code(
            """
            key = "openai__text-embedding-3-small__1536"
            before = before_metrics[before_metrics.config_key == key].set_index("dataset")
            strict = production_metrics[
                (production_metrics.config_key == key)
                & (production_metrics.cluster_min_silhouette == 0.10)
            ].set_index("dataset")
            common = before.index.intersection(strict.index)
            before = before.loc[common]
            after = strict.loc[common]
            comparison = before[["cluster_count", "adjusted_rand", "pair_auc", "overall_score"]].add_suffix("_before").join(
                after[["cluster_count", "adjusted_rand", "pair_auc", "overall_score"]].add_suffix("_after")
            )
            comparison["overall_delta"] = comparison.overall_score_after - comparison.overall_score_before
            display(comparison.round(4))

            before_structured = before[before.expected_structure]
            after_structured = after[after.expected_structure]
            prompt_comparison = pd.DataFrame({
                "metric": ["mean ARI", "mean pair AUC", "mean overall", "nonsense clusters"],
                "original_prompt": [
                    before_structured.adjusted_rand.mean(), before_structured.pair_auc.mean(),
                    before_structured.overall_score.mean(), before.loc["nonsense_flat", "cluster_count"],
                ],
                "revised_prompt": [
                    after_structured.adjusted_rand.mean(), after_structured.pair_auc.mean(),
                    after_structured.overall_score.mean(), after.loc["nonsense_flat", "cluster_count"],
                ],
            }).round(4)
            display(prompt_comparison)

            neutral = "unknown or coined term; meaning not established by this list"
            checks = []
            for replicate in (1, 2, 3):
                suffix = "" if replicate == 1 else f"-r{replicate}"
                path = OUT / f"ai-context/descriptions-all-complete{suffix}.json"
                saved = json.loads(path.read_text())["datasets"]
                rows = [term for record in saved.values() for term in record["terms"]]
                unknown_labels = {
                    term.label
                    for dataset in DATASETS
                    for term in dataset.terms
                    if term.group in {"noise", "unstructured"}
                }
                checks.append({
                    "replicate": replicate,
                    "datasets": len(saved),
                    "terms": len(rows),
                    "empty_descriptions": sum(not term["description"].strip() for term in rows),
                    "non_neutral_unknowns": sum(
                        term["label"] in unknown_labels and term["description"] != neutral
                        for term in rows
                    ),
                })
            pd.DataFrame(checks)
            """
        ),
        markdown(
            """
            The original prompt produced verbose biographies, alternate senses, invented definitions, and sometimes
            blank descriptions on long lists. The revised service requires exact list cardinality and non-empty
            descriptions, retries a fixed list once, and then fails visibly instead of embedding partially bare input.
            Three complete runs have zero blanks and zero non-neutral unknowns. Domain-versus-country readings for
            mixed public figures remain genuinely ambiguous and should be monitored with human labels.
            """
        ),
        markdown("## Label readability with fixed semantic nodes"),
        code(
            """
            display(pd.DataFrame([
                {
                    "layout": "current centered-above rule",
                    **label_summary["before"],
                },
                {
                    "layout": "collision-aware candidate",
                    **label_summary["after"],
                },
            ]).round(2))

            display(responsive_label_summary[[
                "viewport", "width", "height", "terms",
                "collision_free_visible_count", "collision_free_visible_ratio",
                "worst_dataset", "worst_dataset_visible_ratio",
                "cluster_label_coverage_ratio",
            ]])

            display(Image(
                filename=str(OUT / "figures/label_collision_before_after.png"),
                width=1100,
            ))
            """
        ),
        markdown(
            """
            The current browser rule centers every label 16 pixels above its node. Under a browser-like 12-pixel
            font proxy at 960×640, that creates 151 overlapping label pairs and 225 labels crossing another node
            across the 16 winner layouts. A deterministic candidate search holds every semantic node fixed and
            reduces both counts to zero.

            Full labels remain clean on desktop. At 520×560, a collision-free compact policy shows 314/322 labels
            (97.5%) and retains at least one visible node label in all 59 predicted clusters. At 390×520 it shows
            294/322 (91.3%) and covers 58/59 clusters; the cluster-region label and tap/focus detail remain the
            disclosure path for hidden node labels. The approved production implementation now measures exact SVG
            text boxes, keeps semantic nodes fixed, avoids cluster-label pills, and exposes every hidden label through
            ARIA/title and node-detail popovers.
            """
        ),
        markdown(
            """
            ## Takeaways and limitations

            1. **Use the winning provider/model:** Cohere `embed-multilingual-v3.0`, 1024 dimensions, `clustering`.
            2. **Keep the geometry:** L2 normalize → set-center (n≥4) → angular distance → classical MDS.
            3. **Use cluster acceptance 0.08:** it separates meaningful weak structure while keeping finalists safe.
            4. **Enforce the prompt contract:** exact coverage, non-empty single-sense context, neutral unknowns.
            5. **Do not locally select/weight axes:** gains are small and worst-case regressions are real.
            6. **Do not blend bare/context vectors or add size/language routing yet.**
            7. **Keep nodes fixed and route labels by viewport density:** full collision-aware labels on desktop;
               hide only conflicting compact/mobile labels and disclose them on tap/focus.

            Limitations: gold readings encode one plausible hierarchy; real maps can admit other valid structures.
            The 2D projection is evaluated but cannot preserve all high-dimensional relationships. AI descriptions
            are stochastic, so production monitoring should sample prompt outputs and track weak-silhouette maps.
            The all-set label benchmark uses a DejaVu Sans bold 12-pixel proxy. Final browser QA supplements it with
            exact SVG boxes: two dense 24-item desktop maps showed all labels with zero rendered collisions, while a
            340×570 mobile public-figures graph kept 15 labels visible with zero collisions and exposed hidden labels
            through the node-detail popover.

            Official capability references:
            [OpenAI embeddings API](https://developers.openai.com/api/reference/resources/embeddings),
            [OpenAI text-embedding-3-large](https://developers.openai.com/api/docs/models/text-embedding-3-large),
            [Cohere Embed models](https://docs.cohere.com/docs/cohere-embed), and
            [Cohere embedding input types](https://docs.cohere.com/v1/docs/embeddings).
            """
        ),
    ]
    notebook = nbformat.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.14"},
        },
    )
    return notebook


def main() -> None:
    notebook = build_notebook()
    client = NotebookClient(
        notebook,
        timeout=180,
        kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
    )
    client.execute()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
