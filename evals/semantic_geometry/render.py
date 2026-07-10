"""Render human-review contact sheets from benchmark layouts."""

from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from adjustText import adjust_text
from matplotlib.patches import Ellipse, Polygon
from scipy.spatial import ConvexHull


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "output/semantic-geometry/figures"

GROUP_COLORS = (
    "#2563eb",
    "#d97706",
    "#6b8e23",
    "#db2777",
    "#7c3aed",
    "#0891b2",
    "#a16207",
    "#475569",
)
REGION_COLORS = (
    "#dbeafe",
    "#fef3c7",
    "#ecfccb",
    "#fce7f3",
    "#ede9fe",
    "#cffafe",
)


@dataclass(frozen=True)
class Panel:
    source: str
    config_key: str
    dataset: str
    input_mode: str
    geometry_method: str
    title: str
    threshold: float = 0.08
    feature_method: str = "identity"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preset",
        choices=(
            "recommended",
            "models",
            "distance",
            "context",
            "production_context",
            "production_public_figures",
            "production_families",
            "production_models",
            "all",
        ),
        default="all",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    presets = preset_panels()
    selected = presets if args.preset == "all" else {args.preset: presets[args.preset]}
    source_cache: dict[str, list[dict[str, object]]] = {}
    for name, panels in selected.items():
        for panel in panels:
            source_cache.setdefault(panel.source, load_layouts(panel.source))
        render_contact_sheet(
            panels,
            source_cache,
            args.output / f"{name}.png",
            title={
                "recommended": "Recommended configuration across semantic families",
                "models": "Embedding model comparison — mixed US/TR public figures",
                "distance": "Distance transforms — structure versus hallucinated clusters",
                "context": "Bare labels versus contextual disambiguation",
                "production_context": "Production AI descriptions — before and after the prompt contract",
                "production_public_figures": "Production maps — public figures across international, US, and TR sets",
                "production_families": "Production maps — multilingual semantic families",
                "production_models": "Production model comparison — mixed US/TR public figures",
            }[name],
        )


def preset_panels() -> dict[str, list[Panel]]:
    recommended = "output/semantic-geometry/threshold-sweep/layouts.json.gz"
    full = "output/semantic-geometry/full/layouts.json.gz"
    production_before = "output/semantic-geometry/ai-context/eval/layouts.json.gz"
    production_after = "output/semantic-geometry/ai-context/final/layouts.json.gz"
    production_full = "output/semantic-geometry/production-threshold-sweep/layouts.json.gz"
    small = "openai__text-embedding-3-small__1536"
    winner = "cohere__embed-multilingual-v3.0__1024__clustering"
    return {
        "recommended": [
            Panel(recommended, small, dataset, "contextual", "centered_angular", title, 0.10)
            for dataset, title in (
                ("animals_en", "Animals · EN"),
                ("plants_tr", "Plants · TR"),
                ("living_things_multilingual", "Living things · mixed languages"),
                ("public_figures_us_tr_mixed", "Public figures · US + TR"),
                ("historic_events_global_en", "Historic events · global"),
                ("ambiguous_animals_en", "Ambiguous animal labels"),
            )
        ],
        "models": [
            Panel(recommended, small, "public_figures_us_tr_mixed", "contextual", "centered_angular", "OpenAI small · 1536", 0.10),
            Panel(recommended, "openai__text-embedding-3-large__3072", "public_figures_us_tr_mixed", "contextual", "centered_angular", "OpenAI large · 3072", 0.10),
            Panel(recommended, "cohere__embed-v4.0__512__clustering", "public_figures_us_tr_mixed", "contextual", "centered_angular", "Cohere v4 · 512 · clustering", 0.10),
            Panel(recommended, "cohere__embed-multilingual-v3.0__1024__clustering", "public_figures_us_tr_mixed", "contextual", "centered_angular", "Cohere multilingual v3 · 1024", 0.10),
        ],
        "distance": [
            Panel(full, small, dataset, input_mode, method, f"{dataset} · {method}")
            for dataset, input_mode in (
                ("ambiguous_animals_en", "contextual"),
                ("nonsense_flat", "bare"),
            )
            for method in ("centered_squared", "centered_cosine", "centered_angular", "centered_log10")
        ],
        "context": [
            Panel(recommended, small, dataset, input_mode, "centered_angular", f"{dataset} · {input_mode}", 0.10)
            for dataset in ("animals_en", "ambiguous_animals_en")
            for input_mode in ("bare", "contextual")
        ],
        "production_context": [
            Panel(
                source,
                small,
                dataset,
                "ai_contextual",
                "centered_angular",
                f"{dataset} · {version}",
                0.10,
            )
            for dataset in ("animals_en", "plants_tr", "ambiguous_animals_en", "nonsense_flat")
            for source, version in (
                (production_before, "original prompt"),
                (production_after, "revised prompt"),
            )
        ],
        "production_public_figures": [
            Panel(
                production_full,
                winner,
                dataset,
                "ai_contextual",
                "centered_angular",
                title,
                0.08,
            )
            for dataset, title in (
                ("public_figures_international_en", "International public figures"),
                ("public_figures_us_en", "US public figures"),
                ("public_figures_tr", "TR public figures"),
                ("public_figures_us_tr_mixed", "US + TR public figures"),
            )
        ],
        "production_families": [
            Panel(
                production_full,
                winner,
                dataset,
                "ai_contextual",
                "centered_angular",
                title,
                0.08,
            )
            for dataset, title in (
                ("animals_en", "Animals · EN"),
                ("animals_tr", "Animals · TR"),
                ("plants_en", "Plants · EN"),
                ("plants_tr", "Plants · TR"),
                ("living_things_multilingual", "Living things · mixed languages"),
                ("historic_events_global_en", "Historic events · global"),
                ("historic_events_tr", "Historic events · TR"),
                ("animals_with_nonsense", "Animals + unknown tokens"),
            )
        ],
        "production_models": [
            Panel(
                production_full,
                config_key,
                "public_figures_us_tr_mixed",
                "ai_contextual",
                "centered_angular",
                title,
                0.08,
            )
            for config_key, title in (
                (small, "OpenAI small · 1536"),
                ("openai__text-embedding-3-large__1024", "OpenAI large · 1024"),
                ("cohere__embed-multilingual-v3.0__1024__clustering", "Cohere multilingual v3"),
                ("cohere__embed-v4.0__256__clustering", "Cohere v4 · 256"),
            )
        ],
    }


def load_layouts(relative_path: str) -> list[dict[str, object]]:
    with gzip.open(ROOT / relative_path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def find_layout(layouts: list[dict[str, object]], panel: Panel) -> dict[str, object]:
    matches = [
        layout
        for layout in layouts
        if layout["config_key"] == panel.config_key
        and layout["dataset"] == panel.dataset
        and layout["input_mode"] == panel.input_mode
        and layout["feature_method"] == panel.feature_method
        and layout["geometry_method"] == panel.geometry_method
        and abs(float(layout.get("cluster_min_silhouette", 0.08)) - panel.threshold) < 1e-9
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one layout for {panel}; found {len(matches)}.")
    return matches[0]


def render_contact_sheet(
    panels: list[Panel],
    source_cache: dict[str, list[dict[str, object]]],
    output_path: Path,
    *,
    title: str,
) -> None:
    columns = 2
    rows = (len(panels) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(16, 6.8 * rows), squeeze=False)
    figure.patch.set_facecolor("#f8fafc")
    for axis, panel in zip(axes.flat, panels, strict=False):
        layout = find_layout(source_cache[panel.source], panel)
        render_panel(axis, layout, panel.title)
    for axis in axes.flat[len(panels) :]:
        axis.set_visible(False)
    figure.suptitle(title, fontsize=19, fontweight="bold", color="#172033", y=0.995)
    figure.tight_layout(rect=(0, 0, 1, 0.985), pad=2.4)
    figure.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=figure.get_facecolor())
    plt.close(figure)
    print(output_path)


def render_panel(axis, layout: dict[str, object], title: str) -> None:
    coordinates = np.asarray(layout["coordinates"], dtype=float)
    labels = list(layout["labels"])
    groups = list(layout["groups"])
    predicted = np.asarray(layout["predicted_clusters"], dtype=int)
    unique_groups = list(dict.fromkeys(groups))
    color_by_group = {
        group: GROUP_COLORS[index % len(GROUP_COLORS)]
        for index, group in enumerate(unique_groups)
    }

    axis.set_facecolor("white")
    draw_regions(axis, coordinates, predicted)
    for group in unique_groups:
        members = [index for index, value in enumerate(groups) if value == group]
        axis.scatter(
            coordinates[members, 0],
            coordinates[members, 1],
            s=72,
            c=color_by_group[group],
            edgecolors="white",
            linewidths=1.3,
            label=group.replace("_", " "),
            zorder=3,
        )
    label_artists = []
    for index, label in enumerate(labels):
        x, y = coordinates[index]
        label_artists.append(axis.text(
            x,
            y,
            label,
            fontsize=7.4,
            color="#172033",
            zorder=4,
        ))
    adjust_text(
        label_artists,
        x=coordinates[:, 0],
        y=coordinates[:, 1],
        ax=axis,
        expand=(1.08, 1.15),
        force_text=(0.35, 0.5),
        force_static=(0.2, 0.35),
        force_pull=(0.01, 0.01),
        min_arrow_len=5,
        ensure_inside_axes=True,
        arrowprops={"arrowstyle": "-", "color": "#94a3b8", "linewidth": 0.45},
    )
    cluster_count = len(set(predicted.tolist()))
    axis.set_title(
        f"{title}\n{cluster_count} predicted cluster{'s' if cluster_count != 1 else ''}",
        loc="left",
        fontsize=12,
        fontweight="bold",
        color="#172033",
        pad=10,
    )
    axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.045),
        ncol=min(4, len(unique_groups)),
        frameon=False,
        fontsize=8,
        title="Gold reading",
        title_fontsize=8,
    )
    axis.axhline(0, color="#e2e8f0", linewidth=0.7, zorder=0)
    axis.axvline(0, color="#e2e8f0", linewidth=0.7, zorder=0)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_aspect("equal", adjustable="datalim")
    axis.margins(0.2)
    for spine in axis.spines.values():
        spine.set_color("#dbe3ee")


def draw_regions(axis, coordinates: np.ndarray, clusters: np.ndarray) -> None:
    for cluster_id in sorted(set(clusters.tolist())):
        points = coordinates[clusters == cluster_id]
        color = REGION_COLORS[cluster_id % len(REGION_COLORS)]
        if len(points) >= 3 and np.linalg.matrix_rank(points - points.mean(axis=0)) >= 2:
            hull = ConvexHull(points)
            polygon = Polygon(
                points[hull.vertices],
                closed=True,
                facecolor=color,
                edgecolor="#94a3b8",
                linewidth=1.0,
                linestyle="--",
                alpha=0.45,
                zorder=1,
            )
            axis.add_patch(polygon)
        else:
            center = points.mean(axis=0)
            span = np.ptp(points, axis=0) if len(points) > 1 else np.array([0.08, 0.08])
            ellipse = Ellipse(
                center,
                width=max(0.12, float(span[0]) + 0.10),
                height=max(0.12, float(span[1]) + 0.10),
                facecolor=color,
                edgecolor="#94a3b8",
                linewidth=1.0,
                linestyle="--",
                alpha=0.45,
                zorder=1,
            )
            axis.add_patch(ellipse)
        center = points.mean(axis=0)
        axis.text(
            center[0],
            center[1],
            f"C{cluster_id}",
            ha="center",
            va="center",
            fontsize=8,
            fontweight="bold",
            color="#64748b",
            alpha=0.8,
            zorder=2,
        )


if __name__ == "__main__":
    main()
