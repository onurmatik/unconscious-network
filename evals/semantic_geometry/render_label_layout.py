"""Render and quantify current versus collision-aware semantic-map labels."""

from __future__ import annotations

import csv
import gzip
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np

from evals.semantic_geometry.label_layout import (
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    LabelPlacement,
    baseline_label_layout,
    collision_free_label_indices,
    overlap_metrics,
    semantic_to_viewport,
    solve_label_layout,
)


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "output/semantic-geometry/production-threshold-sweep/layouts.json.gz"
OUTPUT = ROOT / "output/semantic-geometry/label-layout"
FIGURE = ROOT / "output/semantic-geometry/figures/label_collision_before_after.png"
WINNER = "cohere__embed-multilingual-v3.0__1024__clustering"
VIEWPORTS = (
    ("desktop", 960.0, 640.0, 92.0, 82.0),
    ("compact", 520.0, 560.0, 72.0, 72.0),
    ("mobile", 390.0, 520.0, 62.0, 66.0),
)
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


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    layouts = load_winner_layouts()
    records = [evaluate_layout(layout) for layout in layouts]
    write_metrics(records)
    write_responsive_metrics(layouts)
    render_contact_sheet(records)
    print(OUTPUT / "metrics.csv")
    print(OUTPUT / "summary.json")
    print(OUTPUT / "responsive_metrics.csv")
    print(OUTPUT / "responsive_summary.json")
    print(FIGURE)


def load_winner_layouts() -> list[dict[str, object]]:
    with gzip.open(SOURCE, "rt", encoding="utf-8") as handle:
        layouts = json.load(handle)
    selected = [
        layout
        for layout in layouts
        if layout["config_key"] == WINNER
        and layout["input_mode"] == "ai_contextual"
        and layout["feature_method"] == "identity"
        and layout["geometry_method"] == "centered_angular"
        and abs(float(layout["cluster_min_silhouette"]) - 0.08) < 1e-9
    ]
    if len(selected) != 16:
        raise RuntimeError(f"Expected 16 winner layouts, found {len(selected)}")
    return sorted(selected, key=lambda layout: str(layout["dataset"]))


def evaluate_layout(
    layout: dict[str, object],
    *,
    width: float = DEFAULT_WIDTH,
    height: float = DEFAULT_HEIGHT,
    horizontal_padding: float = 92.0,
    vertical_padding: float = 82.0,
) -> dict[str, object]:
    nodes = semantic_to_viewport(
        layout["coordinates"],
        width=width,
        height=height,
        horizontal_padding=horizontal_padding,
        vertical_padding=vertical_padding,
    )
    labels = [str(label) for label in layout["labels"]]
    baseline = baseline_label_layout(nodes, labels)
    solved = solve_label_layout(nodes, labels, width=width, height=height)
    before = overlap_metrics(baseline, nodes, width=width, height=height)
    after = overlap_metrics(solved, nodes, width=width, height=height)
    return {
        "dataset": str(layout["dataset"]),
        "term_count": len(labels),
        "nodes": nodes,
        "labels": labels,
        "groups": [str(group) for group in layout["groups"]],
        "baseline": baseline,
        "solved": solved,
        "before": before,
        "after": after,
        "width": width,
        "height": height,
    }


def write_metrics(records: list[dict[str, object]]) -> None:
    rows = []
    for record in records:
        before = asdict(record["before"])
        after = asdict(record["after"])
        rows.append(
            {
                "dataset": record["dataset"],
                "term_count": record["term_count"],
                **{f"before_{key}": value for key, value in before.items()},
                **{f"after_{key}": value for key, value in after.items()},
            }
        )
    with (OUTPUT / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    total_before_pairs = sum(int(row["before_label_pair_count"]) for row in rows)
    total_after_pairs = sum(int(row["after_label_pair_count"]) for row in rows)
    total_before_area = sum(float(row["before_label_overlap_area"]) for row in rows)
    total_after_area = sum(float(row["after_label_overlap_area"]) for row in rows)
    total_before_nodes = sum(int(row["before_foreign_node_count"]) for row in rows)
    total_after_nodes = sum(int(row["after_foreign_node_count"]) for row in rows)
    summary = {
        "scope": {
            "datasets": len(rows),
            "terms": sum(int(row["term_count"]) for row in rows),
            "viewport": f"{int(DEFAULT_WIDTH)}x{int(DEFAULT_HEIGHT)}",
            "font_metric": "DejaVu Sans bold 12px proxy",
            "node_positions_changed": False,
        },
        "before": {
            "label_pair_count": total_before_pairs,
            "label_overlap_area": total_before_area,
            "foreign_node_count": total_before_nodes,
        },
        "after": {
            "label_pair_count": total_after_pairs,
            "label_overlap_area": total_after_area,
            "foreign_node_count": total_after_nodes,
        },
        "reduction": {
            "label_pair_percent": percent_reduction(total_before_pairs, total_after_pairs),
            "label_overlap_area_percent": percent_reduction(total_before_area, total_after_area),
            "foreign_node_percent": percent_reduction(total_before_nodes, total_after_nodes),
        },
        "boundary_violations_after": sum(
            int(row["after_boundary_violation_count"]) for row in rows
        ),
    }
    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def write_responsive_metrics(layouts: list[dict[str, object]]) -> None:
    rows: list[dict[str, object]] = []
    for viewport, width, height, horizontal_padding, vertical_padding in VIEWPORTS:
        for layout in layouts:
            record = evaluate_layout(
                layout,
                width=width,
                height=height,
                horizontal_padding=horizontal_padding,
                vertical_padding=vertical_padding,
            )
            visible = collision_free_label_indices(record["solved"], record["nodes"])
            predicted = list(layout["predicted_clusters"])
            all_clusters = set(predicted)
            visible_clusters = {predicted[index] for index in visible}
            rows.append(
                {
                    "viewport": viewport,
                    "width": int(width),
                    "height": int(height),
                    "dataset": record["dataset"],
                    "term_count": record["term_count"],
                    "baseline_label_pair_count": record["before"].label_pair_count,
                    "baseline_foreign_node_count": record["before"].foreign_node_count,
                    "full_label_pair_count": record["after"].label_pair_count,
                    "full_foreign_node_count": record["after"].foreign_node_count,
                    "collision_free_visible_count": len(visible),
                    "collision_free_visible_ratio": len(visible) / int(record["term_count"]),
                    "predicted_cluster_count": len(all_clusters),
                    "clusters_with_visible_node_label": len(visible_clusters),
                }
            )
    with (OUTPUT / "responsive_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for viewport, width, height, _, _ in VIEWPORTS:
        scoped = [row for row in rows if row["viewport"] == viewport]
        total_terms = sum(int(row["term_count"]) for row in scoped)
        visible = sum(int(row["collision_free_visible_count"]) for row in scoped)
        total_clusters = sum(int(row["predicted_cluster_count"]) for row in scoped)
        visible_clusters = sum(
            int(row["clusters_with_visible_node_label"]) for row in scoped
        )
        worst = min(scoped, key=lambda row: float(row["collision_free_visible_ratio"]))
        summary.append(
            {
                "viewport": viewport,
                "width": int(width),
                "height": int(height),
                "datasets": len(scoped),
                "terms": total_terms,
                "collision_free_visible_count": visible,
                "collision_free_visible_ratio": round(visible / total_terms, 4),
                "worst_dataset": worst["dataset"],
                "worst_dataset_visible_ratio": round(
                    float(worst["collision_free_visible_ratio"]), 4
                ),
                "clusters_with_visible_node_label": visible_clusters,
                "predicted_clusters": total_clusters,
                "cluster_label_coverage_ratio": round(
                    visible_clusters / total_clusters, 4
                ),
            }
        )
    (OUTPUT / "responsive_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def percent_reduction(before: float, after: float) -> float | None:
    if before == 0:
        return None
    return round((before - after) / before * 100, 3)


def render_contact_sheet(records: list[dict[str, object]]) -> None:
    ranked = sorted(
        records,
        key=lambda record: (
            -record["before"].label_pair_count,
            -record["before"].label_overlap_area,
            str(record["dataset"]),
        ),
    )[:4]
    figure, axes = plt.subplots(4, 2, figsize=(18, 20), squeeze=False)
    figure.patch.set_facecolor("#f8fafc")
    for row_index, record in enumerate(ranked):
        render_panel(
            axes[row_index, 0],
            record,
            record["baseline"],
            title=f"{record['dataset']} · current rule",
            metrics=record["before"],
            leader_lines=False,
        )
        render_panel(
            axes[row_index, 1],
            record,
            record["solved"],
            title=f"{record['dataset']} · collision-aware",
            metrics=record["after"],
            leader_lines=True,
        )
    figure.suptitle(
        "Fixed semantic nodes — label collision audit at 960×640",
        fontsize=20,
        fontweight="bold",
        color="#172033",
        y=0.995,
    )
    figure.text(
        0.5,
        0.974,
        "Left and right use identical node coordinates; only text placement changes.",
        ha="center",
        fontsize=10.5,
        color="#64748b",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.955), pad=2.2)
    figure.savefig(FIGURE, dpi=150, bbox_inches="tight", facecolor=figure.get_facecolor())
    plt.close(figure)


def render_panel(
    axis,
    record: dict[str, object],
    placements: list[LabelPlacement],
    *,
    title: str,
    metrics,
    leader_lines: bool,
) -> None:
    nodes = np.asarray(record["nodes"], dtype=float)
    groups = list(record["groups"])
    unique_groups = list(dict.fromkeys(groups))
    colors = {
        group: GROUP_COLORS[index % len(GROUP_COLORS)]
        for index, group in enumerate(unique_groups)
    }
    axis.set_facecolor("white")
    for group in unique_groups:
        members = [index for index, value in enumerate(groups) if value == group]
        axis.scatter(
            nodes[members, 0],
            nodes[members, 1],
            s=58,
            c=colors[group],
            edgecolors="white",
            linewidths=1.2,
            zorder=3,
        )
    for placement in placements:
        if leader_lines and placement.displacement > 4.0:
            axis.plot(
                [placement.node_x, placement.center_x],
                [placement.node_y, placement.center_y],
                color="#94a3b8",
                linewidth=0.55,
                alpha=0.8,
                zorder=2,
            )
        text = axis.text(
            placement.center_x,
            placement.center_y,
            placement.label,
            ha="center",
            va="center",
            # At 150 dpi this matches the 12 CSS-pixel browser label relative
            # to the 960-unit viewport used by the audit.
            fontsize=7.2,
            fontweight="bold",
            color="#172033",
            zorder=4,
        )
        text.set_path_effects(
            [path_effects.withStroke(linewidth=2.4, foreground="white", alpha=0.96)]
        )
    axis.set_title(
        f"{title}\n{metrics.label_pair_count} label pairs overlap · "
        f"{metrics.foreign_node_count} foreign-node hits",
        loc="left",
        fontsize=11.5,
        fontweight="bold",
        color="#172033",
        pad=9,
    )
    axis.set_xlim(0, DEFAULT_WIDTH)
    axis.set_ylim(DEFAULT_HEIGHT, 0)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_color("#dbe3ee")


if __name__ == "__main__":
    main()
