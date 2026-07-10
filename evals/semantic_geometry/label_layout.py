"""Deterministic, node-preserving label placement for semantic-map QA.

The application deliberately treats semantic MDS coordinates as immutable.  This
module models the remaining presentation problem in viewport pixels: place text
boxes around those fixed points while minimizing label/label and label/node
collisions.  It is used by the evaluation renderer, not by the browser runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, hypot, pi, sin
from typing import Iterable, Sequence

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath


DEFAULT_WIDTH = 960.0
DEFAULT_HEIGHT = 640.0
NODE_RADIUS = 9.0
LABEL_GAP = 5.0


@dataclass(frozen=True)
class Rect:
    left: float
    top: float
    right: float
    bottom: float

    @property
    def width(self) -> float:
        return self.right - self.left

    @property
    def height(self) -> float:
        return self.bottom - self.top

    @property
    def center(self) -> tuple[float, float]:
        return ((self.left + self.right) / 2, (self.top + self.bottom) / 2)


@dataclass(frozen=True)
class LabelPlacement:
    label: str
    node_x: float
    node_y: float
    center_x: float
    center_y: float
    width: float
    height: float

    @property
    def rect(self) -> Rect:
        return centered_rect(self.center_x, self.center_y, self.width, self.height)

    @property
    def displacement(self) -> float:
        baseline_y = self.node_y - NODE_RADIUS - LABEL_GAP - self.height / 2
        return hypot(self.center_x - self.node_x, self.center_y - baseline_y)


@dataclass(frozen=True)
class OverlapMetrics:
    label_pair_count: int
    label_overlap_area: float
    foreign_node_count: int
    boundary_violation_count: int
    displaced_label_count: int


def semantic_to_viewport(
    coordinates: Sequence[Sequence[float]],
    *,
    width: float = DEFAULT_WIDTH,
    height: float = DEFAULT_HEIGHT,
    horizontal_padding: float = 92.0,
    vertical_padding: float = 82.0,
) -> np.ndarray:
    """Scale semantic coordinates exactly once while preserving their geometry."""

    points = np.asarray(coordinates, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 1:
        raise ValueError("coordinates must be a non-empty n-by-2 array")
    if not np.isfinite(points).all():
        raise ValueError("coordinates must be finite")
    radius = float(np.max(np.linalg.norm(points, axis=1)))
    if radius <= 0:
        raise ValueError("coordinates must have a positive radius")
    available_width = width - horizontal_padding * 2
    available_height = height - vertical_padding * 2
    if available_width <= 0 or available_height <= 0:
        raise ValueError("viewport is too small for the requested padding")
    scale = min(available_width, available_height) / (radius * 2)
    return np.column_stack(
        (
            width / 2 + points[:, 0] * scale,
            height / 2 + points[:, 1] * scale,
        )
    )


def measure_label(label: str, *, font_size_px: float = 12.0) -> tuple[float, float]:
    """Return a browser-like semibold label box in CSS-pixel units."""

    font = FontProperties(family="DejaVu Sans", weight="bold", size=font_size_px)
    path = TextPath((0, 0), str(label), prop=font)
    measured_width = float(path.get_extents().width)
    # TextPath units equal the requested font-size units here.  Add the same
    # breathing room that a white text halo needs in the shipped visual.
    return max(12.0, measured_width + 7.0), font_size_px + 5.0


def baseline_label_layout(
    node_positions: Sequence[Sequence[float]],
    labels: Sequence[str],
) -> list[LabelPlacement]:
    """Model the current SVG rule: every centered label sits above its node."""

    points = np.asarray(node_positions, dtype=float)
    if len(points) != len(labels):
        raise ValueError("node_positions and labels must have equal length")
    placements: list[LabelPlacement] = []
    for (x, y), label in zip(points, labels, strict=True):
        label_width, label_height = measure_label(label)
        placements.append(
            LabelPlacement(
                label=str(label),
                node_x=float(x),
                node_y=float(y),
                center_x=float(x),
                center_y=float(y) - NODE_RADIUS - LABEL_GAP - label_height / 2,
                width=label_width,
                height=label_height,
            )
        )
    return placements


def solve_label_layout(
    node_positions: Sequence[Sequence[float]],
    labels: Sequence[str],
    *,
    width: float = DEFAULT_WIDTH,
    height: float = DEFAULT_HEIGHT,
    boundary_padding: float = 8.0,
    passes: int = 8,
) -> list[LabelPlacement]:
    """Place labels around fixed nodes with a deterministic candidate search."""

    points = np.asarray(node_positions, dtype=float)
    if len(points) != len(labels):
        raise ValueError("node_positions and labels must have equal length")
    if not np.isfinite(points).all():
        raise ValueError("node_positions must be finite")

    sizes = [measure_label(label) for label in labels]
    candidates = [
        _candidate_placements(
            str(label),
            float(x),
            float(y),
            label_width,
            label_height,
            width,
            height,
            boundary_padding,
        )
        for (x, y), label, (label_width, label_height) in zip(
            points, labels, sizes, strict=True
        )
    ]
    density = [
        sum(
            1
            for other_index, other in enumerate(points)
            if other_index != index and hypot(*(other - point)) < 150.0
        )
        for index, point in enumerate(points)
    ]
    order = sorted(
        range(len(labels)),
        key=lambda index: (-density[index], -sizes[index][0], str(labels[index]), index),
    )

    chosen: list[LabelPlacement | None] = [None] * len(labels)
    for index in order:
        others = [placement for placement in chosen if placement is not None]
        chosen[index] = min(
            candidates[index],
            key=lambda candidate: _placement_cost(
                candidate, others, points, own_node_index=index
            ),
        )

    # Coordinate descent lets early dense labels respond to later placements.
    # Only accept strict global improvements, so the result is stable and the
    # process cannot oscillate between equal-cost alternatives.
    current = [placement for placement in chosen if placement is not None]
    current_score = _global_cost(current, points, width, height, boundary_padding)
    for _ in range(max(0, passes)):
        improved = False
        for index in order:
            original = chosen[index]
            if original is None:
                continue
            best = original
            best_score = current_score
            for candidate in candidates[index]:
                if candidate == original:
                    continue
                proposal = [
                    candidate if other_index == index else placement
                    for other_index, placement in enumerate(chosen)
                    if placement is not None
                ]
                score = _global_cost(
                    proposal, points, width, height, boundary_padding
                )
                if score < best_score - 1e-6:
                    best = candidate
                    best_score = score
            if best != original:
                chosen[index] = best
                current_score = best_score
                improved = True
        if not improved:
            break

    return [placement for placement in chosen if placement is not None]


def overlap_metrics(
    placements: Sequence[LabelPlacement],
    node_positions: Sequence[Sequence[float]],
    *,
    width: float = DEFAULT_WIDTH,
    height: float = DEFAULT_HEIGHT,
    boundary_padding: float = 8.0,
) -> OverlapMetrics:
    points = np.asarray(node_positions, dtype=float)
    pair_count = 0
    overlap_area = 0.0
    for left_index, left in enumerate(placements):
        for right in placements[left_index + 1 :]:
            area = rect_overlap_area(left.rect, right.rect)
            if area > 0:
                pair_count += 1
                overlap_area += area

    foreign_node_count = 0
    for label_index, placement in enumerate(placements):
        for node_index, (x, y) in enumerate(points):
            if node_index != label_index and rect_intersects_circle(
                placement.rect, float(x), float(y), NODE_RADIUS + 1.5
            ):
                foreign_node_count += 1

    boundary_violation_count = sum(
        placement.rect.left < boundary_padding
        or placement.rect.right > width - boundary_padding
        or placement.rect.top < boundary_padding
        or placement.rect.bottom > height - boundary_padding
        for placement in placements
    )
    displaced_label_count = sum(placement.displacement > 4.0 for placement in placements)
    return OverlapMetrics(
        label_pair_count=pair_count,
        label_overlap_area=overlap_area,
        foreign_node_count=foreign_node_count,
        boundary_violation_count=boundary_violation_count,
        displaced_label_count=displaced_label_count,
    )


def collision_free_label_indices(
    placements: Sequence[LabelPlacement],
    node_positions: Sequence[Sequence[float]],
) -> list[int]:
    """Return a deterministic large subset with no label or foreign-node hits.

    This is the evaluation model for a compact-screen disclosure policy: hidden
    labels remain available through node focus/tap rather than being drawn over
    other evidence.  Multiple deterministic greedy orders are tried because a
    single order needlessly discards labels in some sparse conflict graphs.
    """

    points = np.asarray(node_positions, dtype=float)
    safe = [
        index
        for index, placement in enumerate(placements)
        if not any(
            node_index != index
            and rect_intersects_circle(
                placement.rect, float(x), float(y), NODE_RADIUS + 1.5
            )
            for node_index, (x, y) in enumerate(points)
        )
    ]
    conflicts = {
        index: {
            other
            for other in safe
            if other != index
            and rect_overlap_area(placements[index].rect, placements[other].rect) > 0
        }
        for index in safe
    }
    orders = (
        sorted(safe, key=lambda index: (len(conflicts[index]), index)),
        sorted(
            safe,
            key=lambda index: (
                len(conflicts[index]),
                -len(placements[index].label),
                index,
            ),
        ),
        list(safe),
        list(reversed(safe)),
    )
    selections: list[list[int]] = []
    for order in orders:
        chosen: list[int] = []
        for index in order:
            if all(index not in conflicts[other] for other in chosen):
                chosen.append(index)
        selections.append(sorted(chosen))
    return max(selections, key=lambda selected: (len(selected), tuple(-i for i in selected)))


def centered_rect(
    center_x: float, center_y: float, width: float, height: float
) -> Rect:
    return Rect(
        left=center_x - width / 2,
        top=center_y - height / 2,
        right=center_x + width / 2,
        bottom=center_y + height / 2,
    )


def rect_overlap_area(left: Rect, right: Rect) -> float:
    width = max(0.0, min(left.right, right.right) - max(left.left, right.left))
    height = max(0.0, min(left.bottom, right.bottom) - max(left.top, right.top))
    return width * height


def rect_intersects_circle(rect: Rect, x: float, y: float, radius: float) -> bool:
    nearest_x = min(max(x, rect.left), rect.right)
    nearest_y = min(max(y, rect.top), rect.bottom)
    return (x - nearest_x) ** 2 + (y - nearest_y) ** 2 < radius**2


def _candidate_placements(
    label: str,
    node_x: float,
    node_y: float,
    label_width: float,
    label_height: float,
    viewport_width: float,
    viewport_height: float,
    boundary_padding: float,
) -> list[LabelPlacement]:
    directions = [
        (0.0, -1.0),
        (1.0, 0.0),
        (-1.0, 0.0),
        (0.0, 1.0),
    ]
    directions.extend(
        (cos(angle), sin(angle))
        for angle in (
            -pi / 4,
            -3 * pi / 4,
            pi / 4,
            3 * pi / 4,
            -pi / 8,
            -3 * pi / 8,
            -5 * pi / 8,
            -7 * pi / 8,
            pi / 8,
            3 * pi / 8,
            5 * pi / 8,
            7 * pi / 8,
        )
    )
    candidates: list[LabelPlacement] = []
    seen: set[tuple[float, float]] = set()
    for expansion in (1.0, 1.35, 1.75, 2.25):
        for direction_x, direction_y in directions:
            horizontal_clearance = NODE_RADIUS + LABEL_GAP + label_width / 2
            vertical_clearance = NODE_RADIUS + LABEL_GAP + label_height / 2
            center_x = node_x + direction_x * horizontal_clearance * expansion
            center_y = node_y + direction_y * vertical_clearance * expansion
            center_x = min(
                viewport_width - boundary_padding - label_width / 2,
                max(boundary_padding + label_width / 2, center_x),
            )
            center_y = min(
                viewport_height - boundary_padding - label_height / 2,
                max(boundary_padding + label_height / 2, center_y),
            )
            key = (round(center_x, 4), round(center_y, 4))
            if key in seen:
                continue
            seen.add(key)
            candidates.append(
                LabelPlacement(
                    label=label,
                    node_x=node_x,
                    node_y=node_y,
                    center_x=center_x,
                    center_y=center_y,
                    width=label_width,
                    height=label_height,
                )
            )
    return candidates


def _placement_cost(
    candidate: LabelPlacement,
    other_placements: Iterable[LabelPlacement],
    node_positions: np.ndarray,
    *,
    own_node_index: int,
) -> float:
    cost = candidate.displacement**2 * 0.06
    for other in other_placements:
        area = rect_overlap_area(candidate.rect, other.rect)
        if area > 0:
            cost += 120_000.0 + area * 300.0
    for node_index, (x, y) in enumerate(node_positions):
        if node_index == own_node_index:
            continue
        if rect_intersects_circle(candidate.rect, float(x), float(y), NODE_RADIUS + 1.5):
            cost += 80_000.0
    return cost


def _global_cost(
    placements: Sequence[LabelPlacement],
    node_positions: np.ndarray,
    viewport_width: float,
    viewport_height: float,
    boundary_padding: float,
) -> float:
    metrics = overlap_metrics(
        placements,
        node_positions,
        width=viewport_width,
        height=viewport_height,
        boundary_padding=boundary_padding,
    )
    displacement_cost = sum(placement.displacement**2 for placement in placements)
    return (
        metrics.label_pair_count * 120_000.0
        + metrics.label_overlap_area * 300.0
        + metrics.foreign_node_count * 80_000.0
        + metrics.boundary_violation_count * 1_000_000.0
        + displacement_cost * 0.06
    )
