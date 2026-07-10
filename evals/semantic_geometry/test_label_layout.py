from __future__ import annotations

import unittest

import numpy as np

from evals.semantic_geometry.label_layout import (
    NODE_RADIUS,
    baseline_label_layout,
    collision_free_label_indices,
    overlap_metrics,
    rect_intersects_circle,
    rect_overlap_area,
    solve_label_layout,
)


class LabelLayoutTests(unittest.TestCase):
    def setUp(self) -> None:
        self.nodes = np.asarray(
            [
                [440, 300],
                [470, 303],
                [500, 298],
                [530, 304],
                [455, 330],
                [485, 328],
                [515, 332],
                [545, 327],
            ],
            dtype=float,
        )
        self.labels = [
            "Franklin D. Roosevelt",
            "George Washington Carver",
            "Mustafa Kemal Atatürk",
            "Ruth Bader Ginsburg",
            "Canan Dağdeviren",
            "Naim Süleymanoğlu",
            "Katherine Johnson",
            "Georgia O'Keeffe",
        ]

    def test_solver_is_deterministic_and_keeps_node_anchors(self) -> None:
        first = solve_label_layout(self.nodes, self.labels)
        second = solve_label_layout(self.nodes, self.labels)
        self.assertEqual(first, second)
        self.assertEqual(
            [(placement.node_x, placement.node_y) for placement in first],
            [tuple(point) for point in self.nodes],
        )

    def test_solver_reduces_dense_label_collisions(self) -> None:
        baseline = overlap_metrics(
            baseline_label_layout(self.nodes, self.labels), self.nodes
        )
        solved = overlap_metrics(solve_label_layout(self.nodes, self.labels), self.nodes)
        self.assertLess(solved.label_pair_count, baseline.label_pair_count)
        self.assertLess(solved.label_overlap_area, baseline.label_overlap_area)
        self.assertLessEqual(solved.foreign_node_count, baseline.foreign_node_count)

    def test_solver_keeps_every_label_inside_viewport(self) -> None:
        solved = overlap_metrics(solve_label_layout(self.nodes, self.labels), self.nodes)
        self.assertEqual(solved.boundary_violation_count, 0)

    def test_compact_policy_returns_collision_free_subset(self) -> None:
        placements = solve_label_layout(
            self.nodes, self.labels, width=560, height=420
        )
        visible = collision_free_label_indices(placements, self.nodes)
        for offset, index in enumerate(visible):
            for other in visible[offset + 1 :]:
                self.assertEqual(
                    rect_overlap_area(placements[index].rect, placements[other].rect),
                    0,
                )
            for node_index, (x, y) in enumerate(self.nodes):
                if node_index == index:
                    continue
                self.assertFalse(
                    rect_intersects_circle(
                        placements[index].rect,
                        float(x),
                        float(y),
                        NODE_RADIUS + 1.5,
                    )
                )


if __name__ == "__main__":
    unittest.main()
