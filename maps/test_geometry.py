import math
from unittest import TestCase

from .geometry import GeometryInputError, build_semantic_geometry


class SemanticGeometryTests(TestCase):
    def test_validates_dimensions_finite_values_and_nonzero_norm(self):
        with self.assertRaises(GeometryInputError):
            build_semantic_geometry([[1.0, 0.0]], ["item-a", "item-b"])
        with self.assertRaises(GeometryInputError):
            build_semantic_geometry([[1.0, 0.0], [1.0]], ["item-a", "item-b"])
        with self.assertRaises(GeometryInputError):
            build_semantic_geometry([[1.0, 0.0], [math.inf, 1.0]], ["item-a", "item-b"])
        with self.assertRaises(GeometryInputError):
            build_semantic_geometry([[1.0, 0.0], [0.0, 0.0]], ["item-a", "item-b"])

    def test_raw_cosine_values_and_angular_transform_are_correct_and_monotonic(self):
        result = build_semantic_geometry(
            [[2.0, 0.0], [1.0, 1.0], [0.0, 3.0]],
            ["item-a", "item-b", "item-c"],
        )
        pairs = {(pair.source_index, pair.target_index): pair for pair in result.pairs}

        self.assertAlmostEqual(pairs[(0, 1)].raw_similarity, 1.0 / math.sqrt(2.0))
        self.assertAlmostEqual(pairs[(0, 1)].raw_distance, 1.0 - 1.0 / math.sqrt(2.0))
        self.assertAlmostEqual(pairs[(0, 2)].raw_similarity, 0.0)
        self.assertAlmostEqual(pairs[(0, 2)].raw_distance, 1.0)
        self.assertAlmostEqual(pairs[(0, 1)].relative_similarity, pairs[(0, 1)].raw_similarity)
        self.assertAlmostEqual(
            pairs[(0, 1)].layout_distance,
            math.acos(pairs[(0, 1)].relative_similarity) / math.pi,
        )
        self.assertLess(pairs[(0, 1)].layout_distance, pairs[(0, 2)].layout_distance)

    def test_set_centering_reveals_contrast_hidden_by_common_embedding_component(self):
        result = build_semantic_geometry(
            [
                [10.0, 2.0, 0.0],
                [10.0, 1.8, 0.2],
                [10.0, -2.0, 0.0],
                [10.0, -1.8, -0.2],
            ],
            ["item-a", "item-b", "item-c", "item-d"],
        )
        pairs = {(pair.source_index, pair.target_index): pair for pair in result.pairs}
        opposing = pairs[(0, 2)]

        self.assertGreater(opposing.raw_similarity, 0.9)
        self.assertLess(opposing.raw_distance, 0.1)
        self.assertLess(opposing.relative_similarity, -0.95)
        self.assertGreater(opposing.layout_distance, 0.9)
        self.assertGreater(pairs[(0, 1)].relative_similarity, 0.95)
        self.assertTrue(result.metadata["centering_applied"])
        self.assertEqual(result.metadata["relative_vector_model"], "set_centered_l2_residuals")

    def test_average_linkage_finds_strong_synthetic_groups_and_uses_real_exemplars(self):
        labels = [f"item-{index}" for index in range(8)]
        ids = [f"node-{index}" for index in range(8)]
        embeddings = [
            [10.0, 2.0, 0.0],
            [10.0, 1.8, 0.2],
            [10.0, 2.2, -0.2],
            [10.0, 1.9, -0.1],
            [10.0, -2.0, 0.0],
            [10.0, -1.8, -0.2],
            [10.0, -2.2, 0.2],
            [10.0, -1.9, 0.1],
        ]

        result = build_semantic_geometry(embeddings, labels, ids=ids)
        assignments = {point.label: point.cluster_id for point in result.points}

        self.assertEqual(result.metadata["cluster_count"], 2)
        self.assertGreater(result.metadata["cluster_silhouette"], 0.8)
        self.assertEqual(len({assignments[label] for label in labels[:4]}), 1)
        self.assertEqual(len({assignments[label] for label in labels[4:]}), 1)
        self.assertNotEqual(assignments[labels[0]], assignments[labels[4]])
        self.assertEqual({summary.exemplar_label for summary in result.clusters} <= set(labels), True)
        self.assertTrue(
            all(
                summary.representative_labels[0] == summary.exemplar_label
                and len(summary.representative_labels) <= 2
                for summary in result.clusters
            )
        )
        self.assertEqual(
            {member_id for summary in result.clusters for member_id in summary.member_ids},
            set(ids),
        )
        self.assertEqual(sum(summary.size for summary in result.clusters), len(labels))

    def test_weak_equidistant_structure_stays_in_one_cluster(self):
        result = build_semantic_geometry(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            ["item-a", "item-b", "item-c", "item-d"],
        )

        self.assertEqual(result.metadata["cluster_count"], 1)
        self.assertEqual({point.cluster_id for point in result.points}, {0})
        self.assertLess(result.metadata["cluster_silhouette"], result.metadata["cluster_min_silhouette"])

    def test_projection_and_pairwise_layout_are_deterministic_under_input_reordering(self):
        labels = [f"item-{index}" for index in range(8)]
        ids = [f"node-{index}" for index in range(8)]
        embeddings = [
            [10.0, 2.0, 0.0],
            [10.0, 1.8, 0.2],
            [10.0, 2.2, -0.2],
            [10.0, 1.9, -0.1],
            [10.0, -2.0, 0.0],
            [10.0, -1.8, -0.2],
            [10.0, -2.2, 0.2],
            [10.0, -1.9, 0.1],
        ]
        forward = build_semantic_geometry(embeddings, labels, ids=ids)
        reverse = build_semantic_geometry(
            list(reversed(embeddings)),
            list(reversed(labels)),
            ids=list(reversed(ids)),
        )

        forward_points = {
            point.id: (point.x, point.y, point.cluster_id)
            for point in forward.points
        }
        reverse_points = {
            point.id: (point.x, point.y, point.cluster_id)
            for point in reverse.points
        }
        self.assertEqual(forward_points, reverse_points)

        def pair_values(result):
            return {
                frozenset((pair.source_id, pair.target_id)): (
                    pair.raw_similarity,
                    pair.raw_distance,
                    pair.relative_similarity,
                    pair.layout_distance,
                )
                for pair in result.pairs
            }

        self.assertEqual(pair_values(forward), pair_values(reverse))
        self.assertEqual(
            [(cluster.id, cluster.exemplar_id, cluster.member_ids) for cluster in forward.clusters],
            [(cluster.id, cluster.exemplar_id, cluster.member_ids) for cluster in reverse.clusters],
        )

    def test_small_sets_use_explicit_raw_normalized_policy(self):
        result = build_semantic_geometry(
            [[1.0, 0.0], [0.8, 0.2], [0.0, 1.0]],
            ["item-a", "item-b", "item-c"],
        )

        self.assertFalse(result.metadata["centering_applied"])
        self.assertEqual(
            result.metadata["relative_vector_model"],
            "raw_l2_normalized_small_set_policy",
        )
        for pair in result.pairs:
            self.assertAlmostEqual(pair.relative_similarity, pair.raw_similarity)

    def test_zero_residual_set_fails_instead_of_switching_geometry(self):
        with self.assertRaisesRegex(GeometryInputError, "zero residual vector"):
            build_semantic_geometry(
                [[1.0, 0.0]] * 4,
                ["item-a", "item-b", "item-c", "item-d"],
            )
        with self.assertRaisesRegex(GeometryInputError, "projection is degenerate"):
            build_semantic_geometry(
                [[1.0, 0.0]] * 3,
                ["item-a", "item-b", "item-c"],
            )

    def test_quality_metadata_and_display_radius_are_bounded(self):
        result = build_semantic_geometry(
            [
                [4.0, 1.0, 0.0],
                [4.0, 0.8, 0.2],
                [4.0, -1.0, 0.0],
                [4.0, -0.8, -0.2],
                [4.0, 0.0, 1.0],
                [4.0, 0.0, 0.8],
            ],
            [f"item-{index}" for index in range(6)],
        )

        self.assertEqual(result.metadata["layout_model"], "set_centered_angular_mds_v1")
        self.assertEqual(result.metadata["distance_metric"], "cosine")
        self.assertEqual(
            result.metadata["layout_distance_metric"],
            "angular_distance_acos_over_pi",
        )
        self.assertGreaterEqual(result.metadata["projection_stress"], 0.0)
        self.assertLessEqual(result.metadata["projection_stress"], 1.0)
        self.assertGreaterEqual(result.metadata["neighbor_preservation_at_3"], 0.0)
        self.assertLessEqual(result.metadata["neighbor_preservation_at_3"], 1.0)
        self.assertEqual(result.metadata["neighbor_preservation_k"], 3)
        self.assertEqual(result.metadata["cluster_min_silhouette"], 0.08)
        max_radius = max(math.hypot(point.x, point.y) for point in result.points)
        self.assertAlmostEqual(max_radius, 0.52)

        payload = result.as_dict()
        self.assertEqual(len(payload["points"]), 6)
        self.assertEqual(len(payload["pairs"]), 15)
        self.assertIn("relative_similarity", payload["pairs"][0])
        self.assertIn("layout_distance", payload["pairs"][0])
        self.assertIn("representative_labels", payload["clusters"][0])
