import math
from unittest import TestCase

from .geometry import (
    MAX_CLUSTER_COUNT,
    GeometryInputError,
    build_semantic_geometry,
    build_semantic_geometry_variants,
)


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

    def test_raw_cosine_values_drive_layout_distance_and_centered_values_drive_clustering(self):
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
            pairs[(0, 1)].cluster_distance,
            math.acos(pairs[(0, 1)].relative_similarity) / math.pi,
        )
        self.assertAlmostEqual(
            pairs[(0, 1)].layout_distance,
            pairs[(0, 1)].raw_distance,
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
        self.assertGreater(opposing.cluster_distance, 0.9)
        self.assertAlmostEqual(opposing.layout_distance, opposing.raw_distance)
        self.assertGreater(pairs[(0, 1)].relative_similarity, 0.95)
        self.assertTrue(result.metadata["centering_applied"])
        self.assertEqual(result.metadata["relative_vector_model"], "set_centered_l2_residuals")

    def test_weighted_projection_keeps_the_raw_cosine_closest_pairs_visually_closest(self):
        labels = ["a", "b", "c", "d", "e"]
        result = build_semantic_geometry(
            [
                [1.0, 0.0, 0.0],
                [0.99, 0.1, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.99, 0.1],
                [0.0, 0.0, 1.0],
            ],
            labels,
            cluster_count=3,
        )
        coordinates = {point.index: (point.x, point.y) for point in result.points}
        pair_rows = [
            (
                pair.raw_distance,
                math.dist(
                    coordinates[pair.source_index],
                    coordinates[pair.target_index],
                ),
                {labels[pair.source_index], labels[pair.target_index]},
            )
            for pair in result.pairs
        ]

        semantic_closest = {
            frozenset(pair_labels)
            for _, _, pair_labels in sorted(pair_rows, key=lambda row: row[0])[:2]
        }
        projected_closest = {
            frozenset(pair_labels)
            for _, _, pair_labels in sorted(pair_rows, key=lambda row: row[1])[:2]
        }

        self.assertEqual(semantic_closest, {frozenset({"a", "b"}), frozenset({"c", "d"})})
        self.assertEqual(projected_closest, semantic_closest)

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
        self.assertEqual(result.metadata["cluster_method"], "average_linkage_silhouette_v1")
        self.assertEqual(result.metadata["cluster_selection_mode"], "silhouette")
        self.assertNotIn("requested_cluster_count", result.metadata)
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

    def test_fixed_cluster_count_cuts_strong_hierarchy_at_exact_requested_level(self):
        labels = [f"item-{index}" for index in range(9)]
        embeddings = [
            [10.0, 3.0, 0.0, 0.0],
            [10.0, 2.9, 0.1, 0.0],
            [10.0, 3.1, -0.1, 0.0],
            [10.0, 0.0, 3.0, 0.0],
            [10.0, 0.1, 2.9, 0.0],
            [10.0, -0.1, 3.1, 0.0],
            [10.0, 0.0, 0.0, 3.0],
            [10.0, 0.0, 0.1, 2.9],
            [10.0, 0.0, -0.1, 3.1],
        ]

        result = build_semantic_geometry(embeddings, labels, cluster_count=3)
        assignments = {point.label: point.cluster_id for point in result.points}

        self.assertEqual(result.metadata["cluster_count"], 3)
        self.assertEqual(result.metadata["cluster_method"], "average_linkage_fixed_count_v1")
        self.assertEqual(result.metadata["cluster_selection_mode"], "fixed_count")
        self.assertEqual(result.metadata["requested_cluster_count"], 3)
        self.assertGreater(result.metadata["cluster_silhouette"], 0.8)
        for start in (0, 3, 6):
            self.assertEqual(
                len({assignments[label] for label in labels[start : start + 3]}),
                1,
            )
        self.assertEqual(
            len({assignments[labels[start]] for start in (0, 3, 6)}),
            3,
        )

    def test_fixed_cluster_variants_share_projection_and_pair_geometry(self):
        labels = [f"item-{index}" for index in range(6)]
        embeddings = [
            [10.0, 3.0, 0.0, 0.0],
            [10.0, 2.8, 0.2, 0.0],
            [10.0, 0.0, 3.0, 0.0],
            [10.0, 0.2, 2.8, 0.0],
            [10.0, 0.0, 0.0, 3.0],
            [10.0, 0.0, 0.2, 2.8],
        ]

        variants = build_semantic_geometry_variants(
            embeddings,
            labels,
            cluster_counts=(2, 3, 4),
        )

        self.assertEqual(set(variants), {2, 3, 4})
        reference_coordinates = [(point.x, point.y) for point in variants[2].points]
        reference_pairs = variants[2].pairs
        for cluster_count, result in variants.items():
            self.assertEqual(result.metadata["cluster_count"], cluster_count)
            self.assertEqual(result.metadata["requested_cluster_count"], cluster_count)
            self.assertEqual(
                [(point.x, point.y) for point in result.points],
                reference_coordinates,
            )
            self.assertEqual(result.pairs, reference_pairs)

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

    def test_fixed_cluster_count_bypasses_silhouette_threshold_for_weak_structure(self):
        result = build_semantic_geometry(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            ["item-a", "item-b", "item-c", "item-d"],
            cluster_count=2,
        )

        self.assertEqual(result.metadata["cluster_count"], 2)
        self.assertEqual(len({point.cluster_id for point in result.points}), 2)
        self.assertLess(
            result.metadata["cluster_silhouette"],
            result.metadata["cluster_min_silhouette"],
        )

    def test_fixed_cluster_count_one_returns_single_cluster_with_diagnostic_silhouette(self):
        result = build_semantic_geometry(
            [
                [10.0, 2.0, 0.0],
                [10.0, 1.8, 0.2],
                [10.0, -2.0, 0.0],
                [10.0, -1.8, -0.2],
            ],
            ["item-a", "item-b", "item-c", "item-d"],
            cluster_count=1,
        )

        self.assertEqual(result.metadata["cluster_count"], 1)
        self.assertEqual(result.metadata["cluster_silhouette"], 0.0)
        self.assertEqual({point.cluster_id for point in result.points}, {0})

    def test_fixed_cluster_count_validates_public_max_item_bounds_and_bool(self):
        embeddings = [
            [1.0 if axis == index else 0.0 for axis in range(MAX_CLUSTER_COUNT)]
            for index in range(MAX_CLUSTER_COUNT)
        ]
        labels = [f"item-{index}" for index in range(MAX_CLUSTER_COUNT)]

        self.assertEqual(MAX_CLUSTER_COUNT, 6)
        result = build_semantic_geometry(
            embeddings,
            labels,
            cluster_count=MAX_CLUSTER_COUNT,
        )
        self.assertEqual(result.metadata["cluster_count"], MAX_CLUSTER_COUNT)
        self.assertTrue(all(cluster.size == 1 for cluster in result.clusters))

        for invalid_count in (True, False, 1.5, "2", 0, -1, MAX_CLUSTER_COUNT + 1):
            with self.subTest(cluster_count=invalid_count):
                with self.assertRaises(GeometryInputError):
                    build_semantic_geometry(
                        embeddings,
                        labels,
                        cluster_count=invalid_count,
                    )

        with self.assertRaises(GeometryInputError):
            build_semantic_geometry(
                embeddings[:3],
                labels[:3],
                cluster_count=4,
            )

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

    def test_fixed_cluster_count_is_deterministic_under_input_reordering(self):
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
        forward = build_semantic_geometry(
            embeddings,
            labels,
            ids=ids,
            cluster_count=3,
        )
        reverse = build_semantic_geometry(
            list(reversed(embeddings)),
            list(reversed(labels)),
            ids=list(reversed(ids)),
            cluster_count=3,
        )

        self.assertEqual(
            {point.id: point.cluster_id for point in forward.points},
            {point.id: point.cluster_id for point in reverse.points},
        )
        self.assertEqual(
            [(cluster.id, cluster.exemplar_id, cluster.member_ids) for cluster in forward.clusters],
            [(cluster.id, cluster.exemplar_id, cluster.member_ids) for cluster in reverse.clusters],
        )
        self.assertEqual(
            forward.metadata["cluster_silhouette"],
            reverse.metadata["cluster_silhouette"],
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

        self.assertEqual(result.metadata["layout_model"], "raw_cosine_weighted_smacof_v1")
        self.assertEqual(result.metadata["distance_metric"], "cosine")
        self.assertEqual(
            result.metadata["layout_distance_metric"],
            "raw_cosine_distance_1_minus_cosine",
        )
        self.assertEqual(result.metadata["projection_method"], "weighted_metric_smacof_2d")
        self.assertEqual(result.metadata["layout_weight_model"], "inverse_distance_with_floor")
        self.assertGreater(result.metadata["projection_iterations"], 0)
        self.assertGreaterEqual(result.metadata["projection_stress"], 0.0)
        self.assertLessEqual(result.metadata["projection_stress"], 1.0)
        self.assertGreaterEqual(result.metadata["weighted_projection_stress"], 0.0)
        self.assertLessEqual(result.metadata["weighted_projection_stress"], 1.0)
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
        self.assertIn("cluster_distance", payload["pairs"][0])
        self.assertIn("layout_distance", payload["pairs"][0])
        self.assertIn("representative_labels", payload["clusters"][0])
