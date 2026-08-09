from unittest import TestCase

import numpy as np

from maps.geometry import build_semantic_geometry

from .datasets import DATASETS, dataset_by_name
from .metrics import evaluate_layout, feature_variants, geometry_distance_matrix
from .providers import configs_for_profile


class SemanticGeometryEvalTests(TestCase):
    def test_dataset_matrix_covers_requested_families_and_languages(self):
        families = {dataset.family for dataset in DATASETS}
        languages = {dataset.language for dataset in DATASETS}

        self.assertTrue(
            {"animals", "plants", "living_things", "public_figures", "historic_events", "adversarial", "nonsense"}
            <= families
        )
        self.assertTrue({"en", "tr", "mixed", "synthetic"} <= languages)
        self.assertGreaterEqual(len(DATASETS), 16)

    def test_full_profile_covers_openai_dimensions_and_cohere_input_types(self):
        configs = configs_for_profile("full", ("openai", "cohere"))
        openai = {(config.model, config.dimensions) for config in configs if config.provider == "openai"}
        cohere = {
            (config.model, config.dimensions, config.input_type)
            for config in configs
            if config.provider == "cohere"
        }

        self.assertIn(("text-embedding-3-small", 256), openai)
        self.assertIn(("text-embedding-3-small", 1536), openai)
        self.assertIn(("text-embedding-3-large", 3072), openai)
        self.assertIn(("embed-v4.0", 1024, "clustering"), cohere)
        self.assertIn(("embed-v4.0", 1024, "classification"), cohere)
        self.assertIn(("embed-v4.0", 1024, "search_document"), cohere)
        self.assertIn(("embed-multilingual-v3.0", 1024, "clustering"), cohere)

    def test_eval_distance_variants_match_application_layout_and_cluster_geometry(self):
        vectors = np.asarray(
            [
                [10.0, 2.0, 0.0],
                [10.0, 1.8, 0.2],
                [10.0, -2.0, 0.0],
                [10.0, -1.8, -0.2],
            ]
        )
        labels = ["a", "b", "c", "d"]
        app = build_semantic_geometry(vectors.tolist(), labels)
        expected_layout = geometry_distance_matrix(vectors, "raw_cosine")
        expected_cluster = geometry_distance_matrix(vectors, "centered_angular")

        for pair in app.pairs:
            self.assertAlmostEqual(
                pair.layout_distance,
                expected_layout[pair.source_index, pair.target_index],
                places=12,
            )
            self.assertAlmostEqual(
                pair.cluster_distance,
                expected_cluster[pair.source_index, pair.target_index],
                places=12,
            )

    def test_nonsense_score_rewards_refusing_to_split(self):
        dataset = dataset_by_name("nonsense_flat")
        vectors = np.eye(dataset.size)
        evaluation = evaluate_layout(dataset, vectors, "raw_cosine")

        self.assertEqual(evaluation.metrics["cluster_count"], 1)
        self.assertEqual(evaluation.metrics["unstructured_score"], 1.0)

    def test_feature_study_includes_selection_weighting_and_pca(self):
        rng = np.random.default_rng(7)
        vectors = rng.normal(size=(12, 512))
        variants = feature_variants(vectors, include_study=True)

        self.assertIn("local_prefix_256", variants)
        self.assertIn("local_top_variance_256", variants)
        self.assertIn("local_variance_weighted", variants)
        self.assertIn("local_standardized", variants)
        self.assertIn("local_pca_set_rank", variants)
