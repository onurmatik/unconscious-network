from copy import deepcopy
from datetime import date

from django.db import connection
from django.db.migrations.executor import MigrationExecutor
from django.test import TransactionTestCase


class DeletePreContractMapsMigrationTests(TransactionTestCase):
    migrate_from = ("maps", "0001_initial")
    migrate_to = ("maps", "0002_delete_legacy_graphs")

    def setUp(self):
        executor = MigrationExecutor(connection)
        executor.migrate([self.migrate_from])
        old_apps = executor.loader.project_state([self.migrate_from]).apps
        self._seed_old_state(old_apps)

        executor = MigrationExecutor(connection)
        executor.migrate([self.migrate_to])
        self.apps = executor.loader.project_state([self.migrate_to]).apps

    def tearDown(self):
        executor = MigrationExecutor(connection)
        executor.migrate(executor.loader.graph.leaf_nodes())
        super().tearDown()

    def _seed_old_state(self, apps):
        User = apps.get_model("auth", "User")
        ConceptMap = apps.get_model("maps", "ConceptMap")
        ConceptMapVersion = apps.get_model("maps", "ConceptMapVersion")
        MapOfDaySelection = apps.get_model("maps", "MapOfDaySelection")

        owner = User.objects.create(username="migration-owner")

        def create_map(title, draft_layout):
            return ConceptMap.objects.create(
                owner=owner,
                draft_title=title,
                draft_graph_json={"meta": {"layout_model": draft_layout}},
                draft_model_metadata={},
                draft_node_records=[],
                draft_edge_records=[],
            )

        semantic_layout = "set_centered_angular_mds_v1"
        valid_map = create_map("valid", semantic_layout)
        valid_version = ConceptMapVersion.objects.create(
            concept_map=valid_map,
            version_number=1,
            title="valid",
            raw_input="a\nb",
            graph_json={"meta": {"layout_model": semantic_layout}},
        )
        valid_map.latest_published_version = valid_version
        valid_map.save(update_fields=["latest_published_version"])

        for layout in (
            "all_pair_cosine_distance",
            "sparse_edge_fallback",
            "anchor_relative_similarity",
        ):
            create_map(layout, layout)

        mixed_map = create_map("mixed", semantic_layout)
        legacy_version = ConceptMapVersion.objects.create(
            concept_map=mixed_map,
            version_number=1,
            title="mixed legacy version",
            raw_input="a\nb",
            graph_json={"meta": {"layout_model": "all_pair_cosine_distance"}},
        )
        mixed_map.latest_published_version = legacy_version
        mixed_map.save(update_fields=["latest_published_version"])
        MapOfDaySelection.objects.create(
            date=date(2026, 7, 10),
            version=legacy_version,
            note="must cascade",
        )

    def test_all_pre_contract_maps_and_related_rows_are_deleted(self):
        ConceptMap = self.apps.get_model("maps", "ConceptMap")
        ConceptMapVersion = self.apps.get_model("maps", "ConceptMapVersion")
        MapOfDaySelection = self.apps.get_model("maps", "MapOfDaySelection")

        self.assertEqual(ConceptMap.objects.count(), 0)
        self.assertEqual(ConceptMapVersion.objects.count(), 0)
        self.assertEqual(MapOfDaySelection.objects.count(), 0)


class RawCosineWeightedSmacofMigrationTests(TransactionTestCase):
    migrate_from = ("maps", "0007_map_briefs")
    migrate_to = ("maps", "0008_raw_cosine_weighted_smacof_layout")

    def setUp(self):
        executor = MigrationExecutor(connection)
        executor.migrate([self.migrate_from])
        old_apps = executor.loader.project_state([self.migrate_from]).apps
        self._map_id, self._version_id = self._seed_old_state(old_apps)

        executor = MigrationExecutor(connection)
        executor.migrate([self.migrate_to])
        self.apps = executor.loader.project_state([self.migrate_to]).apps

    def tearDown(self):
        executor = MigrationExecutor(connection)
        executor.migrate(executor.loader.graph.leaf_nodes())
        super().tearDown()

    def _seed_old_state(self, apps):
        User = apps.get_model("auth", "User")
        ConceptMap = apps.get_model("maps", "ConceptMap")
        ConceptMapVersion = apps.get_model("maps", "ConceptMapVersion")
        ConceptNode = apps.get_model("maps", "ConceptNode")

        owner = User.objects.create(username="projection-migration-owner")
        embeddings = [
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.9, 0.1],
        ]
        labels = ["alpha", "beta", "gamma", "delta"]
        records = [
            {
                "index": index,
                "label": label,
                "normalized_label": label,
                "source_type": "user",
                "embedding_vector": embedding,
                "projection_metadata": {"x": index * 0.1, "y": 0.0},
                "cluster": index % 2,
                "degree": 0,
            }
            for index, (label, embedding) in enumerate(zip(labels, embeddings, strict=True))
        ]
        old_graph = {
            "nodes": [
                {
                    "id": str(index),
                    "label": label,
                    "x": index * 0.1,
                    "y": 0.0,
                    "cluster": index % 2,
                }
                for index, label in enumerate(labels)
            ],
            "edges": [],
            "distances": [],
            "meta": {
                "layout_model": "set_centered_angular_mds_v1",
                "cluster_count": 2,
                "clusters": [
                    {"id": 0, "label": "first cluster"},
                    {"id": 1, "label": "second cluster"},
                ],
            },
        }
        concept_map = ConceptMap.objects.create(
            owner=owner,
            draft_title="old projection",
            draft_raw_input="\n".join(labels),
            draft_graph_json=deepcopy(old_graph),
            draft_model_metadata=deepcopy(old_graph["meta"]),
            draft_node_records=deepcopy(records),
        )
        version = ConceptMapVersion.objects.create(
            concept_map=concept_map,
            version_number=1,
            title="old projection",
            raw_input="\n".join(labels),
            graph_json=deepcopy(old_graph),
            model_metadata=deepcopy(old_graph["meta"]),
        )
        for record in records:
            ConceptNode.objects.create(
                version=version,
                label=record["label"],
                normalized_label=record["normalized_label"],
                source_type=record["source_type"],
                embedding_vector=record["embedding_vector"],
                projection_metadata=record["projection_metadata"],
                cluster=record["cluster"],
            )
        return concept_map.pk, version.pk

    def test_reprojects_drafts_versions_and_persisted_node_coordinates(self):
        ConceptMap = self.apps.get_model("maps", "ConceptMap")
        ConceptMapVersion = self.apps.get_model("maps", "ConceptMapVersion")
        ConceptNode = self.apps.get_model("maps", "ConceptNode")

        concept_map = ConceptMap.objects.get(pk=self._map_id)
        version = ConceptMapVersion.objects.get(pk=self._version_id)
        version_nodes = list(
            ConceptNode.objects.filter(version_id=version.pk).order_by("id")
        )

        for graph in (concept_map.draft_graph_json, version.graph_json):
            self.assertEqual(
                graph["meta"]["layout_model"],
                "raw_cosine_weighted_smacof_v1",
            )
            self.assertEqual(len(graph["distances"]), 6)
            self.assertEqual(graph["meta"]["cluster_count"], 2)
            self.assertEqual(len(graph["meta"]["clusters"]), 2)
            self.assertTrue(
                all(
                    pair["layout_distance"] == pair["distance"]
                    and "cluster_distance" in pair
                    for pair in graph["distances"]
                )
            )
        self.assertEqual(
            [
                (node.projection_metadata["x"], node.projection_metadata["y"])
                for node in version_nodes
            ],
            [(node["x"], node["y"]) for node in version.graph_json["nodes"]],
        )


class MapBriefMigrationTests(TransactionTestCase):
    migrate_from = ("maps", "0006_mapanchor_mapanchorevaluation_and_more")
    migrate_to = ("maps", "0007_map_briefs")

    def setUp(self):
        executor = MigrationExecutor(connection)
        executor.migrate([self.migrate_from])
        old_apps = executor.loader.project_state([self.migrate_from]).apps
        self._map_id, self._version_id = self._seed_old_state(old_apps)

        executor = MigrationExecutor(connection)
        executor.migrate([self.migrate_to])
        self.apps = executor.loader.project_state([self.migrate_to]).apps

    def tearDown(self):
        executor = MigrationExecutor(connection)
        executor.migrate(executor.loader.graph.leaf_nodes())
        super().tearDown()

    def _seed_old_state(self, apps):
        User = apps.get_model("auth", "User")
        ConceptMap = apps.get_model("maps", "ConceptMap")
        ConceptMapVersion = apps.get_model("maps", "ConceptMapVersion")
        MapGenerationJob = apps.get_model("maps", "MapGenerationJob")

        owner = User.objects.create(username="brief-migration-owner")
        concept_map = ConceptMap.objects.create(
            owner=owner,
            draft_title="Religions",
            draft_raw_input="broken item one\nbroken item two",
            draft_model_metadata={"generation_source": "draft_sidebar"},
            draft_node_records=[],
            draft_edge_records=[],
        )
        version = ConceptMapVersion.objects.create(
            concept_map=concept_map,
            version_number=1,
            title="Religions",
            raw_input="religions and belief systems",
            model_metadata={"generation_source": "ai_seed"},
            graph_json={},
        )
        concept_map.latest_published_version = version
        concept_map.save(update_fields=["latest_published_version"])
        MapGenerationJob.objects.create(
            owner=owner,
            concept_map=concept_map,
            operation="create",
            status="succeeded",
            input_payload={"seed": "original religions brief"},
        )
        return concept_map.pk, version.pk

    def test_briefs_are_backfilled_from_creation_job_and_seed_version(self):
        ConceptMap = self.apps.get_model("maps", "ConceptMap")
        ConceptMapVersion = self.apps.get_model("maps", "ConceptMapVersion")

        concept_map = ConceptMap.objects.get(pk=self._map_id)
        version = ConceptMapVersion.objects.get(pk=self._version_id)

        self.assertEqual(concept_map.draft_brief, "original religions brief")
        self.assertEqual(version.brief, "religions and belief systems")
