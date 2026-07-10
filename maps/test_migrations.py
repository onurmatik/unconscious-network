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
