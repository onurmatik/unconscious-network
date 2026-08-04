from django.contrib.auth.models import User
from django.db import connection
from django.db.migrations.executor import MigrationExecutor
from django.test import TransactionTestCase
from django.utils import timezone


class LegacyAnchorMigrationTests(TransactionTestCase):
    migrate_from = [("maps", "0005_delete_mapofdayselection")]
    migrate_to = [("maps", "0006_mapanchor_mapanchorevaluation_and_more")]

    def setUp(self):
        super().setUp()
        executor = MigrationExecutor(connection)
        executor.migrate(self.migrate_from)
        old_apps = executor.loader.project_state(self.migrate_from).apps

        owner = User.objects.create_user(username="legacy-anchor-owner", password="test-pass")
        ConceptMap = old_apps.get_model("maps", "ConceptMap")
        ConceptMapVersion = old_apps.get_model("maps", "ConceptMapVersion")
        ConceptNode = old_apps.get_model("maps", "ConceptNode")

        draft_revision = timezone.now()
        draft_anchor = {
            "label": "dream",
            "embedding_text": "dream: private contextual text",
            "provider": "openai",
            "model": "draft-embedding-model",
            "score_method": "within_map_min_max",
        }
        published_anchor = {
            "label": "freedom",
            "embedding_text": "freedom: public contextual text",
            "provider": "openai",
            "model": "published-embedding-model",
            "score_method": "within_map_min_max",
        }
        concept_map = ConceptMap.objects.create(
            owner_id=owner.id,
            draft_title="Legacy anchors",
            draft_raw_input="cat\ndog",
            draft_model_metadata={
                "anchor": draft_anchor,
                "embedding_provider": "openai",
                "embedding_model": "draft-embedding-model",
                "embedding_dimensions": 3,
            },
            draft_graph_json={
                "nodes": [{"id": "0"}, {"id": "1"}],
                "meta": {"anchor": draft_anchor},
            },
            draft_node_records=[
                {
                    "index": 0,
                    "projection_metadata": {
                        "anchor_similarity": 0.9,
                        "anchor_score": 1.0,
                        "anchor_rank": 1,
                    },
                },
                {
                    "index": 1,
                    "projection_metadata": {
                        "anchor_similarity": 0.2,
                        "anchor_score": 0.0,
                        "anchor_rank": 2,
                    },
                },
            ],
            draft_updated_at=draft_revision,
        )
        legacy_graph = {
            "nodes": [{"id": "0"}, {"id": "1"}],
            "meta": {"anchor": published_anchor},
        }
        version = ConceptMapVersion.objects.create(
            concept_map=concept_map,
            version_number=1,
            title="Legacy anchors",
            raw_input="cat\ndog",
            model_metadata={
                "anchor": published_anchor,
                "embedding_provider": "openai",
                "embedding_model": "published-embedding-model",
                "embedding_dimensions": 3,
            },
            graph_json=legacy_graph,
        )
        ConceptNode.objects.create(
            version=version,
            label="cat",
            normalized_label="cat",
            source_type="user",
            embedding_vector=[1.0, 0.0, 0.0],
            projection_metadata={
                "anchor_similarity": 0.8,
                "anchor_score": 1.0,
                "anchor_rank": 1,
            },
            cluster=0,
        )
        ConceptNode.objects.create(
            version=version,
            label="dog",
            normalized_label="dog",
            source_type="user",
            embedding_vector=[0.8, 0.2, 0.0],
            projection_metadata={
                "anchor_similarity": 0.4,
                "anchor_score": 0.0,
                "anchor_rank": 2,
            },
            cluster=0,
        )
        concept_map.latest_published_version_id = version.id
        concept_map.save(update_fields=["latest_published_version"])
        self.map_id = concept_map.id
        self.version_id = version.id
        self.legacy_graph = legacy_graph

        executor = MigrationExecutor(connection)
        executor.migrate(self.migrate_to)
        self.apps = executor.loader.project_state(self.migrate_to).apps

    def test_migrates_distinct_legacy_lenses_and_cached_overlays_without_rewriting_version(self):
        ConceptMapVersion = self.apps.get_model("maps", "ConceptMapVersion")
        MapAnchor = self.apps.get_model("maps", "MapAnchor")
        MapAnchorEvaluation = self.apps.get_model("maps", "MapAnchorEvaluation")

        anchors = list(MapAnchor.objects.filter(concept_map_id=self.map_id).order_by("label"))
        self.assertEqual([anchor.label for anchor in anchors], ["dream", "freedom"])
        self.assertTrue(all(anchor.visibility == "public" for anchor in anchors))
        self.assertEqual([anchor.label for anchor in anchors if anchor.is_default], ["freedom"])

        published = MapAnchorEvaluation.objects.get(version_id=self.version_id)
        self.assertEqual(published.anchor.label, "freedom")
        self.assertEqual(published.node_overlay["0"]["anchor_rank"], 1)
        draft = MapAnchorEvaluation.objects.get(version__isnull=True)
        self.assertEqual(draft.anchor.label, "dream")
        self.assertEqual(draft.node_overlay["1"]["anchor_score"], 0.0)

        version = ConceptMapVersion.objects.get(pk=self.version_id)
        self.assertEqual(version.graph_json, self.legacy_graph)

