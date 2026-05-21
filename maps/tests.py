from types import SimpleNamespace
from unittest.mock import patch

from django.contrib.auth.models import User
from django.test import Client, TestCase
from django.urls import reverse
from django.utils import timezone

from .models import ConceptMap, ConceptMapVersion, MapOfDaySelection
from .services import (
    GraphInputError,
    build_edge_records,
    cosine_similarity,
    create_map_draft,
    fork_version,
    generate_graph_payload,
    map_of_day_version,
    parse_concepts,
    publish_map,
    update_map_draft,
)


class FakeOpenAI:
    class Responses:
        def create(self, **kwargs):
            return SimpleNamespace(output_text='{"concepts": ["shadow", "memory", "myth"]}')

    class Embeddings:
        vectors = {
            "memory": [1.0, 0.0, 0.0],
            "dream": [0.92, 0.08, 0.0],
            "shadow": [0.86, 0.14, 0.0],
            "myth": [0.75, 0.2, 0.05],
            "city": [0.0, 1.0, 0.0],
            "ritual": [0.0, 0.92, 0.08],
            "machine": [0.0, 0.0, 1.0],
        }

        def create(self, *, model, input):
            data = [
                SimpleNamespace(index=index, embedding=self.vectors.get(label.split(":")[0].casefold(), [0.2, 0.2, 0.2]))
                for index, label in enumerate(input)
            ]
            return SimpleNamespace(data=data)

    def __init__(self):
        self.responses = self.Responses()
        self.embeddings = self.Embeddings()


class GraphServiceTests(TestCase):
    def test_parse_concepts_normalizes_and_dedupes(self):
        concepts = parse_concepts(" Memory \nDream, memory\ncity ")

        self.assertEqual([item.label for item in concepts], ["Memory", "Dream", "city"])
        self.assertEqual([item.normalized_label for item in concepts], ["memory", "dream", "city"])

    def test_parse_concepts_rejects_empty_input(self):
        with self.assertRaises(GraphInputError):
            parse_concepts("memory, memory")

    def test_cosine_similarity_and_top_k_edges(self):
        self.assertAlmostEqual(cosine_similarity([1, 0], [1, 0]), 1.0)
        edges = build_edge_records(
            [[1, 0], [0.9, 0.1], [0, 1]],
            threshold=0.35,
            top_k=1,
        )

        self.assertEqual(len(edges), 1)
        self.assertEqual(edges[0]["source_index"], 0)
        self.assertEqual(edges[0]["target_index"], 1)

    def test_generate_graph_expands_and_dedupes_ai_terms(self):
        payload = generate_graph_payload(
            "memory\ndream",
            title="Archetype Map",
            expand=True,
            client=FakeOpenAI(),
        )

        labels = [node["label"] for node in payload["node_records"]]
        self.assertEqual(labels, ["memory", "dream", "shadow", "myth"])
        self.assertEqual(payload["model_metadata"]["expanded_count"], 2)
        self.assertEqual(payload["graph_json"]["meta"]["node_count"], 4)
        self.assertEqual(payload["model_metadata"]["relationship_mode"], "clustered")

    def test_generate_graph_uses_expansion_descriptions_for_embedding_context(self):
        class DescribingOpenAI(FakeOpenAI):
            class Responses:
                def create(self, **kwargs):
                    return SimpleNamespace(
                        output_text=(
                            '{"input_concepts":[{"label":"memory","description":"stored recollection"},'
                            '{"label":"dream","description":"sleep imagery"}],'
                            '"concepts":[{"label":"myth","description":"traditional symbolic story"},'
                            '{"label":"ritual","description":"formal repeated ceremony"},'
                            '{"label":"shadow","description":"hidden aspect"}]}'
                        )
                    )

            class Embeddings(FakeOpenAI.Embeddings):
                def __init__(self):
                    self.inputs = []

                def create(self, *, model, input):
                    self.inputs = input
                    return super().create(model=model, input=input)

        client = DescribingOpenAI()
        payload = generate_graph_payload("memory\ndream", expand=True, client=client)

        self.assertIn("memory: stored recollection", client.embeddings.inputs)
        self.assertEqual(payload["node_records"][0]["description"], "stored recollection")
        self.assertEqual(payload["model_metadata"]["described_count"], 5)

    def test_clustered_relationship_mode_filters_weaker_bridges(self):
        payload = generate_graph_payload(
            "cat\ndog\nhorse\nwhale\nshark\nfrog\nsnail",
            expand=False,
            relationship_mode="clustered",
            client=FakeOpenAI(),
        )

        self.assertEqual(payload["model_metadata"]["threshold"], 0.42)
        self.assertEqual(payload["model_metadata"]["weight_curve"], "square")


class PublishVersioningTests(TestCase):
    def setUp(self):
        self.owner = User.objects.create_user(username="owner", password="test-pass")
        self.other = User.objects.create_user(username="other", password="test-pass")

    @patch("maps.services._openai_client", return_value=FakeOpenAI())
    def test_publish_creates_immutable_incrementing_versions(self, _client):
        concept_map = create_map_draft(
            self.owner,
            title="First",
            raw_input="memory\ndream\ncity",
            expand=False,
        )
        version_one = publish_map(concept_map)

        update_map_draft(
            concept_map,
            title="Second",
            raw_input="memory\ndream\nritual",
            expand=False,
        )
        version_two = publish_map(concept_map)

        version_one.refresh_from_db()
        concept_map.refresh_from_db()
        self.assertEqual(version_one.version_number, 1)
        self.assertEqual(version_one.title, "First")
        self.assertEqual(version_two.version_number, 2)
        self.assertEqual(concept_map.latest_published_version, version_two)
        self.assertFalse(concept_map.has_unpublished_changes)
        self.assertEqual(version_two.nodes.count(), 3)

    @patch("maps.services._openai_client", return_value=FakeOpenAI())
    def test_fork_copies_viewed_published_version_to_private_draft(self, _client):
        concept_map = create_map_draft(
            self.owner,
            title="Source",
            raw_input="memory\ndream\ncity",
            expand=False,
        )
        version = publish_map(concept_map)

        forked = fork_version(version, self.other)

        self.assertEqual(forked.owner, self.other)
        self.assertEqual(forked.forked_from_version, version)
        self.assertIsNone(forked.latest_published_version)
        self.assertEqual(forked.draft_graph_json["meta"]["node_count"], version.graph_json["meta"]["node_count"])

    @patch("maps.services._openai_client", return_value=FakeOpenAI())
    def test_map_of_day_uses_editorial_selection_then_fallback(self, _client):
        first_map = create_map_draft(self.owner, title="Editorial", raw_input="memory\ndream", expand=False)
        first_version = publish_map(first_map)
        second_map = create_map_draft(self.owner, title="Latest", raw_input="city\nritual", expand=False)
        second_version = publish_map(second_map)
        MapOfDaySelection.objects.create(date=timezone.localdate(), version=first_version)

        self.assertEqual(map_of_day_version(), first_version)

        MapOfDaySelection.objects.all().delete()
        self.assertEqual(map_of_day_version(), second_version)


class MapApiTests(TestCase):
    def setUp(self):
        self.owner = User.objects.create_user(username="owner", password="test-pass")
        self.other = User.objects.create_user(username="other", password="test-pass")
        self.client = Client()

    def test_create_requires_authentication(self):
        response = self.client.post(
            "/api/maps/",
            data={"title": "Test", "concepts": "memory\ndream", "expand": False},
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 401)

    @patch("maps.services._openai_client", return_value=FakeOpenAI())
    def test_create_publish_fetch_list_and_fork(self, _client):
        self.client.force_login(self.owner)
        create_response = self.client.post(
            "/api/maps/",
            data={"title": "API Map", "concepts": "memory\ndream\ncity", "expand": False},
            content_type="application/json",
        )
        self.assertEqual(create_response.status_code, 200)
        public_id = create_response.json()["public_id"]

        list_response = self.client.get("/api/maps/")
        self.assertEqual(list_response.json(), [])

        publish_response = self.client.post(f"/api/maps/{public_id}/publish/")
        self.assertEqual(publish_response.status_code, 200)
        self.assertEqual(publish_response.json()["version"], 1)

        list_response = self.client.get("/api/maps/")
        self.assertEqual(len(list_response.json()), 1)

        latest_response = self.client.get(f"/api/maps/{public_id}/")
        self.assertEqual(latest_response.status_code, 200)
        self.assertEqual(latest_response.json()["latest_version"]["title"], "API Map")

        self.client.force_login(self.other)
        update_response = self.client.patch(
            f"/api/maps/{public_id}/draft/",
            data={"title": "Blocked", "concepts": "city\nritual", "expand": False},
            content_type="application/json",
        )
        self.assertEqual(update_response.status_code, 403)

        fork_response = self.client.post(f"/api/maps/{public_id}/versions/1/fork/")
        self.assertEqual(fork_response.status_code, 200)
        self.assertTrue(ConceptMap.objects.get(public_id=fork_response.json()["public_id"]).draft_graph_json)

    @patch("maps.services._openai_client", return_value=FakeOpenAI())
    def test_private_draft_hidden_from_non_owner(self, _client):
        concept_map = create_map_draft(
            self.owner,
            title="Private",
            raw_input="memory\ndream",
            expand=False,
        )

        self.client.force_login(self.other)
        response = self.client.get(f"/api/maps/{concept_map.public_id}/")

        self.assertEqual(response.status_code, 404)


class TemplateSmokeTests(TestCase):
    def setUp(self):
        self.owner = User.objects.create_user(username="owner", password="test-pass")
        self.client = Client()

    @patch("maps.services._openai_client", return_value=FakeOpenAI())
    def test_homepage_renders_editorial_and_fallback_map_of_day(self, _client):
        first_map = create_map_draft(self.owner, title="Editorial", raw_input="memory\ndream", expand=False)
        first_version = publish_map(first_map)
        second_map = create_map_draft(self.owner, title="Latest", raw_input="city\nritual", expand=False)
        publish_map(second_map)
        MapOfDaySelection.objects.create(date=timezone.localdate(), version=first_version)

        response = self.client.get(reverse("maps:index"))
        self.assertContains(response, "Editorial")
        self.assertContains(response, "Map of the Day")

        MapOfDaySelection.objects.all().delete()
        response = self.client.get(reverse("maps:index"))
        self.assertContains(response, "Latest")
        self.assertContains(response, "Latest Published Artifact")

    @patch("maps.services._openai_client", return_value=FakeOpenAI())
    def test_owner_detail_renders_private_draft_state(self, _client):
        self.client.force_login(self.owner)
        concept_map = create_map_draft(self.owner, title="Draft", raw_input="memory\ndream", expand=False)

        response = self.client.get(reverse("maps:detail", args=[concept_map.public_id]))

        self.assertContains(response, "Private Draft")
        self.assertContains(response, "Publish")

    @patch("maps.services._openai_client", return_value=FakeOpenAI())
    def test_published_version_renders_read_only_fork_action(self, _client):
        concept_map = create_map_draft(self.owner, title="Public", raw_input="memory\ndream", expand=False)
        version = publish_map(concept_map)

        response = self.client.get(reverse("maps:version", args=[concept_map.public_id, version.version_number]))

        self.assertContains(response, "Read-only")
        self.assertContains(response, "Log in to Fork")
