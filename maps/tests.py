import json
from types import SimpleNamespace
from unittest.mock import patch

from django.contrib.auth.models import User
from django.test import Client, TestCase
from django.urls import reverse
from django.utils import timezone

from .models import ConceptMap, ConceptMapVersion, MapOfDaySelection
from .services import (
    ConceptTerm,
    GraphInputError,
    build_distance_records,
    build_edge_records,
    cosine_similarity,
    create_map_draft,
    create_map_draft_from_seed,
    fork_version,
    generate_graph_payload,
    map_of_day_version,
    parse_concepts,
    publish_map,
    remove_map_draft_element,
    terms_from_element_payload,
    update_map_draft,
    update_map_draft_title,
    update_map_draft_from_terms,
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

        def __init__(self):
            self.inputs = []

        def create(self, *, model, input):
            self.inputs = input
            data = [
                SimpleNamespace(index=index, embedding=self.vectors.get(label.split(":")[0].casefold(), [0.2, 0.2, 0.2]))
                for index, label in enumerate(input)
            ]
            return SimpleNamespace(data=data)

    def __init__(self):
        self.responses = self.Responses()
        self.embeddings = self.Embeddings()


class SeedOpenAI(FakeOpenAI):
    class Responses:
        def create(self, **kwargs):
            schema_name = kwargs["text"]["format"]["name"]
            payload = json.loads(kwargs.get("input") or "{}")

            if schema_name == "map_seed_interpretation":
                seed = payload.get("seed", "")
                if seed == "pet animals":
                    return SimpleNamespace(
                        output_text=json.dumps(
                            {
                                "input_type": "set_description",
                                "title": "Pet Animal Field",
                                "relationship_mode": "clustered",
                                "elements": [
                                    {"label": "cat", "description": "small domesticated feline"},
                                    {"label": "dog", "description": "domesticated canine companion"},
                                    {"label": "fish", "description": "aquatic companion animal"},
                                ],
                            }
                        )
                    )
                return SimpleNamespace(
                    output_text=json.dumps(
                        {
                            "input_type": "list",
                            "title": "Pet Companions",
                            "relationship_mode": "broad",
                            "elements": [
                                {"label": "cat", "description": "small domesticated feline"},
                                {"label": "dog", "description": "domesticated canine companion"},
                                {"label": "fish", "description": "aquatic companion animal"},
                            ],
                        }
                    )
                )

            if schema_name == "draft_element_descriptions":
                labels = [item["label"] for item in payload.get("elements", [])]
                return SimpleNamespace(
                    output_text=json.dumps(
                        {
                            "title": "Edited Pet Map",
                            "elements": [
                                {"label": label, "description": f"{label} description"}
                                for label in labels
                            ],
                        }
                    )
                )

            if schema_name == "concept_expansion":
                return SimpleNamespace(
                    output_text=json.dumps(
                        {
                            "input_concepts": [
                                {"label": "cat", "description": "small domesticated feline"},
                                {"label": "dog", "description": "domesticated canine companion"},
                            ],
                            "concepts": [
                                {"label": "fish", "description": "aquatic companion animal"},
                            ],
                        }
                    )
                )

            return SimpleNamespace(output_text="{}")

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

    def test_distance_records_include_all_pairs_and_cosine_distance(self):
        three_node_distances = build_distance_records([[1, 0], [0, 1], [1, 1]])
        four_node_distances = build_distance_records([[1, 0], [0, 1], [1, 1], [1, -1]])

        self.assertEqual(len(three_node_distances), 3)
        self.assertEqual(len(four_node_distances), 6)
        diagonal_distance = next(
            record
            for record in three_node_distances
            if record["source_index"] == 0 and record["target_index"] == 2
        )
        self.assertAlmostEqual(diagonal_distance["similarity"], 0.707107)
        self.assertAlmostEqual(diagonal_distance["distance"], 0.292893)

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
        self.assertEqual(payload["graph_json"]["meta"]["distance_count"], 6)
        self.assertEqual(payload["graph_json"]["meta"]["layout_model"], "all_pair_cosine_distance")
        self.assertEqual(len(payload["graph_json"]["distances"]), 6)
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
        self.assertNotIn("description", payload["graph_json"]["nodes"][0])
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

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_seed_list_interpretation_preserves_labels_and_ai_metadata(self, _client):
        owner = User.objects.create_user(username="seed-owner", password="test-pass")

        concept_map = create_map_draft_from_seed(owner, seed="cat, dog, fish")

        labels = [record["label"] for record in concept_map.draft_node_records]
        self.assertEqual(labels, ["cat", "dog", "fish"])
        self.assertEqual(concept_map.draft_title, "Pet Companions")
        self.assertEqual(concept_map.draft_model_metadata["input_type"], "list")
        self.assertEqual(concept_map.draft_model_metadata["relationship_mode"], "broad")
        self.assertEqual(concept_map.draft_node_records[1]["description"], "domesticated canine companion")

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_seed_set_description_generates_ai_elements(self, _client):
        owner = User.objects.create_user(username="set-owner", password="test-pass")

        concept_map = create_map_draft_from_seed(owner, seed="pet animals")

        self.assertEqual(concept_map.draft_title, "Pet Animal Field")
        self.assertEqual(concept_map.draft_model_metadata["input_type"], "set_description")
        self.assertEqual(
            {record["source_type"] for record in concept_map.draft_node_records},
            {"ai_expanded"},
        )
        self.assertEqual(concept_map.draft_graph_json["meta"]["node_count"], 3)

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_regenerate_draft_from_edited_elements(self, _client):
        owner = User.objects.create_user(username="edit-owner", password="test-pass")
        concept_map = create_map_draft(owner, title="Old", raw_input="cat\ndog", expand=False)
        terms = terms_from_element_payload(
            ["cat", "dog", "hamster"],
            source_types=["user", "user", "user"],
        )

        update_map_draft_from_terms(concept_map, terms=terms, relationship_mode="balanced")

        labels = [record["label"] for record in concept_map.draft_node_records]
        self.assertEqual(labels, ["cat", "dog", "hamster"])
        self.assertEqual(concept_map.draft_title, "Edited Pet Map")
        self.assertEqual(concept_map.draft_model_metadata["relationship_mode"], "balanced")
        self.assertIn("hamster: hamster description", _client.return_value.embeddings.inputs)
        self.assertEqual(concept_map.draft_node_records[2]["description"], "hamster description")
        self.assertNotIn("description", concept_map.draft_graph_json["nodes"][2])

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_remove_draft_element_prunes_existing_graph_without_regeneration(self, _client):
        owner = User.objects.create_user(username="remove-owner", password="test-pass")
        concept_map = create_map_draft(owner, title="Old", raw_input="cat\ndog\nfish", expand=False)

        with patch("maps.services._openai_client", side_effect=AssertionError("OpenAI should not be called")):
            remove_map_draft_element(concept_map, element_index=1)

        concept_map.refresh_from_db()
        labels = [record["label"] for record in concept_map.draft_node_records]
        self.assertEqual(labels, ["cat", "fish"])
        self.assertEqual([node["label"] for node in concept_map.draft_graph_json["nodes"]], ["cat", "fish"])
        self.assertEqual(concept_map.draft_model_metadata["final_count"], 2)
        self.assertEqual(concept_map.draft_graph_json["meta"]["distance_count"], 1)
        self.assertNotIn("description", concept_map.draft_graph_json["nodes"][0])

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_update_draft_title_does_not_regenerate_graph(self, _client):
        owner = User.objects.create_user(username="rename-owner", password="test-pass")
        concept_map = create_map_draft(owner, title="Old", raw_input="cat\ndog", expand=False)
        graph_before = concept_map.draft_graph_json

        with patch("maps.services._openai_client", side_effect=AssertionError("OpenAI should not be called")):
            update_map_draft_title(concept_map, title="Renamed Map")

        concept_map.refresh_from_db()
        self.assertEqual(concept_map.draft_title, "Renamed Map")
        self.assertEqual(concept_map.draft_graph_json, graph_before)

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_expand_with_ai_adds_elements_before_regeneration(self, _client):
        owner = User.objects.create_user(username="expand-owner", password="test-pass")
        concept_map = create_map_draft(owner, title="Old", raw_input="cat\ndog", expand=False)
        terms = [
            ConceptTerm("cat", "cat", "user", "small domesticated feline"),
            ConceptTerm("dog", "dog", "user", "domesticated canine companion"),
        ]

        update_map_draft_from_terms(
            concept_map,
            terms=terms,
            relationship_mode="clustered",
            expand_with_ai=True,
        )

        labels = [record["label"] for record in concept_map.draft_node_records]
        self.assertEqual(labels, ["cat", "dog", "fish"])
        self.assertTrue(concept_map.draft_expand)
        self.assertEqual(concept_map.draft_node_records[2]["source_type"], "ai_expanded")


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
        self.assertEqual(publish_response.json()["graph"]["meta"]["distance_count"], 3)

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

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_api_create_accepts_seed_payload(self, _client):
        self.client.force_login(self.owner)

        response = self.client.post(
            "/api/maps/",
            data={"seed": "cat, dog, fish"},
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["title"], "Pet Companions")
        self.assertEqual(response.json()["meta"]["input_type"], "list")

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_api_updates_draft_items_without_page_refresh_contract(self, _client):
        self.client.force_login(self.owner)
        concept_map = create_map_draft(self.owner, title="Old", raw_input="cat\ndog", expand=False)

        response = self.client.patch(
            f"/api/maps/{concept_map.public_id}/draft/items/",
            data={"items": "cat\ndog\nhamster", "expand": False},
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["title"], "Edited Pet Map")
        self.assertEqual([node["label"] for node in payload["graph"]["nodes"]], ["cat", "dog", "hamster"])
        self.assertEqual(payload["graph"]["nodes"][0]["description"], "cat description")
        self.assertTrue(payload["has_unpublished_changes"])

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_api_deletes_draft_item_without_regeneration(self, _client):
        self.client.force_login(self.owner)
        concept_map = create_map_draft_from_seed(self.owner, seed="cat, dog, fish")

        with patch("maps.services._openai_client", side_effect=AssertionError("OpenAI should not be called")):
            response = self.client.delete(f"/api/maps/{concept_map.public_id}/draft/items/1/")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual([node["label"] for node in payload["graph"]["nodes"]], ["cat", "fish"])
        self.assertEqual(payload["graph"]["nodes"][0]["description"], "small domesticated feline")
        self.assertEqual(payload["graph"]["meta"]["distance_count"], 1)
        self.assertTrue(payload["has_unpublished_changes"])

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_api_updates_draft_title_without_regeneration(self, _client):
        self.client.force_login(self.owner)
        concept_map = create_map_draft_from_seed(self.owner, seed="cat, dog, fish")

        with patch("maps.services._openai_client", side_effect=AssertionError("OpenAI should not be called")):
            response = self.client.patch(
                f"/api/maps/{concept_map.public_id}/draft/title/",
                data={"title": "Renamed Draft"},
                content_type="application/json",
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["title"], "Renamed Draft")
        self.assertEqual([node["label"] for node in payload["graph"]["nodes"]], ["cat", "dog", "fish"])
        self.assertEqual(payload["graph"]["nodes"][0]["description"], "small domesticated feline")
        self.assertTrue(payload["has_unpublished_changes"])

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
        self.assertContains(response, "Start a semantic map")
        self.assertContains(response, 'name="seed"')
        self.assertContains(response, "Log in to edit")
        self.assertNotContains(response, "Fork")
        self.assertContains(response, "pairwise distances")
        self.assertNotContains(response, "data-edge-filter")

        MapOfDaySelection.objects.all().delete()
        response = self.client.get(reverse("maps:index"))
        self.assertContains(response, "Latest")
        self.assertContains(response, "Latest Published Artifact")

    def test_new_map_renders_single_seed_textarea(self):
        self.client.force_login(self.owner)

        response = self.client.get(reverse("maps:new"))

        self.assertContains(response, 'name="seed"')
        self.assertContains(response, "Map seed")
        self.assertNotContains(response, 'name="title"')
        self.assertNotContains(response, 'name="expand"')
        self.assertNotContains(response, 'name="relationship_mode"')

    @patch("maps.services._openai_client", return_value=FakeOpenAI())
    def test_owner_detail_renders_private_draft_state(self, _client):
        self.client.force_login(self.owner)
        concept_map = create_map_draft(self.owner, title="Draft", raw_input="memory\ndream", expand=False)

        response = self.client.get(reverse("maps:detail", args=[concept_map.public_id]))

        self.assertContains(response, "Draft")
        self.assertContains(response, "Publish")
        self.assertContains(response, "Draft Items")
        self.assertContains(response, "Manage items")
        self.assertContains(response, 'name="title"')
        self.assertContains(response, 'data-title-form')
        self.assertContains(response, 'data-title-input')
        self.assertContains(response, 'data-draft-title-url')
        self.assertContains(response, 'name="items_text"')
        self.assertContains(response, 'value="remove_element"')
        self.assertContains(response, 'data-open-items-modal')
        self.assertContains(response, 'data-items-modal')
        self.assertContains(response, 'role="dialog"')
        self.assertContains(response, 'data-close-items-modal')
        self.assertContains(response, 'data-items-form')
        self.assertContains(response, 'data-remove-item-form')
        self.assertContains(response, 'data-draft-items-url')
        self.assertContains(response, 'data-node-popover')
        self.assertContains(response, 'data-graph-legend')
        self.assertContains(response, "Save & regenerate")
        self.assertNotContains(response, "Only you can see this draft")
        self.assertNotContains(response, "You have unpublished draft changes")
        self.assertNotContains(response, "Node Detail")
        self.assertNotContains(response, "Versions")
        self.assertNotContains(response, "<details")
        self.assertNotContains(response, 'name="element_label"')
        self.assertNotContains(response, 'name="element_description"')
        self.assertContains(response, "Expand with AI")
        self.assertNotContains(response, "User provided")
        self.assertNotContains(response, "AI expanded")
        self.assertNotContains(response, "Regenerate Draft")
        self.assertNotContains(response, 'name="relationship_mode"')
        self.assertNotContains(response, "data-edge-filter")

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_owner_detail_includes_descriptions_for_node_popovers(self, _client):
        self.client.force_login(self.owner)
        concept_map = create_map_draft_from_seed(self.owner, seed="cat, dog, fish")

        response = self.client.get(reverse("maps:detail", args=[concept_map.public_id]))

        self.assertContains(response, 'data-node-popover')
        self.assertContains(response, "small domesticated feline")

    @patch("maps.services._openai_client", return_value=FakeOpenAI())
    def test_published_version_renders_read_only_edit_action(self, _client):
        concept_map = create_map_draft(self.owner, title="Public", raw_input="memory\ndream", expand=False)
        version = publish_map(concept_map)

        response = self.client.get(reverse("maps:version", args=[concept_map.public_id, version.version_number]))

        self.assertContains(response, "Read-only")
        self.assertContains(response, "Log in to edit")
        self.assertNotContains(response, "Editing changes only your draft")
        self.assertNotContains(response, "Fork")
        self.assertContains(response, "pairwise distances")
        self.assertContains(response, 'data-node-popover')
        self.assertNotContains(response, "data-edge-filter")

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_published_version_includes_descriptions_for_node_popovers(self, _client):
        concept_map = create_map_draft_from_seed(self.owner, seed="cat, dog, fish")
        version = publish_map(concept_map)

        response = self.client.get(reverse("maps:version", args=[concept_map.public_id, version.version_number]))

        self.assertContains(response, 'data-node-popover')
        self.assertContains(response, "small domesticated feline")

    @patch("maps.services._openai_client", return_value=FakeOpenAI())
    def test_forked_private_draft_explains_private_editing(self, _client):
        editor = User.objects.create_user(username="editor", password="test-pass")
        concept_map = create_map_draft(self.owner, title="Source", raw_input="memory\ndream", expand=False)
        version = publish_map(concept_map)
        editable_copy = fork_version(version, editor)

        self.client.force_login(editor)
        response = self.client.get(reverse("maps:detail", args=[editable_copy.public_id]))

        self.assertContains(response, "Forked draft")
        self.assertNotContains(response, "This private draft is based on another map.")
        self.assertNotContains(response, "Editing changes only your draft, not the original map.")
        self.assertNotContains(response, "This is read-only.")
        self.assertNotContains(response, "Fork & Edit")
