import json
import math
import re
import time
from copy import deepcopy
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
from django.contrib.auth.models import User
from django.test import Client, TestCase, TransactionTestCase, override_settings
from django.urls import reverse

from .jobs import run_map_generation_job
from .models import ConceptMap, ConceptMapVersion, MapGenerationJob
from .services import (
    ClusterNamingError,
    ConceptTerm,
    CLUSTER_LABEL_VERSION,
    DraftConflictError,
    EXPANSION_MODE_CONTEXTUAL_HYBRID,
    GraphInputError,
    MANUAL_CLUSTER_LABEL_VERSION,
    SEMANTIC_MDS_LAYOUT,
    build_edge_records,
    build_node_records,
    cosine_similarity,
    create_map_draft,
    create_map_draft_from_sets,
    describe_terms_context,
    create_map_draft_from_seed,
    fork_version,
    generate_graph_payload,
    generate_graph_payload_from_terms,
    interpret_seed,
    interpret_semantic_clusters,
    embed_terms,
    parse_concepts,
    publish_map,
    recluster_map_draft,
    remove_map_draft_element,
    resolve_embedding_config,
    semantic_geometry_for_embeddings,
    strict_graph_json_payload,
    terms_from_element_payload,
    update_map_draft,
    update_map_draft_clusters,
    update_map_draft_title,
    update_map_draft_from_terms,
)


def fake_semantic_cluster_labels(kwargs):
    payload = json.loads(kwargs.get("input") or "{}")
    clusters = []
    for cluster in payload.get("clusters", []):
        cluster_id = int(cluster["cluster_id"])
        labels = {str(member.get("label") or "").casefold() for member in cluster.get("members", [])}
        if labels & {"liberty", "authority", "law", "revolution"}:
            base_label = "Freedom and institutional power"
        elif labels & {"cat", "dog", "fish", "hamster"}:
            base_label = "Companion animal roles"
        elif labels & {"memory", "dream", "shadow", "myth"}:
            base_label = "Memory and symbolic imagination"
        else:
            base_label = "Shared semantic context"
        clusters.append(
            {
                "cluster_id": cluster_id,
                "label": f"{base_label} {cluster_id + 1}",
                "rationale": "These members share a distinct modeled semantic context within this map.",
            }
        )
    return SimpleNamespace(output_text=json.dumps({"clusters": clusters}))


class FakeOpenAI:
    class Responses:
        def create(self, **kwargs):
            schema_name = kwargs.get("text", {}).get("format", {}).get("name")
            if schema_name == "semantic_cluster_labels":
                return fake_semantic_cluster_labels(kwargs)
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
            "cat": [1.0, 0.0, 0.0],
            "dog": [0.92, 0.08, 0.0],
            "fish": [0.75, 0.2, 0.05],
            "hamster": [0.88, 0.12, 0.0],
            "freedom": [1.0, 0.0, 0.0],
            "authority": [0.0, 1.0, 0.0],
            "liberty": [0.98, 0.02, 0.0],
            "revolution": [0.74, 0.24, 0.02],
            "law": [0.25, 0.75, 0.0],
        }

        def __init__(self):
            self.inputs = []
            self.requests = []

        def create(self, *, model, input, dimensions=None):
            self.inputs = input
            self.requests.append(
                {
                    "model": model,
                    "input": input,
                    "dimensions": dimensions,
                }
            )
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
                if seed == "freedom":
                    return SimpleNamespace(
                        output_text=json.dumps(
                            {
                                "input_mode": "single_concept",
                                "title": "Freedom Field",
                                "relationship_mode": "clustered",
                                "elements": [
                                    {
                                        "label": "liberty",
                                        "description": "political and personal freedom from domination",
                                        "relation_type": "semantic_neighbor",
                                    },
                                    {
                                        "label": "revolution",
                                        "description": "collective uprising against constraint",
                                        "relation_type": "cultural_historical",
                                    },
                                    {
                                        "label": "law",
                                        "description": "formal order that both protects and limits freedom",
                                        "relation_type": "contrast",
                                    },
                                ],
                            }
                        )
                    )
                if seed == "pet animals":
                    return SimpleNamespace(
                        output_text=json.dumps(
                            {
                                "input_mode": "single_concept",
                                "title": "Pet Animal Field",
                                "relationship_mode": "clustered",
                                "elements": [
                                    {"label": "cat", "description": "small domesticated feline", "relation_type": "semantic_neighbor"},
                                    {"label": "dog", "description": "domesticated canine companion", "relation_type": "semantic_neighbor"},
                                    {"label": "fish", "description": "aquatic companion animal", "relation_type": "semantic_neighbor"},
                                ],
                            }
                        )
                    )
                return SimpleNamespace(
                    output_text=json.dumps(
                        {
                            "input_mode": "concept_list",
                            "title": "Pet Companions",
                            "relationship_mode": "broad",
                            "elements": [
                                {"label": "cat", "description": "small domesticated feline", "relation_type": "semantic_neighbor"},
                                {"label": "dog", "description": "domesticated canine companion", "relation_type": "semantic_neighbor"},
                                {"label": "fish", "description": "aquatic companion animal", "relation_type": "semantic_neighbor"},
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
                                {"label": "fish", "description": "aquatic companion animal", "relation_type": "semantic_neighbor"},
                            ],
                        }
                    )
                )

            if schema_name == "anchor_suggestions":
                labels = [item["label"] for item in payload.get("elements", [])]
                if "liberty" in labels:
                    suggestions = [
                        {"label": "authority", "description": "reveals the tension between freedom and constraint"},
                        {"label": "security", "description": "shows freedom against the desire for safety"},
                    ]
                else:
                    suggestions = [
                        {"label": "domestication", "description": "compares animals through closeness to human care"},
                        {"label": "freedom", "description": "compares animals through autonomy and wildness"},
                    ]
                return SimpleNamespace(output_text=json.dumps({"suggestions": suggestions}))

            if schema_name == "anchor_context":
                return SimpleNamespace(
                    output_text=json.dumps(
                        {
                            "label": f"{payload.get('anchor', 'freedom')} (contextualized)",
                            "description": f"{payload.get('anchor', 'freedom')} as a contextual reference concept",
                        }
                    )
                )

            if schema_name == "semantic_cluster_labels":
                return fake_semantic_cluster_labels(kwargs)

            return SimpleNamespace(output_text="{}")

    def __init__(self):
        self.responses = self.Responses()
        self.embeddings = self.Embeddings()


class FakeCohere:
    def __init__(self):
        self.requests = []

    def embed(self, **kwargs):
        self.requests.append(kwargs)
        vectors = []
        for index, _ in enumerate(kwargs["texts"]):
            vector = [0.0, 0.0, 0.0]
            vector[index % 3] = 1.0
            vector[(index + 1) % 3] = 0.2
            vectors.append(vector)
        return SimpleNamespace(embeddings=SimpleNamespace(float=vectors))


@override_settings(EMBEDDING_PROVIDER="openai")
class GraphServiceTests(TestCase):
    def test_parse_concepts_normalizes_and_dedupes(self):
        concepts = parse_concepts(" Memory \nDream, memory\ncity ")

        self.assertEqual([item.label for item in concepts], ["Memory", "Dream", "city"])
        self.assertEqual([item.normalized_label for item in concepts], ["memory", "dream", "city"])

    def test_parse_concepts_rejects_empty_input(self):
        with self.assertRaises(GraphInputError):
            parse_concepts("memory, memory")

    @override_settings(
        EMBEDDING_PROVIDER="cohere",
        COHERE_API_KEY="test-cohere-key",
        COHERE_EMBEDDING_MODEL="embed-multilingual-v3.0",
        COHERE_EMBEDDING_INPUT_TYPE="clustering",
        COHERE_EMBEDDING_DIMENSIONS=None,
    )
    def test_cohere_embedding_provider_uses_clustering_contract_and_metadata(self):
        cohere_client = FakeCohere()
        terms = parse_concepts("cat, dog, fish")

        payload = generate_graph_payload_from_terms(
            terms,
            title="Animals",
            raw_input="cat, dog, fish",
            client=FakeOpenAI(),
            embedding_client=cohere_client,
        )

        self.assertEqual(cohere_client.requests[0]["model"], "embed-multilingual-v3.0")
        self.assertEqual(cohere_client.requests[0]["input_type"], "clustering")
        self.assertEqual(cohere_client.requests[0]["embedding_types"], ["float"])
        self.assertNotIn("output_dimension", cohere_client.requests[0])
        self.assertEqual(payload["model_metadata"]["embedding_provider_requested"], "cohere")
        self.assertEqual(payload["model_metadata"]["embedding_provider"], "cohere")
        self.assertEqual(payload["model_metadata"]["embedding_model"], "embed-multilingual-v3.0")
        self.assertEqual(payload["model_metadata"]["embedding_input_type"], "clustering")
        self.assertEqual(payload["model_metadata"]["embedding_dimensions"], 3)
        self.assertNotIn("embedding_fallback_reason", payload["model_metadata"])

    @override_settings(
        EMBEDDING_PROVIDER="cohere",
        COHERE_API_KEY="test-cohere-key",
        COHERE_EMBEDDING_MODEL="embed-multilingual-v3.0",
        COHERE_EMBEDDING_INPUT_TYPE="clustering",
        COHERE_EMBEDDING_DIMENSIONS=None,
    )
    @patch("maps.services._cohere_client")
    def test_cohere_anchor_overlay_uses_embedding_client_and_model(self, cohere_client_factory):
        cohere_client = FakeCohere()
        cohere_client_factory.return_value = cohere_client
        terms = [
            ConceptTerm("liberty", "liberty", "user", "freedom from domination"),
            ConceptTerm("authority", "authority", "user", "legitimate power over others"),
            ConceptTerm("law", "law", "user", "formal order"),
        ]

        payload = generate_graph_payload_from_terms(
            terms,
            title="Anchor Test",
            raw_input="liberty\nauthority\nlaw",
            anchor="freedom",
            client=SeedOpenAI(),
        )

        cohere_client_factory.assert_called_once_with()
        self.assertEqual(len(cohere_client.requests), 2)
        self.assertEqual(
            cohere_client.requests[1]["texts"],
            ["freedom: freedom as a contextual reference concept"],
        )
        self.assertEqual(
            payload["graph_json"]["meta"]["anchor"]["model"],
            "embed-multilingual-v3.0",
        )
        self.assertEqual(payload["graph_json"]["meta"]["anchor"]["provider"], "cohere")

    @override_settings(
        EMBEDDING_PROVIDER="cohere",
        COHERE_API_KEY="",
        OPENAI_EMBEDDING_MODEL="text-embedding-3-large",
        OPENAI_EMBEDDING_DIMENSIONS=1024,
    )
    @patch("maps.services._cohere_client")
    def test_missing_cohere_key_falls_back_to_openai_with_explicit_metadata(
        self,
        cohere_client_factory,
    ):
        openai_client = SeedOpenAI()
        config = resolve_embedding_config()

        payload = generate_graph_payload_from_terms(
            parse_concepts("cat, dog, fish"),
            title="Animals",
            raw_input="cat, dog, fish",
            client=openai_client,
        )

        cohere_client_factory.assert_not_called()
        self.assertEqual(config.requested_provider, "cohere")
        self.assertEqual(config.provider, "openai")
        self.assertEqual(config.model, "text-embedding-3-large")
        self.assertEqual(config.dimensions, 1024)
        self.assertEqual(openai_client.embeddings.requests[0]["model"], "text-embedding-3-large")
        self.assertEqual(openai_client.embeddings.requests[0]["dimensions"], 1024)
        self.assertEqual(payload["model_metadata"]["embedding_provider_requested"], "cohere")
        self.assertEqual(payload["model_metadata"]["embedding_provider"], "openai")
        self.assertEqual(
            payload["model_metadata"]["embedding_fallback_reason"],
            "missing_cohere_api_key",
        )

    @override_settings(
        EMBEDDING_PROVIDER="openai",
        COHERE_API_KEY="test-cohere-key",
        OPENAI_EMBEDDING_MODEL="text-embedding-3-large",
        OPENAI_EMBEDDING_DIMENSIONS=1024,
    )
    @patch("maps.services._cohere_client")
    def test_openai_selection_ignores_available_cohere_key(self, cohere_client_factory):
        openai_client = SeedOpenAI()

        payload = generate_graph_payload_from_terms(
            parse_concepts("cat, dog, fish"),
            title="Animals",
            raw_input="cat, dog, fish",
            client=openai_client,
        )

        cohere_client_factory.assert_not_called()
        self.assertEqual(payload["model_metadata"]["embedding_provider_requested"], "openai")
        self.assertEqual(payload["model_metadata"]["embedding_provider"], "openai")
        self.assertNotIn("embedding_fallback_reason", payload["model_metadata"])

    @override_settings(
        EMBEDDING_PROVIDER="cohere",
        COHERE_API_KEY="invalid-but-present-key",
    )
    def test_cohere_runtime_errors_do_not_silently_fall_back(self):
        class FailingCohere:
            def embed(self, **kwargs):
                raise RuntimeError("Cohere authentication failed")

        with self.assertRaisesRegex(RuntimeError, "Cohere authentication failed"):
            generate_graph_payload_from_terms(
                parse_concepts("cat, dog, fish"),
                title="Animals",
                raw_input="cat, dog, fish",
                client=SeedOpenAI(),
                embedding_client=FailingCohere(),
            )

    def test_persisted_cohere_snapshot_stays_readable_and_regeneration_uses_openai(self):
        terms = parse_concepts("cat, dog, fish")
        with override_settings(
            EMBEDDING_PROVIDER="cohere",
            COHERE_API_KEY="test-cohere-key",
            COHERE_EMBEDDING_MODEL="embed-multilingual-v3.0",
            COHERE_EMBEDDING_DIMENSIONS=None,
        ):
            cohere_payload = generate_graph_payload_from_terms(
                terms,
                title="Animals",
                raw_input="cat, dog, fish",
                client=SeedOpenAI(),
                embedding_client=FakeCohere(),
            )

        persisted = strict_graph_json_payload(
            cohere_payload["graph_json"],
            cohere_payload["node_records"],
        )
        self.assertEqual(persisted["meta"]["embedding_provider"], "cohere")

        regenerated = generate_graph_payload_from_terms(
            terms,
            title="Animals",
            raw_input="cat, dog, fish",
            client=SeedOpenAI(),
        )
        self.assertEqual(regenerated["model_metadata"]["embedding_provider"], "openai")
        self.assertTrue(
            all(record["embedding_vector"] for record in regenerated["node_records"])
        )

    def test_cluster_label_request_includes_every_member_label_and_description(self):
        terms = [
            ConceptTerm("liberty", "liberty", "user", "freedom from domination"),
            ConceptTerm("authority", "authority", "user", "legitimate power over others"),
            ConceptTerm("law", "law", "user", "formal institutional order"),
        ]
        geometry = semantic_geometry_for_embeddings(
            [[1.0, 0.0, 0.0], [0.1, 0.95, 0.0], [0.7, 0.3, 0.1]],
            [term.label for term in terms],
        )

        class RecordingResponses:
            def __init__(self):
                self.calls = []

            def create(self, **kwargs):
                self.calls.append(kwargs)
                return fake_semantic_cluster_labels(kwargs)

        responses = RecordingResponses()
        interpretations = interpret_semantic_clusters(
            geometry,
            terms,
            title="Freedom and authority",
            raw_input="liberty, authority, law",
            client=SimpleNamespace(responses=responses),
        )

        request = json.loads(responses.calls[0]["input"])
        requested_members = {
            member["label"]: member["description"]
            for cluster in request["clusters"]
            for member in cluster["members"]
        }
        self.assertEqual(
            requested_members,
            {term.label: term.description for term in terms},
        )
        self.assertEqual(set(interpretations), {cluster.id for cluster in geometry.clusters})
        schema = responses.calls[0]["text"]["format"]["schema"]["properties"]["clusters"]
        self.assertEqual(schema["minItems"], len(geometry.clusters))
        self.assertEqual(schema["maxItems"], len(geometry.clusters))

    def test_cluster_label_generation_retries_then_rejects_member_enumerations(self):
        terms = [
            ConceptTerm("liberty", "liberty", "user", "freedom from domination"),
            ConceptTerm("authority", "authority", "user", "legitimate power over others"),
            ConceptTerm("law", "law", "user", "formal institutional order"),
        ]
        geometry = semantic_geometry_for_embeddings(
            [[1.0, 0.0, 0.0], [0.1, 0.95, 0.0], [0.7, 0.3, 0.1]],
            [term.label for term in terms],
        )

        class InvalidResponses:
            def __init__(self):
                self.call_count = 0

            def create(self, **kwargs):
                self.call_count += 1
                request = json.loads(kwargs["input"])
                return SimpleNamespace(
                    output_text=json.dumps(
                        {
                            "clusters": [
                                {
                                    "cluster_id": cluster["cluster_id"],
                                    "label": " · ".join(
                                        member["label"] for member in cluster["members"][:2]
                                    ) + f" +{max(0, len(cluster['members']) - 2)}",
                                    "rationale": "This output merely repeats member names.",
                                }
                                for cluster in request["clusters"]
                            ]
                        }
                    )
                )

        responses = InvalidResponses()
        with self.assertRaisesRegex(GraphInputError, "explanatory labels"):
            interpret_semantic_clusters(
                geometry,
                terms,
                client=SimpleNamespace(responses=responses),
            )
        self.assertEqual(responses.call_count, 2)

    def test_cluster_label_generation_retries_labels_that_only_describe_contrast(self):
        terms = [
            ConceptTerm("liberty", "liberty", "user", "freedom from domination"),
            ConceptTerm("authority", "authority", "user", "legitimate power over others"),
            ConceptTerm("law", "law", "user", "formal institutional order"),
        ]
        geometry = semantic_geometry_for_embeddings(
            [[1.0, 0.0, 0.0], [0.1, 0.95, 0.0], [0.7, 0.3, 0.1]],
            [term.label for term in terms],
        )

        class RetryResponses:
            def __init__(self):
                self.calls = []

            def create(self, **kwargs):
                self.calls.append(kwargs)
                if len(self.calls) == 2:
                    return fake_semantic_cluster_labels(kwargs)
                request = json.loads(kwargs["input"])
                return SimpleNamespace(
                    output_text=json.dumps(
                        {
                            "clusters": [
                                {
                                    "cluster_id": cluster["cluster_id"],
                                    "label": f"Contrasting orientations {cluster['cluster_id'] + 1}",
                                    "rationale": "These members are divergent and included for comparison.",
                                }
                                for cluster in request["clusters"]
                            ]
                        }
                    )
                )

        responses = RetryResponses()
        interpretations = interpret_semantic_clusters(
            geometry,
            terms,
            client=SimpleNamespace(responses=responses),
        )

        self.assertEqual(len(responses.calls), 2)
        retry_request = json.loads(responses.calls[1]["input"])
        self.assertTrue(any("shared by every member" in item for item in retry_request["retry_feedback"]))
        self.assertEqual(set(interpretations), {cluster.id for cluster in geometry.clusters})

    def test_cluster_label_generation_accepts_shared_properties_outside_a_reference_category(self):
        terms = [
            ConceptTerm("non-binary", "non-binary", "user", "gender identity outside the binary"),
            ConceptTerm(
                "gender nonconforming",
                "gender nonconforming",
                "user",
                "presentation differing from societal gender expectations",
            ),
            ConceptTerm("agender", "agender", "user", "identity with little or no gender"),
        ]
        geometry = semantic_geometry_for_embeddings(
            [[1.0, 0.0, 0.0], [0.1, 0.95, 0.0], [0.7, 0.3, 0.1]],
            [term.label for term in terms],
        )

        class GenderIdentityResponses:
            def __init__(self):
                self.call_count = 0

            def create(self, **kwargs):
                self.call_count += 1
                request = json.loads(kwargs["input"])
                return SimpleNamespace(
                    output_text=json.dumps(
                        {
                            "clusters": [
                                {
                                    "cluster_id": cluster["cluster_id"],
                                    "label": f"Gender spectrum position {cluster['cluster_id'] + 1}",
                                    "rationale": (
                                        "These members describe identities outside the male/female binary "
                                        "or presentations differing from societal expectations."
                                    ),
                                }
                                for cluster in request["clusters"]
                            ]
                        }
                    )
                )

        responses = GenderIdentityResponses()
        interpretations = interpret_semantic_clusters(
            geometry,
            terms,
            client=SimpleNamespace(responses=responses),
        )

        self.assertEqual(responses.call_count, 1)
        self.assertEqual(set(interpretations), {cluster.id for cluster in geometry.clusters})

    def test_generated_cluster_metadata_uses_explanatory_labels_and_rationales(self):
        terms = [
            ConceptTerm("liberty", "liberty", "user", "freedom from domination"),
            ConceptTerm("authority", "authority", "user", "legitimate power over others"),
            ConceptTerm("law", "law", "user", "formal institutional order"),
        ]

        payload = generate_graph_payload_from_terms(
            terms,
            title="Freedom and authority",
            raw_input="liberty, authority, law",
            client=SeedOpenAI(),
        )

        clusters = payload["graph_json"]["meta"]["clusters"]
        self.assertTrue(clusters)
        self.assertTrue(all(cluster["label_source"] == CLUSTER_LABEL_VERSION for cluster in clusters))
        self.assertTrue(all(cluster["rationale"] for cluster in clusters))
        self.assertTrue(all("·" not in cluster["label"] for cluster in clusters))
        self.assertTrue(all(not re.search(r"\+\d+", cluster["label"]) for cluster in clusters))
        self.assertEqual(payload["model_metadata"]["cluster_label_version"], CLUSTER_LABEL_VERSION)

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

    def test_strict_graph_payload_rejects_legacy_layouts(self):
        for layout_model in (
            "all_pair_cosine_distance",
            "sparse_edge_fallback",
            "anchor_relative_similarity",
        ):
            with self.subTest(layout_model=layout_model):
                with self.assertRaisesRegex(GraphInputError, "Only set_centered_angular_mds_v1"):
                    strict_graph_json_payload(
                        {
                            "nodes": [{"id": "0"}, {"id": "1"}],
                            "meta": {"layout_model": layout_model},
                        },
                        [],
                    )

    def test_strict_graph_payload_rejects_malformed_semantic_values(self):
        generated = generate_graph_payload(
            "memory\ndream\ncity",
            client=FakeOpenAI(),
        )

        null_distance_graph = deepcopy(generated["graph_json"])
        null_distance_graph["distances"][0]["layout_distance"] = None
        with self.assertRaisesRegex(GraphInputError, "distance records are incomplete"):
            strict_graph_json_payload(null_distance_graph, generated["node_records"])

        duplicate_pair_graph = deepcopy(generated["graph_json"])
        duplicate_pair_graph["distances"][1]["source"] = duplicate_pair_graph["distances"][0]["source"]
        duplicate_pair_graph["distances"][1]["target"] = duplicate_pair_graph["distances"][0]["target"]
        with self.assertRaisesRegex(GraphInputError, "distance pairs must be unique"):
            strict_graph_json_payload(duplicate_pair_graph, generated["node_records"])

        invalid_projection_records = deepcopy(generated["node_records"])
        invalid_projection_records[0]["projection_metadata"]["x"] = ""
        with self.assertRaisesRegex(GraphInputError, "coordinates must be finite numbers"):
            strict_graph_json_payload(generated["graph_json"], invalid_projection_records)

        duplicate_node_graph = deepcopy(generated["graph_json"])
        duplicate_node_graph["nodes"][1]["id"] = duplicate_node_graph["nodes"][0]["id"]
        with self.assertRaisesRegex(GraphInputError, "node ids must be unique strings"):
            strict_graph_json_payload(duplicate_node_graph, generated["node_records"])

    def test_strict_graph_payload_rejects_invalid_anchor_scores_and_ranks(self):
        generated = generate_graph_payload(
            "liberty\nauthority\nlaw",
            anchor="freedom",
            client=SeedOpenAI(),
        )

        invalid_score_records = deepcopy(generated["node_records"])
        invalid_score_records[0]["projection_metadata"]["anchor_score"] = 1.5
        with self.assertRaisesRegex(GraphInputError, "bounded score"):
            strict_graph_json_payload(generated["graph_json"], invalid_score_records)

        invalid_rank_records = deepcopy(generated["node_records"])
        invalid_rank_records[0]["projection_metadata"]["anchor_rank"] = 3
        with self.assertRaisesRegex(GraphInputError, "ranks do not match"):
            strict_graph_json_payload(generated["graph_json"], invalid_rank_records)

    @override_settings(OPENAI_EMBEDDING_MODEL="text-embedding-3-large", OPENAI_EMBEDDING_DIMENSIONS=1024)
    def test_embed_terms_forwards_supported_dimension_setting(self):
        calls = []

        class RecordingEmbeddings:
            def create(self, **kwargs):
                calls.append(kwargs)
                return SimpleNamespace(
                    data=[SimpleNamespace(index=0, embedding=[1.0, 0.0])]
                )

        vectors = embed_terms(
            [ConceptTerm("cat", "cat", "user")],
            client=SimpleNamespace(embeddings=RecordingEmbeddings()),
        )

        self.assertEqual(vectors, [[1.0, 0.0]])
        self.assertEqual(calls[0]["model"], "text-embedding-3-large")
        self.assertEqual(calls[0]["dimensions"], 1024)

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_single_concept_seed_uses_contextual_hybrid_expansion(self, _client):
        owner = User.objects.create_user(username="freedom-owner", password="test-pass")

        concept_map = create_map_draft_from_seed(owner, seed="freedom")

        labels = [record["label"] for record in concept_map.draft_node_records]
        self.assertEqual(labels, ["liberty", "revolution", "law"])
        self.assertEqual(concept_map.draft_model_metadata["input_mode"], "single_concept")
        self.assertEqual(concept_map.draft_model_metadata["expansion_mode"], EXPANSION_MODE_CONTEXTUAL_HYBRID)
        self.assertEqual(concept_map.draft_model_metadata["input_count"], 1)
        self.assertEqual(concept_map.draft_node_records[0]["relation_type"], "semantic_neighbor")
        self.assertEqual(concept_map.draft_node_records[1]["relation_type"], "cultural_historical")
        self.assertEqual(
            [suggestion["label"] for suggestion in concept_map.draft_model_metadata["anchor_suggestions"]],
            ["authority", "security"],
        )
        self.assertNotIn("anchor_layout", concept_map.draft_graph_json["meta"])

    def test_anchor_overlay_scores_nodes_without_changing_layout_model(self):
        terms = [
            ConceptTerm("liberty", "liberty", "user", "freedom from domination"),
            ConceptTerm("authority", "authority", "user", "legitimate power over others"),
            ConceptTerm("law", "law", "user", "formal order"),
        ]

        payload = generate_graph_payload_from_terms(
            terms,
            title="Anchor Test",
            raw_input="liberty\nauthority\nlaw",
            anchor="freedom",
            client=SeedOpenAI(),
        )

        nodes = payload["graph_json"]["nodes"]
        self.assertEqual(payload["graph_json"]["meta"]["layout_model"], SEMANTIC_MDS_LAYOUT)
        self.assertNotIn("anchor_layout", payload["graph_json"]["meta"])
        self.assertEqual(payload["graph_json"]["meta"]["anchor"]["label"], "freedom")
        self.assertTrue(payload["graph_json"]["meta"]["anchor"]["embedding_text"].startswith("freedom:"))
        self.assertNotIn("contextualized", payload["graph_json"]["meta"]["anchor"]["embedding_text"])
        self.assertEqual(payload["graph_json"]["meta"]["anchor"]["score_method"], "within_map_min_max")
        self.assertEqual(
            [suggestion["label"] for suggestion in payload["graph_json"]["meta"]["anchor_suggestions"]],
            ["security"],
        )
        self.assertEqual(nodes[0]["anchor_rank"], 1)
        self.assertLess(nodes[1]["anchor_score"], nodes[0]["anchor_score"])
        self.assertNotIn("layout_role", nodes[0])

    def test_anchor_overlay_preserves_base_geometry_and_cluster_labels(self):
        terms = [
            ConceptTerm("liberty", "liberty", "user", "freedom from domination"),
            ConceptTerm("authority", "authority", "user", "legitimate power over others"),
            ConceptTerm("law", "law", "user", "formal institutional order"),
        ]
        common = {
            "title": "Freedom and authority",
            "raw_input": "liberty, authority, law",
        }

        base = generate_graph_payload_from_terms(terms, client=SeedOpenAI(), **common)
        anchored = generate_graph_payload_from_terms(
            terms,
            anchor="freedom",
            client=SeedOpenAI(),
            **common,
        )

        geometry_fields = ("id", "x", "y", "cluster")
        self.assertEqual(
            [[node[field] for field in geometry_fields] for node in base["graph_json"]["nodes"]],
            [[node[field] for field in geometry_fields] for node in anchored["graph_json"]["nodes"]],
        )
        self.assertEqual(base["graph_json"]["distances"], anchored["graph_json"]["distances"])
        self.assertEqual(
            base["graph_json"]["meta"]["clusters"],
            anchored["graph_json"]["meta"]["clusters"],
        )
        anchored_nodes = anchored["graph_json"]["nodes"]
        self.assertEqual(
            sorted(node["anchor_rank"] for node in anchored_nodes),
            list(range(1, len(anchored_nodes) + 1)),
        )
        self.assertTrue(all(0.0 <= node["anchor_score"] <= 1.0 for node in anchored_nodes))
        by_rank = sorted(anchored_nodes, key=lambda node: node["anchor_rank"])
        self.assertEqual(
            [node["anchor_similarity"] for node in by_rank],
            sorted((node["anchor_similarity"] for node in anchored_nodes), reverse=True),
        )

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
        self.assertEqual(payload["graph_json"]["meta"]["layout_model"], SEMANTIC_MDS_LAYOUT)
        self.assertEqual(payload["graph_json"]["meta"]["distance_metric"], "cosine")
        self.assertIn("projection_stress", payload["graph_json"]["meta"])
        self.assertIn("layout_distance", payload["graph_json"]["distances"][0])
        self.assertIn("relative_similarity", payload["graph_json"]["distances"][0])
        self.assertEqual(len(payload["graph_json"]["distances"]), 6)
        cluster_ids = {cluster["id"] for cluster in payload["graph_json"]["meta"]["clusters"]}
        self.assertEqual(cluster_ids, {node["cluster"] for node in payload["graph_json"]["nodes"]})
        self.assertTrue(all(cluster["label"] for cluster in payload["graph_json"]["meta"]["clusters"]))
        self.assertTrue(
            all(
                math.isfinite(float(node[coordinate]))
                for node in payload["graph_json"]["nodes"]
                for coordinate in ("x", "y")
            )
        )
        self.assertEqual(payload["model_metadata"]["relationship_mode"], "clustered")

    def test_generate_graph_uses_expansion_descriptions_for_embedding_context(self):
        class DescribingOpenAI(FakeOpenAI):
            class Responses:
                def create(self, **kwargs):
                    schema_name = kwargs.get("text", {}).get("format", {}).get("name")
                    if schema_name == "semantic_cluster_labels":
                        return fake_semantic_cluster_labels(kwargs)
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
                    super().__init__()

                def create(self, *, model, input, dimensions=None):
                    self.inputs = input
                    return super().create(model=model, input=input, dimensions=dimensions)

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

    @patch("maps.services._openai_client", return_value=FakeOpenAI())
    def test_legacy_multi_set_draft_stores_set_metadata_without_anchor_layout(self, _client):
        owner = User.objects.create_user(username="multi-owner", password="test-pass")

        concept_map = create_map_draft_from_sets(
            owner,
            sets=[
                {"label": "Figures", "items": "memory\ndream"},
                {"label": "Anchors", "items": "city\nritual"},
            ],
        )

        self.assertEqual(concept_map.draft_model_metadata["map_mode"], "multi_set")
        self.assertEqual(concept_map.draft_model_metadata["layout_model"], SEMANTIC_MDS_LAYOUT)
        self.assertNotIn("anchor_layout", concept_map.draft_model_metadata)
        self.assertEqual([item["label"] for item in concept_map.draft_model_metadata["sets"]], ["Figures", "Anchors"])
        self.assertEqual(concept_map.draft_graph_json["meta"]["distance_count"], 6)
        self.assertEqual(concept_map.draft_graph_json["meta"]["layout_model"], SEMANTIC_MDS_LAYOUT)
        self.assertNotIn("layout_role", concept_map.draft_graph_json["nodes"][0])
        self.assertEqual(concept_map.draft_graph_json["nodes"][0]["set_label"], "Figures")
        self.assertEqual(concept_map.draft_node_records[2]["projection_metadata"]["set_label"], "Anchors")

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_seed_list_interpretation_preserves_labels_and_ai_metadata(self, _client):
        owner = User.objects.create_user(username="seed-owner", password="test-pass")

        concept_map = create_map_draft_from_seed(owner, seed="cat, dog, fish")

        labels = [record["label"] for record in concept_map.draft_node_records]
        self.assertEqual(labels, ["cat", "dog", "fish"])
        self.assertEqual(concept_map.draft_title, "Pet Companions")
        self.assertEqual(concept_map.draft_model_metadata["input_mode"], "concept_list")
        self.assertEqual(concept_map.draft_model_metadata["relationship_mode"], "broad")
        self.assertEqual(
            concept_map.draft_model_metadata["description_context_version"],
            "semantic_neighborhood_single_sense_v2",
        )
        self.assertEqual(concept_map.draft_node_records[1]["description"], "domesticated canine companion")

    def test_seed_list_retries_when_initial_descriptions_are_incomplete(self):
        class Responses:
            def __init__(self):
                self.calls = []

            def create(self, **kwargs):
                self.calls.append(kwargs)
                schema_name = kwargs["text"]["format"]["name"]
                if schema_name == "map_seed_interpretation":
                    return SimpleNamespace(
                        output_text=json.dumps(
                            {
                                "input_mode": "concept_list",
                                "title": "Pet Animals",
                                "relationship_mode": "clustered",
                                "elements": [
                                    {"label": "cat", "description": "pet mammal; feline", "relation_type": "semantic_neighbor"},
                                    {"label": "dog", "description": "", "relation_type": "semantic_neighbor"},
                                    {"label": "fish", "description": "aquatic pet; fish", "relation_type": "semantic_neighbor"},
                                ],
                            }
                        )
                    )
                return SimpleNamespace(
                    output_text=json.dumps(
                        {
                            "title": "Pet Animals",
                            "elements": [
                                {"label": "cat", "description": "pet mammal; feline"},
                                {"label": "dog", "description": "pet mammal; canine"},
                                {"label": "fish", "description": "aquatic pet; fish"},
                            ],
                        }
                    )
                )

        responses = Responses()
        result = interpret_seed("cat, dog, fish", client=SimpleNamespace(responses=responses))

        self.assertEqual(
            [term.description for term in result.terms],
            ["pet mammal; feline", "pet mammal; canine", "aquatic pet; fish"],
        )
        self.assertEqual(
            [call["text"]["format"]["name"] for call in responses.calls],
            ["map_seed_interpretation", "draft_element_descriptions"],
        )
        elements_schema = responses.calls[0]["text"]["format"]["schema"]["properties"]["elements"]
        self.assertEqual(elements_schema["minItems"], 3)
        self.assertEqual(elements_schema["maxItems"], 3)
        self.assertEqual(elements_schema["items"]["properties"]["description"]["minLength"], 1)

    def test_fixed_description_generation_rejects_repeated_incomplete_output(self):
        class Responses:
            def __init__(self):
                self.call_count = 0

            def create(self, **kwargs):
                self.call_count += 1
                return SimpleNamespace(
                    output_text=json.dumps(
                        {
                            "title": "Incomplete",
                            "elements": [
                                {"label": "cat", "description": "pet mammal; feline"},
                                {"label": "dog", "description": ""},
                                {"label": "fish", "description": "aquatic pet; fish"},
                            ],
                        }
                    )
                )

        responses = Responses()
        with self.assertRaisesRegex(GraphInputError, "dog"):
            describe_terms_context(
                parse_concepts("cat, dog, fish"),
                client=SimpleNamespace(responses=responses),
            )
        self.assertEqual(responses.call_count, 2)

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_seed_set_description_generates_ai_elements(self, _client):
        owner = User.objects.create_user(username="set-owner", password="test-pass")

        concept_map = create_map_draft_from_seed(owner, seed="pet animals")

        self.assertEqual(concept_map.draft_title, "Pet Animal Field")
        self.assertEqual(concept_map.draft_model_metadata["input_mode"], "single_concept")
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
    def test_remove_draft_element_recomputes_local_geometry_without_api_call(self, _client):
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
        self.assertEqual(concept_map.draft_graph_json["meta"]["layout_model"], SEMANTIC_MDS_LAYOUT)
        self.assertEqual(concept_map.draft_graph_json["meta"]["cluster_count"], 1)
        cluster_after = concept_map.draft_graph_json["meta"]["clusters"][0]
        self.assertEqual(cluster_after["label_source"], "representative_members_v1")
        self.assertTrue(concept_map.draft_graph_json["meta"]["cluster_labels_stale"])
        self.assertIn("layout_distance", concept_map.draft_graph_json["distances"][0])
        self.assertNotIn("description", concept_map.draft_graph_json["nodes"][0])

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_remove_draft_element_preserves_ai_label_for_cluster_subset(self, _client):
        owner = User.objects.create_user(username="remove-subset-owner", password="test-pass")
        concept_map = create_map_draft(owner, title="Old", raw_input="cat\ndog\nfish", expand=False)
        cluster_before = next(
            cluster
            for cluster in concept_map.draft_model_metadata["clusters"]
            if set(cluster["member_labels"]) == {"cat", "dog"}
        )

        with patch("maps.services._openai_client", side_effect=AssertionError("OpenAI should not be called")):
            remove_map_draft_element(concept_map, element_index=2)

        concept_map.refresh_from_db()
        cluster_after = concept_map.draft_graph_json["meta"]["clusters"][0]
        self.assertEqual(cluster_after["label"], cluster_before["label"])
        self.assertEqual(cluster_after["rationale"], cluster_before["rationale"])
        self.assertEqual(cluster_after["label_source"], CLUSTER_LABEL_VERSION)
        self.assertNotIn("cluster_labels_stale", concept_map.draft_graph_json["meta"])

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_update_draft_clusters_preserves_geometry_without_ai(self, _client):
        owner = User.objects.create_user(username="cluster-editor-owner", password="test-pass")
        concept_map = create_map_draft_from_seed(owner, seed="cat, dog, fish")
        coordinates_before = [
            (node["x"], node["y"])
            for node in concept_map.draft_graph_json["nodes"]
        ]

        with patch("maps.services._openai_client", side_effect=AssertionError("OpenAI should not be called")):
            update_map_draft_clusters(
                concept_map,
                clusters=[
                    {"id": 0, "label": "Companions", "member_ids": ["0", "1"]},
                    {"id": 1, "label": "Aquatic", "member_ids": ["2"]},
                ],
            )

        concept_map.refresh_from_db()
        self.assertEqual([record["cluster"] for record in concept_map.draft_node_records], [0, 0, 1])
        self.assertEqual(
            [(node["x"], node["y"]) for node in concept_map.draft_graph_json["nodes"]],
            coordinates_before,
        )
        self.assertEqual(concept_map.draft_model_metadata["cluster_count"], 2)
        self.assertEqual(
            [cluster["label"] for cluster in concept_map.draft_model_metadata["clusters"]],
            ["Companions", "Aquatic"],
        )
        self.assertEqual(
            concept_map.draft_model_metadata["cluster_label_version"],
            MANUAL_CLUSTER_LABEL_VERSION,
        )
        self.assertNotIn("cluster_silhouette", concept_map.draft_model_metadata)

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_recluster_draft_uses_stored_geometry_and_names_exact_target_count(self, _client):
        owner = User.objects.create_user(username="auto-cluster-owner", password="test-pass")
        concept_map = create_map_draft_from_seed(
            owner,
            seed="cat, dog, fish",
            anchor="freedom",
        )
        update_map_draft_clusters(
            concept_map,
            clusters=[
                {
                    "id": 0,
                    "label": "All concepts",
                    "member_ids": ["0", "1", "2"],
                }
            ],
        )
        concept_map.refresh_from_db()
        graph_before = deepcopy(concept_map.draft_graph_json)
        records_before = deepcopy(concept_map.draft_node_records)
        edges_before = deepcopy(concept_map.draft_edge_records)
        embedding_requests_before = deepcopy(_client.return_value.embeddings.requests)

        recluster_map_draft(concept_map, cluster_count=3)

        concept_map.refresh_from_db()
        graph_after = concept_map.draft_graph_json
        metadata = concept_map.draft_model_metadata
        self.assertEqual(metadata["cluster_count"], 3)
        self.assertEqual(metadata["cluster_method"], "average_linkage_fixed_count_v1")
        self.assertEqual(metadata["cluster_selection_mode"], "fixed_count")
        self.assertEqual(metadata["requested_cluster_count"], 3)
        self.assertIn("cluster_silhouette", metadata)
        self.assertEqual(len(metadata["clusters"]), 3)
        self.assertTrue(
            all(
                cluster["label_source"] == CLUSTER_LABEL_VERSION
                and cluster["label"]
                and cluster["rationale"]
                for cluster in metadata["clusters"]
            )
        )
        self.assertEqual(
            {record["cluster"] for record in concept_map.draft_node_records},
            {0, 1, 2},
        )
        self.assertEqual(
            [node["cluster"] for node in graph_after["nodes"]],
            [record["cluster"] for record in concept_map.draft_node_records],
        )

        def without_cluster_metadata(values):
            return {
                key: value
                for key, value in values.items()
                if key != "clusters"
                and key != "requested_cluster_count"
                and not key.startswith("cluster_")
            }

        self.assertEqual(graph_after["edges"], graph_before["edges"])
        self.assertEqual(graph_after["distances"], graph_before["distances"])
        self.assertEqual(concept_map.draft_edge_records, edges_before)
        self.assertEqual(
            without_cluster_metadata(graph_after["meta"]),
            without_cluster_metadata(graph_before["meta"]),
        )
        for node_before, node_after in zip(graph_before["nodes"], graph_after["nodes"], strict=True):
            self.assertEqual(
                {key: value for key, value in node_after.items() if key != "cluster"},
                {key: value for key, value in node_before.items() if key != "cluster"},
            )
        for record_before, record_after in zip(
            records_before,
            concept_map.draft_node_records,
            strict=True,
        ):
            self.assertEqual(record_after["projection_metadata"], record_before["projection_metadata"])
            self.assertEqual(record_after["embedding_vector"], record_before["embedding_vector"])
        self.assertEqual(_client.return_value.embeddings.requests, embedding_requests_before)
        strict_graph_json_payload(graph_after, concept_map.draft_node_records)

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_recluster_draft_is_atomic_when_automatic_naming_fails(self, _client):
        owner = User.objects.create_user(username="failed-cluster-owner", password="test-pass")
        concept_map = create_map_draft_from_seed(owner, seed="cat, dog, fish")
        update_map_draft_clusters(
            concept_map,
            clusters=[
                {
                    "id": 0,
                    "label": "All concepts",
                    "member_ids": ["0", "1", "2"],
                }
            ],
        )
        concept_map.refresh_from_db()
        snapshot = {
            "graph": deepcopy(concept_map.draft_graph_json),
            "metadata": deepcopy(concept_map.draft_model_metadata),
            "records": deepcopy(concept_map.draft_node_records),
            "updated_at": concept_map.draft_updated_at,
        }

        class FailingResponses:
            def create(self, **_kwargs):
                raise RuntimeError("label service unavailable")

        with self.assertRaisesRegex(ClusterNamingError, "could not be named"):
            recluster_map_draft(
                concept_map,
                cluster_count=3,
                client=SimpleNamespace(responses=FailingResponses()),
            )

        concept_map.refresh_from_db()
        self.assertEqual(concept_map.draft_graph_json, snapshot["graph"])
        self.assertEqual(concept_map.draft_model_metadata, snapshot["metadata"])
        self.assertEqual(concept_map.draft_node_records, snapshot["records"])
        self.assertEqual(concept_map.draft_updated_at, snapshot["updated_at"])

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_recluster_draft_rejects_a_stale_draft_revision(self, _client):
        owner = User.objects.create_user(username="stale-cluster-owner", password="test-pass")
        concept_map = create_map_draft_from_seed(owner, seed="cat, dog, fish")
        stale_map = ConceptMap.objects.get(pk=concept_map.pk)

        current_map = ConceptMap.objects.get(pk=concept_map.pk)
        update_map_draft_title(current_map, title="Newest draft title")
        current_map.refresh_from_db()
        latest_graph = deepcopy(current_map.draft_graph_json)

        with self.assertRaisesRegex(DraftConflictError, "draft changed"):
            recluster_map_draft(
                stale_map,
                cluster_count=3,
                client=SeedOpenAI(),
            )

        current_map.refresh_from_db()
        self.assertEqual(current_map.draft_title, "Newest draft title")
        self.assertEqual(current_map.draft_graph_json, latest_graph)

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


@override_settings(EMBEDDING_PROVIDER="openai")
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
        self.assertTrue(
            all(
                cluster["label_source"] == CLUSTER_LABEL_VERSION and cluster["rationale"]
                for cluster in version_one.graph_json["meta"]["clusters"]
            )
        )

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
        self.assertEqual(
            forked.draft_graph_json["meta"]["clusters"],
            version.graph_json["meta"]["clusters"],
        )

    @patch("maps.services._openai_client", return_value=FakeOpenAI())
    def test_publish_fork_and_remove_preserve_multi_set_metadata(self, _client):
        concept_map = create_map_draft_from_sets(
            self.owner,
            sets=[
                {"label": "Figures", "items": "memory\ndream"},
                {"label": "Anchors", "items": "city\nritual"},
            ],
        )
        version = publish_map(concept_map)

        self.assertEqual(version.graph_json["meta"]["map_mode"], "multi_set")
        self.assertEqual(version.nodes.order_by("id").first().projection_metadata["set_label"], "Figures")

        forked = fork_version(version, self.other)
        self.assertEqual(forked.draft_graph_json["nodes"][0]["set_label"], "Figures")
        self.assertEqual(forked.draft_node_records[2]["set_label"], "Anchors")

        with patch("maps.services._openai_client", side_effect=AssertionError("OpenAI should not be called")):
            remove_map_draft_element(forked, element_index=1)

        forked.refresh_from_db()
        self.assertEqual(forked.draft_graph_json["meta"]["map_mode"], "multi_set")
        self.assertEqual(forked.draft_graph_json["nodes"][0]["set_label"], "Figures")
        self.assertEqual(forked.draft_graph_json["nodes"][1]["set_label"], "Anchors")

@override_settings(EMBEDDING_PROVIDER="openai")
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

    @patch("maps.api.enqueue_map_generation_job")
    def test_generation_job_api_queues_work_and_returns_polling_contract(self, enqueue_job):
        self.client.force_login(self.owner)

        response = self.client.post(
            "/api/map-generation-jobs/",
            data={"seed": "cat, dog, fish", "anchor": "freedom"},
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 202)
        payload = response.json()
        job = MapGenerationJob.objects.get(id=payload["id"])
        self.assertEqual(job.status, MapGenerationJob.STATUS_QUEUED)
        self.assertEqual(job.input_payload["anchor"], "freedom")
        self.assertEqual(payload["progress"], 0)
        self.assertEqual(payload["status_url"], f"/api/map-generation-jobs/{job.id}/")
        self.assertIsNone(payload["result"])
        enqueue_job.assert_called_once_with(job.id)

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_generation_worker_persists_progress_and_generated_draft(self, _client):
        job = MapGenerationJob.objects.create(
            owner=self.owner,
            operation=MapGenerationJob.OPERATION_CREATE,
            input_payload={"seed": "cat, dog, fish", "anchor": "freedom"},
        )

        run_map_generation_job(job.id)

        job.refresh_from_db()
        self.assertEqual(job.status, MapGenerationJob.STATUS_SUCCEEDED)
        self.assertEqual(job.progress, 100)
        self.assertEqual(job.message, "Draft ready.")
        self.assertEqual(job.concept_map.owner, self.owner)
        self.assertEqual(job.concept_map.draft_model_metadata["anchor"]["label"], "freedom")
        self.assertIsNotNone(job.started_at)
        self.assertIsNotNone(job.finished_at)

        self.client.force_login(self.owner)
        response = self.client.get(f"/api/map-generation-jobs/{job.id}/")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "succeeded")
        self.assertEqual(payload["result"]["public_id"], str(job.concept_map.public_id))
        self.assertEqual(payload["redirect_url"], reverse("maps:detail", args=[job.concept_map.public_id]))

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_generation_worker_regenerates_existing_draft(self, _client):
        concept_map = create_map_draft_from_seed(self.owner, seed="cat, dog, fish")
        job = MapGenerationJob.objects.create(
            owner=self.owner,
            concept_map=concept_map,
            operation=MapGenerationJob.OPERATION_UPDATE,
            input_payload={"items": "cat\ndog\nhamster", "anchor": "freedom", "expand": False},
        )

        run_map_generation_job(job.id)

        job.refresh_from_db()
        concept_map.refresh_from_db()
        self.assertEqual(job.status, MapGenerationJob.STATUS_SUCCEEDED)
        self.assertEqual(
            [node["label"] for node in concept_map.draft_graph_json["nodes"]],
            ["cat", "dog", "hamster"],
        )
        self.assertEqual(concept_map.draft_model_metadata["anchor"]["label"], "freedom")

    @patch("maps.api.enqueue_map_generation_job")
    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_draft_generation_job_is_owner_scoped(self, _client, enqueue_job):
        concept_map = create_map_draft_from_seed(self.owner, seed="cat, dog, fish")
        self.client.force_login(self.owner)

        response = self.client.post(
            f"/api/maps/{concept_map.public_id}/draft/generation-jobs/",
            data={"items": "cat\ndog\nhamster", "anchor": "freedom", "expand": False},
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 202)
        job = MapGenerationJob.objects.get(id=response.json()["id"])
        self.assertEqual(job.concept_map, concept_map)
        enqueue_job.assert_called_once_with(job.id)

        self.client.force_login(self.other)
        forbidden = self.client.get(f"/api/map-generation-jobs/{job.id}/")
        self.assertEqual(forbidden.status_code, 403)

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
        self.assertEqual(
            publish_response.json()["graph"]["meta"]["layout_model"],
            SEMANTIC_MDS_LAYOUT,
        )
        self.assertIn("layout_distance", publish_response.json()["graph"]["distances"][0])
        self.assertIn("clusters", publish_response.json()["graph"]["meta"])
        self.assertIn("projection_stress", publish_response.json()["graph"]["meta"])
        self.assertTrue(
            all(
                math.isfinite(float(node[coordinate]))
                for node in publish_response.json()["graph"]["nodes"]
                for coordinate in ("x", "y")
            )
        )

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
        self.assertEqual(response.json()["meta"]["input_mode"], "concept_list")
        self.assertEqual(
            [suggestion["label"] for suggestion in response.json()["meta"]["anchor_suggestions"]],
            ["domestication", "freedom"],
        )

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_api_create_accepts_optional_anchor_payload(self, _client):
        self.client.force_login(self.owner)

        response = self.client.post(
            "/api/maps/",
            data={"seed": "cat, dog, fish", "anchor": "freedom"},
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["meta"]["anchor"]["label"], "freedom")
        self.assertIn("anchor_similarity", payload["graph"]["nodes"][0])
        self.assertEqual(payload["meta"]["anchor_suggestions"][0]["label"], "domestication")
        self.assertNotIn("anchor_layout", payload["graph"]["meta"])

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
    def test_api_normalizes_legacy_set_create_payload_to_single_set(self, _client):
        self.client.force_login(self.owner)

        response = self.client.post(
            "/api/maps/",
            data={
                "sets": [
                    {"label": "Genres", "items": "memory\ndream"},
                    {"label": "Anchors", "items": "city\nritual"},
                ]
            },
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual([node["label"] for node in payload["graph"]["nodes"]], ["memory", "dream", "city", "ritual"])
        self.assertNotIn("map_mode", payload["graph"]["meta"])
        self.assertNotIn("set_label", payload["graph"]["nodes"][0])

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_api_normalizes_legacy_set_update_payload_to_single_set(self, _client):
        self.client.force_login(self.owner)
        concept_map = create_map_draft(self.owner, title="Existing", raw_input="memory\ndream", expand=False)

        response = self.client.patch(
            f"/api/maps/{concept_map.public_id}/draft/items/",
            data={
                "sets": [
                    {"label": "Current map", "items": "memory\ndream"},
                    {"label": "Anchors", "items": "city\nmachine"},
                ]
            },
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual([node["label"] for node in payload["graph"]["nodes"]], ["memory", "dream", "city", "machine"])
        self.assertNotIn("map_mode", payload["graph"]["meta"])
        self.assertNotIn("set_label", payload["graph"]["nodes"][1])
        self.assertEqual(payload["graph"]["meta"]["distance_count"], 6)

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
    def test_api_updates_draft_clusters_and_enforces_owner_scope(self, _client):
        self.client.force_login(self.owner)
        concept_map = create_map_draft_from_seed(self.owner, seed="cat, dog, fish")
        cluster_payload = {
            "clusters": [
                {"id": 0, "label": "Companions", "member_ids": ["0", "1"]},
                {"id": 1, "label": "Aquatic", "member_ids": ["2"]},
            ]
        }

        with patch("maps.services._openai_client", side_effect=AssertionError("OpenAI should not be called")):
            response = self.client.patch(
                f"/api/maps/{concept_map.public_id}/draft/clusters/",
                data=cluster_payload,
                content_type="application/json",
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual([node["cluster"] for node in response.json()["graph"]["nodes"]], [0, 0, 1])
        self.assertEqual(
            [cluster["label"] for cluster in response.json()["graph"]["meta"]["clusters"]],
            ["Companions", "Aquatic"],
        )

        self.client.force_login(self.other)
        forbidden = self.client.patch(
            f"/api/maps/{concept_map.public_id}/draft/clusters/",
            data=cluster_payload,
            content_type="application/json",
        )
        self.assertEqual(forbidden.status_code, 403)

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_api_sets_exact_cluster_count_with_automatic_names_and_strict_input(self, _client):
        self.client.force_login(self.owner)
        concept_map = create_map_draft_from_seed(self.owner, seed="cat, dog, fish")
        embedding_requests_before = deepcopy(_client.return_value.embeddings.requests)

        response = self.client.patch(
            f"/api/maps/{concept_map.public_id}/draft/clusters/",
            data={"cluster_count": 3},
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["graph"]["meta"]["cluster_count"], 3)
        self.assertEqual(
            payload["graph"]["meta"]["cluster_method"],
            "average_linkage_fixed_count_v1",
        )
        self.assertEqual(payload["graph"]["meta"]["requested_cluster_count"], 3)
        self.assertEqual(
            {node["cluster"] for node in payload["graph"]["nodes"]},
            {0, 1, 2},
        )
        self.assertTrue(
            all(
                cluster["label"]
                and cluster["rationale"]
                and cluster["label_source"] == CLUSTER_LABEL_VERSION
                for cluster in payload["graph"]["meta"]["clusters"]
            )
        )
        self.assertEqual(_client.return_value.embeddings.requests, embedding_requests_before)

        too_many = self.client.patch(
            f"/api/maps/{concept_map.public_id}/draft/clusters/",
            data={"cluster_count": 4},
            content_type="application/json",
        )
        self.assertEqual(too_many.status_code, 400)

        mixed_contracts = self.client.patch(
            f"/api/maps/{concept_map.public_id}/draft/clusters/",
            data={
                "cluster_count": 2,
                "clusters": [
                    {
                        "id": 0,
                        "label": "All concepts",
                        "member_ids": ["0", "1", "2"],
                    }
                ],
            },
            content_type="application/json",
        )
        self.assertEqual(mixed_contracts.status_code, 400)

        for invalid_type in (True, 3.0, "3"):
            with self.subTest(cluster_count=invalid_type):
                invalid = self.client.patch(
                    f"/api/maps/{concept_map.public_id}/draft/clusters/",
                    data={"cluster_count": invalid_type},
                    content_type="application/json",
                )
                self.assertEqual(invalid.status_code, 422)

        self.client.force_login(self.other)
        forbidden = self.client.patch(
            f"/api/maps/{concept_map.public_id}/draft/clusters/",
            data={"cluster_count": 2},
            content_type="application/json",
        )
        self.assertEqual(forbidden.status_code, 403)

    def test_api_returns_service_unavailable_when_cluster_naming_is_not_configured(self):
        with patch("maps.services._openai_client", return_value=SeedOpenAI()):
            concept_map = create_map_draft_from_seed(self.owner, seed="cat, dog, fish")
        self.client.force_login(self.owner)

        with override_settings(OPENAI_API_KEY=""):
            response = self.client.patch(
                f"/api/maps/{concept_map.public_id}/draft/clusters/",
                data={"cluster_count": 3},
                content_type="application/json",
            )

        self.assertEqual(response.status_code, 503)

    def test_api_returns_service_unavailable_when_cluster_naming_provider_fails(self):
        with patch("maps.services._openai_client", return_value=SeedOpenAI()):
            concept_map = create_map_draft_from_seed(self.owner, seed="cat, dog, fish")
        concept_map.refresh_from_db()
        graph_before = deepcopy(concept_map.draft_graph_json)
        self.client.force_login(self.owner)

        class FailingResponses:
            def create(self, **_kwargs):
                raise RuntimeError("provider unavailable")

        with patch(
            "maps.services._openai_client",
            return_value=SimpleNamespace(responses=FailingResponses()),
        ):
            response = self.client.patch(
                f"/api/maps/{concept_map.public_id}/draft/clusters/",
                data={"cluster_count": 3},
                content_type="application/json",
            )

        self.assertEqual(response.status_code, 503)
        concept_map.refresh_from_db()
        self.assertEqual(concept_map.draft_graph_json, graph_before)

    @patch("maps.services._openai_client", side_effect=AssertionError("AI should not be called"))
    def test_api_rejects_reclustering_while_draft_generation_is_active(self, _client):
        with patch("maps.services._openai_client", return_value=SeedOpenAI()):
            concept_map = create_map_draft_from_seed(self.owner, seed="cat, dog, fish")
        MapGenerationJob.objects.create(
            owner=self.owner,
            concept_map=concept_map,
            operation=MapGenerationJob.OPERATION_UPDATE,
            status=MapGenerationJob.STATUS_QUEUED,
        )
        self.client.force_login(self.owner)

        response = self.client.patch(
            f"/api/maps/{concept_map.public_id}/draft/clusters/",
            data={"cluster_count": 3},
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 409)
        _client.assert_not_called()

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

    @patch("maps.services._openai_client", return_value=FakeOpenAI())
    def test_draft_json_is_structured_and_owner_only(self, _client):
        concept_map = create_map_draft(
            self.owner,
            title="Private",
            raw_input="memory\ndream\ncity",
            expand=False,
        )
        draft_url = f"/api/maps/{concept_map.public_id}/draft/"

        self.assertEqual(self.client.get(draft_url).status_code, 404)

        self.client.force_login(self.other)
        self.assertEqual(self.client.get(draft_url).status_code, 404)

        self.client.force_login(self.owner)
        response = self.client.get(draft_url)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response["Content-Type"], "application/json; charset=utf-8")
        payload = response.json()
        self.assertEqual(payload["public_id"], str(concept_map.public_id))
        self.assertEqual(payload["title"], "Private")
        self.assertTrue(payload["is_owner"])
        self.assertTrue(payload["has_unpublished_changes"])
        self.assertEqual(set(payload["graph"]), {"nodes", "edges", "distances", "meta"})
        self.assertNotIn("embedding_vector", payload["graph"]["nodes"][0])

    @patch("maps.services._openai_client", return_value=FakeOpenAI())
    def test_published_version_json_is_public_and_structured(self, _client):
        concept_map = create_map_draft(
            self.owner,
            title="Public",
            raw_input="memory\ndream\ncity",
            expand=False,
        )
        version = publish_map(concept_map)

        response = self.client.get(
            f"/api/maps/{concept_map.public_id}/versions/{version.version_number}/"
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["version"], version.version_number)
        self.assertEqual(payload["title"], "Public")
        self.assertFalse(payload["is_owner"])
        self.assertEqual(set(payload["graph"]), {"nodes", "edges", "distances", "meta"})
        self.assertNotIn("embedding_vector", payload["graph"]["nodes"][0])


@override_settings(EMBEDDING_PROVIDER="openai")
class MapGenerationBackgroundTests(TransactionTestCase):
    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_ninja_start_endpoint_returns_before_background_job_completes(self, _client):
        owner = User.objects.create_user(username="background-owner", password="test-pass")
        self.client.force_login(owner)

        response = self.client.post(
            "/api/map-generation-jobs/",
            data={"seed": "cat, dog, fish", "anchor": "freedom"},
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 202)
        job = MapGenerationJob.objects.get(id=response.json()["id"])
        deadline = time.monotonic() + 5
        while job.status in {MapGenerationJob.STATUS_QUEUED, MapGenerationJob.STATUS_RUNNING}:
            if time.monotonic() >= deadline:
                self.fail("Background map generation did not finish in time.")
            time.sleep(0.05)
            job.refresh_from_db()

        self.assertEqual(job.status, MapGenerationJob.STATUS_SUCCEEDED)
        self.assertEqual(job.progress, 100)
        self.assertIsNotNone(job.concept_map_id)


@override_settings(EMBEDDING_PROVIDER="openai")
class TemplateSmokeTests(TestCase):
    def setUp(self):
        self.owner = User.objects.create_user(username="owner", password="test-pass")
        self.client = Client()

    def test_homepage_uses_brand_title(self):
        response = self.client.get(reverse("maps:index"))

        self.assertContains(
            response,
            "<title>Unconscious Network - Mapping our collective unconscious</title>",
            html=True,
        )

    def test_subpages_use_brand_suffix_title_format(self):
        pages = (
            (reverse("maps:methodology"), "Methodology - Unconscious Network"),
            (reverse("login"), "Sign in - Unconscious Network"),
            (reverse("pro"), "Pro - Unconscious Network"),
        )

        for path, title in pages:
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertContains(response, f"<title>{title}</title>", html=True)

        self.client.force_login(self.owner)
        authenticated_pages = (
            (reverse("maps:new"), "New Map - Unconscious Network"),
            (reverse("maps:my_maps"), "My Maps - Unconscious Network"),
        )
        for path, title in authenticated_pages:
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertContains(response, f"<title>{title}</title>", html=True)

    def test_methodology_page_explains_the_complete_distance_geometry(self):
        response = self.client.get(reverse("maps:methodology"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "How a semantic map is made")
        self.assertContains(response, "Every pair matters")
        self.assertContains(response, "n(n−1)/2")
        self.assertContains(response, "Classical MDS")
        self.assertContains(response, "projection stress")
        self.assertContains(response, "Visible edges are filtered")
        self.assertContains(response, "An anchor is only a lens")
        self.assertContains(response, "Labels may move; nodes do not")
        self.assertContains(response, "set_centered_angular_mds_v1")
        self.assertContains(response, 'aria-current="page"')

    def test_shared_navigation_links_to_methodology_instead_of_about(self):
        response = self.client.get(reverse("maps:index"))

        self.assertContains(response, reverse("maps:methodology"), count=2)
        self.assertContains(response, ">Methodology</a>", count=2)
        self.assertNotContains(response, ">About</a>")

    @patch("maps.services._openai_client", return_value=FakeOpenAI())
    def test_published_map_has_complete_social_metadata(self, _client):
        concept_map = create_map_draft(
            self.owner,
            title="Memory & Dream Atlas",
            raw_input="memory\ndream\ncity",
            expand=False,
        )
        version = publish_map(concept_map)

        response = self.client.get(
            reverse("maps:detail", args=[concept_map.public_id]),
            secure=True,
        )

        canonical_url = (
            f"https://testserver{reverse('maps:detail', args=[concept_map.public_id])}"
        )
        image_url = (
            "https://testserver"
            f"{reverse('maps:social_image', args=[concept_map.public_id, version.version_number])}"
        )
        self.assertContains(
            response,
            "<title>Memory &amp; Dream Atlas - Unconscious Network</title>",
            html=True,
        )
        self.assertContains(
            response,
            f'<link rel="canonical" href="{canonical_url}">',
            html=True,
        )
        self.assertContains(response, '<meta property="og:type" content="website">', html=True)
        self.assertContains(
            response,
            'property="og:title" content="Memory &amp; Dream Atlas - Unconscious Network"',
        )
        self.assertContains(response, f'property="og:image" content="{image_url}"')
        self.assertContains(response, 'property="og:image:width" content="1200"')
        self.assertContains(response, 'property="og:image:height" content="630"')
        self.assertContains(response, 'name="twitter:card" content="summary_large_image"')
        self.assertContains(response, "a semantic map connecting 3 concepts")
        self.assertContains(
            response,
            'name="robots" content="index, follow, max-image-preview:large"',
        )

    @patch("maps.services._openai_client", return_value=FakeOpenAI())
    def test_permanent_version_social_metadata_is_version_specific(self, _client):
        concept_map = create_map_draft(
            self.owner,
            title="First map",
            raw_input="memory\ndream\ncity",
            expand=False,
        )
        version_one = publish_map(concept_map)
        update_map_draft(
            concept_map,
            title="Second map",
            raw_input="memory\ndream\nritual",
            expand=False,
        )
        publish_map(concept_map)

        response = self.client.get(
            reverse(
                "maps:version",
                args=[concept_map.public_id, version_one.version_number],
            ),
            secure=True,
        )

        permanent_url = (
            "https://testserver"
            f"{reverse('maps:version', args=[concept_map.public_id, version_one.version_number])}"
        )
        image_url = (
            "https://testserver"
            f"{reverse('maps:social_image', args=[concept_map.public_id, version_one.version_number])}"
        )
        self.assertContains(
            response,
            f'<link rel="canonical" href="{permanent_url}">',
            html=True,
        )
        self.assertContains(response, f'property="og:url" content="{permanent_url}"')
        self.assertContains(response, f'property="og:image" content="{image_url}"')
        self.assertContains(response, 'property="og:title" content="First map - Unconscious Network"')
        self.assertNotContains(
            response,
            'property="og:title" content="Second map - Unconscious Network"',
        )

    @patch("maps.services._openai_client", return_value=FakeOpenAI())
    def test_private_draft_is_not_exposed_to_social_crawlers(self, _client):
        concept_map = create_map_draft(
            self.owner,
            title="Private associations",
            raw_input="memory\ndream",
            expand=False,
        )
        self.client.force_login(self.owner)

        response = self.client.get(reverse("maps:detail", args=[concept_map.public_id]))

        self.assertContains(
            response,
            'name="robots" content="noindex, nofollow, noimageindex"',
        )
        self.assertNotContains(response, 'property="og:image"')
        self.assertNotContains(response, 'name="twitter:card"')

    @patch("maps.services._openai_client", return_value=FakeOpenAI())
    def test_social_image_is_a_cacheable_open_graph_png(self, _client):
        concept_map = create_map_draft(
            self.owner,
            title="Semantic Geometry",
            raw_input="memory\ndream\ncity\nritual",
            expand=False,
        )
        version = publish_map(concept_map)
        image_path = reverse(
            "maps:social_image",
            args=[concept_map.public_id, version.version_number],
        )

        response = self.client.get(image_path)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response["Content-Type"], "image/png")
        self.assertIn("public", response["Cache-Control"])
        self.assertIn("max-age=31536000", response["Cache-Control"])
        self.assertIn("immutable", response["Cache-Control"])
        self.assertEqual(
            response["Content-Disposition"],
            'inline; filename="semantic-map-v1.png"',
        )
        with Image.open(BytesIO(response.content)) as image:
            self.assertEqual(image.format, "PNG")
            self.assertEqual(image.size, (1200, 630))
            self.assertEqual(image.mode, "RGB")

        self.assertEqual(self.client.head(image_path).status_code, 200)

    def test_authenticated_shared_navigation_and_profile_menu_are_simplified(self):
        self.client.force_login(self.owner)

        response = self.client.get(reverse("maps:index"))

        html = response.content.decode()
        navigation = re.search(r"<nav\b.*?</nav>", html, re.DOTALL).group()
        profile_menu = re.search(
            r'<details class="profile-menu relative">.*?</details>',
            html,
            re.DOTALL,
        ).group()

        self.assertNotIn("Browse Atlas", navigation)
        self.assertNotIn("My Maps", navigation)
        self.assertIn("Create Map", navigation)
        self.assertIn("Methodology", navigation)
        self.assertIn("My Maps", profile_menu)
        self.assertNotIn("Free · 1 map included", profile_menu)
        self.assertNotIn("Billing", profile_menu)
        self.assertContains(response, "document.querySelectorAll('.profile-menu[open]')")
        self.assertContains(response, "!profileMenu.contains(event.target)")

    @patch("maps.services._openai_client", return_value=FakeOpenAI())
    def test_homepage_renders_five_latest_published_maps_as_static_graphs(self, _client):
        published_titles = []
        for index in range(6):
            concept_map = create_map_draft(
                self.owner,
                title=f"Published map {index + 1}",
                raw_input="memory\ndream" if index % 2 == 0 else "city\nritual",
                expand=False,
            )
            publish_map(concept_map)
            published_titles.append(concept_map.draft_title)

        response = self.client.get(reverse("maps:index"))

        self.assertNotContains(response, published_titles[0])
        for title in published_titles[1:]:
            self.assertContains(response, title)
        html = response.content.decode()
        for newer, older in zip(reversed(published_titles[1:]), reversed(published_titles[1:-1])):
            self.assertLess(html.index(newer), html.index(older))
        self.assertNotContains(response, "Atlas of our collective unconscious")
        self.assertNotContains(response, "Latest published maps")
        self.assertNotContains(response, "Five recent public artifacts")
        self.assertContains(response, "Unconscious Network")
        self.assertContains(response, "Mapping our collective unconscious", count=3)
        self.assertNotContains(response, "Map of the Day")
        self.assertNotContains(response, "Featured Artifact")
        self.assertContains(response, "Start a semantic map")
        self.assertContains(response, 'name="seed"')
        self.assertContains(response, 'data-map-generation-form')
        self.assertContains(response, 'data-generation-url="/api/map-generation-jobs/"')
        self.assertContains(response, 'data-generation-progress')
        self.assertContains(response, "Closest pairs", count=5)
        self.assertNotContains(response, "data-edge-filter")
        self.assertContains(response, "maps/label-layout.js")
        self.assertContains(response, "maps/generation.js")
        self.assertContains(response, "graph-label-leader")
        self.assertContains(response, "data-graph-static", count=5)
        self.assertNotContains(response, "data-node-popover")
        self.assertNotContains(response, "data-graph-legend")
        self.assertNotContains(response, "data-fit-graph")

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_homepage_renders_anchor_proximity_instead_of_closest_pairs(self, _client):
        concept_map = create_map_draft_from_seed(
            self.owner,
            seed="cat, dog, fish",
            anchor="freedom",
        )
        publish_map(concept_map)

        response = self.client.get(reverse("maps:index"))

        self.assertContains(response, "Anchor proximity")
        self.assertContains(response, "freedom")
        self.assertNotContains(response, "Closest pairs")
        self.assertContains(response, "data-graph-static", count=1)

    def test_new_map_renders_single_seed_textarea(self):
        self.client.force_login(self.owner)

        response = self.client.get(reverse("maps:new"))

        self.assertContains(response, "My Maps")
        self.assertContains(response, reverse("maps:my_maps"))
        self.assertContains(response, 'name="seed"')
        self.assertContains(response, 'name="anchor"')
        self.assertContains(response, "Map seed")
        self.assertNotContains(response, "Multiple sets")
        self.assertNotContains(response, 'name="set_label"')
        self.assertNotContains(response, 'name="set_items"')
        self.assertNotContains(response, 'name="title"')
        self.assertNotContains(response, 'name="expand"')
        self.assertNotContains(response, 'name="relationship_mode"')
        self.assertContains(response, 'data-map-generation-form')
        self.assertContains(response, 'data-generation-url="/api/map-generation-jobs/"')
        self.assertContains(response, 'data-generation-progress')
        self.assertContains(response, 'aria-live="polite"')

    def test_my_maps_requires_login(self):
        response = self.client.get(reverse("maps:my_maps"))

        self.assertEqual(response.status_code, 302)
        self.assertIn(reverse("login"), response["Location"])

    @patch("maps.services._openai_client", return_value=FakeOpenAI())
    def test_my_maps_renders_owned_drafts_and_published_maps(self, _client):
        other = User.objects.create_user(username="other", password="test-pass")
        private_draft = create_map_draft(self.owner, title="Private Draft", raw_input="memory\ndream", expand=False)
        published_map = create_map_draft(self.owner, title="Public Map", raw_input="city\nritual", expand=False)
        version = publish_map(published_map)
        create_map_draft(other, title="Other Map", raw_input="machine\nmyth", expand=False)
        self.client.force_login(self.owner)

        response = self.client.get(reverse("maps:my_maps"))

        self.assertContains(response, "My Maps")
        self.assertContains(response, "Private Draft")
        self.assertContains(response, "Private draft")
        self.assertContains(response, "Public Map")
        self.assertContains(response, "Published")
        self.assertContains(response, f"Public v{version.version_number}")
        self.assertContains(response, reverse("maps:detail", args=[private_draft.public_id]))
        self.assertContains(response, reverse("maps:version", args=[published_map.public_id, version.version_number]))
        self.assertNotContains(response, "Other Map")

    @patch("maps.services._openai_client", return_value=FakeOpenAI())
    def test_owner_detail_renders_private_draft_state(self, _client):
        self.client.force_login(self.owner)
        concept_map = create_map_draft(self.owner, title="Draft", raw_input="memory\ndream", expand=False)

        response = self.client.get(reverse("maps:detail", args=[concept_map.public_id]))

        self.assertContains(response, "Draft")
        self.assertContains(response, "Publish")
        self.assertContains(response, "Draft Items")
        self.assertContains(response, "Manage items")
        self.assertContains(response, "Revision tools")
        self.assertContains(response, "Add item")
        self.assertContains(response, "Edit anchor")
        self.assertContains(response, "Modify clusters")
        self.assertContains(response, "Manage all items")
        self.assertContains(response, 'name="anchor"')
        self.assertContains(response, "Anchor concept")
        self.assertNotContains(response, "Add set")
        self.assertContains(response, 'name="title"')
        self.assertContains(response, 'data-title-form')
        self.assertContains(response, 'data-title-input')
        self.assertContains(response, 'data-draft-title-url')
        self.assertContains(response, 'data-draft-clusters-url')
        self.assertContains(response, 'name="items_text"')
        self.assertContains(response, 'value="remove_element"')
        self.assertContains(response, 'data-open-items-modal')
        self.assertNotContains(response, 'data-open-set-modal')
        self.assertContains(response, 'data-items-modal')
        self.assertContains(response, 'data-clusters-modal')
        self.assertContains(response, 'data-clusters-form')
        self.assertContains(response, 'data-cluster-count-input')
        self.assertContains(response, 'data-decrement-cluster-count')
        self.assertContains(response, 'data-increment-cluster-count')
        self.assertContains(response, 'data-current-cluster-count')
        self.assertContains(response, 'data-cluster-node-count')
        self.assertContains(response, 'data-clusters-submit')
        self.assertContains(response, 'data-cluster-selection-status')
        self.assertContains(response, "Set cluster count")
        self.assertContains(response, "Grouping and names are automatic")
        self.assertContains(response, "Node positions stay unchanged")
        self.assertContains(response, "JSON.stringify({ cluster_count: targetClusterCount })")
        self.assertNotContains(response, 'data-add-cluster')
        self.assertNotContains(response, 'data-cluster-fields')
        self.assertNotContains(response, 'data-cluster-assignments')
        self.assertNotContains(response, 'data-node-cluster')
        self.assertNotContains(response, "Cluster names")
        self.assertNotContains(response, "Item assignments")
        self.assertContains(response, 'role="dialog"')
        self.assertContains(response, 'data-close-items-modal')
        self.assertContains(response, 'data-items-form')
        self.assertContains(response, 'data-remove-item-form')
        self.assertContains(response, 'data-draft-items-url')
        self.assertContains(response, 'data-draft-generation-url')
        self.assertContains(response, 'data-generation-progress')
        self.assertContains(response, 'data-node-popover')
        self.assertContains(response, 'data-graph-legend')
        self.assertContains(response, 'id="detail-graph-legend"')
        self.assertContains(response, 'role="note"')
        self.assertContains(response, "Save & regenerate")
        self.assertNotContains(response, "Only you can see this draft")
        self.assertNotContains(response, "You have unpublished draft changes")
        self.assertNotContains(response, "Node Detail")
        self.assertNotContains(response, "Versions")
        self.assertContains(response, 'class="profile-menu relative"')
        self.assertNotContains(response, 'name="element_label"')
        self.assertNotContains(response, 'name="element_description"')
        self.assertContains(response, "Expand with AI")
        self.assertNotContains(response, "User provided")
        self.assertNotContains(response, "AI expanded")
        self.assertNotContains(response, "Regenerate Draft")
        self.assertNotContains(response, 'name="relationship_mode"')
        self.assertNotContains(response, "data-edge-filter")
        self.assertContains(response, "const initialGraph = JSON.parse")
        self.assertContains(response, f'href="/api/maps/{concept_map.public_id}/draft/"')
        self.assertContains(response, 'aria-label="Open map JSON in a new tab"')
        self.assertContains(response, 'target="_blank"')
        self.assertContains(response, 'rel="noopener"')
        html = response.content.decode()
        self.assertLess(html.index('id="detail-graph-legend"'), html.index('id="detail-graph"'))

    @patch("maps.services._openai_client", return_value=FakeOpenAI())
    def test_owner_permanent_version_does_not_replace_draft_sidebar_from_snapshot(self, _client):
        self.client.force_login(self.owner)
        concept_map = create_map_draft(
            self.owner,
            title="Published snapshot",
            raw_input="memory\ndream\ncity",
            expand=False,
        )
        version = publish_map(concept_map)

        response = self.client.get(
            reverse("maps:version", args=[concept_map.public_id, version.version_number])
        )

        self.assertContains(response, "Draft Items")
        self.assertContains(
            response,
            f'href="/api/maps/{concept_map.public_id}/versions/{version.version_number}/"',
        )
        self.assertNotContains(response, "const initialGraph = JSON.parse")

    @patch("maps.services._openai_client", return_value=FakeOpenAI())
    def test_public_detail_and_permalink_link_to_the_displayed_version_json(self, _client):
        concept_map = create_map_draft(
            self.owner,
            title="Public",
            raw_input="memory\ndream\ncity",
            expand=False,
        )
        version = publish_map(concept_map)
        json_url = f"/api/maps/{concept_map.public_id}/versions/{version.version_number}/"

        for page_url in (
            reverse("maps:detail", args=[concept_map.public_id]),
            reverse("maps:version", args=[concept_map.public_id, version.version_number]),
        ):
            with self.subTest(page_url=page_url):
                response = self.client.get(page_url)
                self.assertContains(response, f'href="{json_url}"')
                self.assertContains(response, 'aria-label="Open map JSON in a new tab"')
                self.assertContains(response, 'target="_blank"')
                self.assertContains(response, 'rel="noopener"')

    @patch("maps.services._openai_client", return_value=FakeOpenAI())
    def test_owner_detail_hides_multi_set_editor_for_legacy_multi_set_draft(self, _client):
        self.client.force_login(self.owner)
        concept_map = create_map_draft_from_sets(
            self.owner,
            sets=[
                {"label": "Figures", "items": "memory\ndream"},
                {"label": "Anchors", "items": "city\nritual"},
            ],
        )

        response = self.client.get(reverse("maps:detail", args=[concept_map.public_id]))

        self.assertContains(response, 'data-items-mode="single"')
        self.assertNotContains(response, 'name="set_label"')
        self.assertNotContains(response, 'name="set_items"')
        self.assertContains(response, "Figures")
        self.assertContains(response, "Anchors")
        self.assertNotContains(response, "Add set")
        self.assertContains(response, "Expand with AI")
        self.assertContains(response, "data-expand-button")

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_owner_detail_includes_descriptions_for_node_popovers(self, _client):
        self.client.force_login(self.owner)
        concept_map = create_map_draft_from_seed(self.owner, seed="cat, dog, fish")

        response = self.client.get(reverse("maps:detail", args=[concept_map.public_id]))

        self.assertContains(response, 'data-node-popover')
        self.assertContains(response, "small domesticated feline")
        self.assertContains(response, 'data-anchor-suggestions')
        self.assertContains(response, 'data-anchor-suggestion="domestication"')
        self.assertContains(response, 'data-anchor-suggestion="freedom"')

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

    @patch("maps.services._openai_client", return_value=FakeOpenAI())
    def test_malformed_persisted_graph_renders_explicit_error_payload(self, _client):
        concept_map = create_map_draft(
            self.owner,
            title="Invalid snapshot",
            raw_input="memory\ndream\ncity",
            expand=False,
        )
        version = publish_map(concept_map)
        graph_json = dict(version.graph_json)
        graph_json["meta"] = {**graph_json["meta"], "layout_model": "all_pair_cosine_distance"}
        version.graph_json = graph_json
        version.save(update_fields=["graph_json"])

        response = self.client.get(
            reverse("maps:version", args=[concept_map.public_id, version.version_number])
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Only set_centered_angular_mds_v1 graph payloads are supported.")
        self.assertContains(response, 'data-network-graph')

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
