import json
from datetime import timedelta
from unittest.mock import patch
from uuid import uuid4

from django.contrib.auth.models import AnonymousUser, User
from django.db import transaction
from django.db.backends.postgresql.base import DatabaseWrapper
from django.db.models.query import QuerySet
from django.test import TestCase, override_settings
from django.utils import timezone

from .agent_contract import (
    CONTRACT_VERSION,
    _owned_map,
    draft_revision,
    get_tool_manifest,
    invoke_tool,
)
from .jobs import run_map_generation_job
from .models import (
    AgentMutationReceipt,
    ConceptMap,
    MapAnchor,
    MapCreationReservation,
    MapGenerationJob,
)
from .services import (
    DraftRevisionError,
    create_map_draft,
    parse_concepts,
    publish_map,
    update_map_draft_from_terms,
)
from .tests import FakeOpenAI, SeedOpenAI


def error_code(result):
    return result.get("error", {}).get("code")


@override_settings(EMBEDDING_PROVIDER="openai")
class AgentContractTestCase(TestCase):
    def setUp(self):
        self.owner = User.objects.create_user(
            username="internal-owner-7f5",
            email="owner@example.com",
            password="test-pass",
        )
        self.viewer = User.objects.create_user(
            username="internal-viewer-9a2",
            email="viewer@example.com",
            password="test-pass",
        )
        self.owner.profile.handle = "atlas-owner"
        self.owner.profile.display_name = "Atlas Owner"
        self.owner.profile.save(update_fields=["handle", "display_name", "updated_at"])
        self.viewer.profile.handle = "atlas-viewer"
        self.viewer.profile.save(update_fields=["handle", "updated_at"])

    def create_draft(self, owner=None, *, title="Test Map", items="memory\ndream\ncity"):
        with patch("maps.services._openai_client", return_value=FakeOpenAI()):
            return create_map_draft(
                owner or self.owner,
                title=title,
                raw_input=items,
                expand=False,
            )

    def invoke(self, name, arguments, actor=None):
        return invoke_tool(name, arguments, actor=actor if actor is not None else self.owner)


class AgentContractManifestTests(AgentContractTestCase):
    def test_manifest_exposes_all_tools_schemas_annotations_and_confirmation_policy(self):
        manifest = get_tool_manifest()
        tools = {tool["name"]: tool for tool in manifest["tools"]}

        self.assertEqual(manifest["contract_version"], CONTRACT_VERSION)
        self.assertEqual(len(tools), 14)
        self.assertEqual(
            {
                name
                for name, tool in tools.items()
                if tool["requiresConfirmation"]
            },
            {"publish_map", "remove_map_draft_item", "delete_map_anchor"},
        )
        self.assertTrue(tools["search_maps"]["annotations"]["readOnlyHint"])
        self.assertTrue(tools["get_account_capabilities"]["annotations"]["readOnlyHint"])
        self.assertFalse(tools["get_account_capabilities"]["requiresConfirmation"])
        self.assertTrue(tools["replace_map_draft"]["annotations"]["destructiveHint"])
        self.assertTrue(tools["publish_map"]["annotations"]["openWorldHint"])
        self.assertIn("properties", tools["create_map"]["inputSchema"])
        self.assertIn("anyOf", tools["create_map"]["outputSchema"])

    def test_discriminated_source_schema_rejects_invalid_or_oversized_input(self):
        invalid_kind = self.invoke(
            "create_map",
            {"source": {"kind": "unknown", "text": "memory"}, "idempotency_key": str(uuid4())},
        )
        duplicate_items = self.invoke(
            "create_map",
            {
                "source": {"kind": "concepts", "items": ["Dream", " dream "]},
                "idempotency_key": str(uuid4()),
            },
        )
        oversized_brief = self.invoke(
            "create_map",
            {
                "source": {"kind": "brief", "text": "x" * 4001},
                "idempotency_key": str(uuid4()),
            },
        )

        self.assertEqual(error_code(invalid_kind), "VALIDATION_ERROR")
        self.assertEqual(error_code(duplicate_items), "VALIDATION_ERROR")
        self.assertEqual(error_code(oversized_brief), "VALIDATION_ERROR")


class AgentContractReadTests(AgentContractTestCase):
    def test_account_capabilities_require_authentication(self):
        result = invoke_tool(
            "get_account_capabilities",
            {},
            actor=AnonymousUser(),
        )

        self.assertEqual(error_code(result), "AUTHENTICATION_REQUIRED")

    def test_free_account_capabilities_expose_map_and_anchor_limits(self):
        available = self.invoke("get_account_capabilities", {})
        MapCreationReservation.objects.create(owner=self.owner)
        reserved = self.invoke("get_account_capabilities", {})

        self.assertEqual(
            available["data"],
            {
                "plan": "free",
                "maps": {
                    "owned": 0,
                    "limit": 1,
                    "can_create": True,
                    "active_generation_reservation": False,
                },
                "anchors": {"limit_per_user_per_map": 20},
            },
        )
        self.assertFalse(reserved["data"]["maps"]["can_create"])
        self.assertTrue(reserved["data"]["maps"]["active_generation_reservation"])

    def test_pro_account_capabilities_have_no_map_limit_or_billing_leakage(self):
        self.create_draft()
        profile = self.owner.profile
        profile.stripe_subscription_id = "sub_secret_agent_contract"
        profile.stripe_product_id = "prod_secret_agent_contract"
        profile.stripe_subscription_status = "active"
        profile.save()

        result = self.invoke("get_account_capabilities", {})
        serialized = json.dumps(result)

        self.assertEqual(result["data"]["plan"], "pro")
        self.assertEqual(result["data"]["maps"]["owned"], 1)
        self.assertIsNone(result["data"]["maps"]["limit"])
        self.assertTrue(result["data"]["maps"]["can_create"])
        self.assertNotIn("sub_secret_agent_contract", serialized)
        self.assertNotIn("prod_secret_agent_contract", serialized)

    def test_search_combines_public_and_own_maps_without_leaking_other_drafts(self):
        own_private = self.create_draft(title="Private Memory Atlas", items="memory\ndream\ncity")
        public_map = self.create_draft(
            self.viewer,
            title="Public Ritual Atlas",
            items="ritual\nceremony\nfestival",
        )
        publish_map(public_map)
        self.create_draft(
            self.viewer,
            title="Hidden Quantum Notes",
            items="memory\ndream\ncity",
        )

        own_result = self.invoke(
            "search_maps",
            {"query": "memory", "scope": "all", "state": "all"},
        )
        public_result = self.invoke(
            "search_maps",
            {"query": "ritual", "scope": "public", "state": "published"},
        )
        hidden_result = self.invoke(
            "search_maps",
            {"query": "quantum", "scope": "all", "state": "all"},
        )

        self.assertEqual(
            [item["map_id"] for item in own_result["data"]["maps"]],
            [str(own_private.public_id)],
        )
        self.assertEqual(
            [item["map_id"] for item in public_result["data"]["maps"]],
            [str(public_map.public_id)],
        )
        self.assertEqual(hidden_result["data"]["maps"], [])

    def test_search_cursor_is_opaque_paginated_and_rejects_tampering(self):
        maps = [
            self.create_draft(title=f"Map {index}", items=f"item-{index}\ndream\ncity")
            for index in range(3)
        ]
        first = self.invoke("search_maps", {"scope": "mine", "limit": 2})
        cursor = first["data"]["next_cursor"]
        second = self.invoke("search_maps", {"scope": "mine", "limit": 2, "cursor": cursor})
        invalid = self.invoke("search_maps", {"scope": "mine", "cursor": cursor + "tampered"})

        returned = {
            item["map_id"]
            for page in (first, second)
            for item in page["data"]["maps"]
        }
        self.assertEqual(returned, {str(concept_map.public_id) for concept_map in maps})
        self.assertIsNone(second["data"]["next_cursor"])
        self.assertEqual(error_code(invalid), "VALIDATION_ERROR")

    def test_get_map_summary_and_graph_share_artifact_and_hide_sensitive_data(self):
        concept_map = self.create_draft()
        revision = draft_revision(concept_map)

        summary = self.invoke(
            "get_map",
            {"map_id": str(concept_map.public_id), "artifact": "draft"},
        )
        graph_result = self.invoke(
            "get_map",
            {"map_id": str(concept_map.public_id), "artifact": "draft", "detail": "graph"},
        )
        graph = graph_result["data"]["map"]["graph"]
        serialized = json.dumps(graph_result)

        self.assertNotIn("graph", summary["data"]["map"])
        self.assertEqual(summary["data"]["map"]["artifact"]["revision"], revision)
        self.assertEqual(graph_result["data"]["map"]["artifact"]["revision"], revision)
        self.assertTrue(all(node["id"].startswith("nd1_") for node in graph["nodes"]))
        node_ids = {node["id"] for node in graph["nodes"]}
        self.assertTrue(all(edge["source"] in node_ids and edge["target"] in node_ids for edge in graph["edges"]))
        self.assertNotIn("embedding_vector", serialized)
        self.assertNotIn("owner@example.com", serialized)
        self.assertNotIn("internal-owner-7f5", serialized)

    def test_private_draft_is_not_found_for_non_owner_but_versions_are_public(self):
        concept_map = self.create_draft()
        private_result = invoke_tool(
            "get_map",
            {"map_id": str(concept_map.public_id), "artifact": "draft"},
            actor=self.viewer,
        )
        version = publish_map(concept_map)
        public_result = invoke_tool(
            "get_map",
            {
                "map_id": str(concept_map.public_id),
                "artifact": "version",
                "version_number": version.version_number,
            },
            actor=AnonymousUser(),
        )

        self.assertEqual(error_code(private_result), "NOT_FOUND")
        self.assertEqual(public_result["data"]["map"]["artifact"]["visibility"], "public")

    def test_get_map_returns_base_graph_and_separate_default_anchor_metadata(self):
        concept_map = self.create_draft()
        version = publish_map(concept_map)
        anchor = MapAnchor.objects.create(
            concept_map=concept_map,
            creator=self.owner,
            label="freedom",
            context_text="political and personal freedom",
            visibility=MapAnchor.VISIBILITY_PUBLIC,
            is_default=True,
        )

        result = invoke_tool(
            "get_map",
            {
                "map_id": str(concept_map.public_id),
                "artifact": "version",
                "version_number": version.version_number,
                "detail": "graph",
            },
            actor=AnonymousUser(),
        )
        data = result["data"]["map"]

        self.assertEqual(data["default_anchor_id"], str(anchor.id))
        self.assertNotIn("anchor", data["graph"]["meta"])
        self.assertTrue(all("anchor_score" not in node for node in data["graph"]["nodes"]))


class AgentContractMutationTests(AgentContractTestCase):
    def test_owned_map_limits_postgres_lock_to_concept_map(self):
        concept_map = self.create_draft()
        captured = {}
        select_for_update = QuerySet.select_for_update

        def capture_lock(queryset, *args, **kwargs):
            locked_queryset = select_for_update(queryset, *args, **kwargs)
            captured["queryset"] = locked_queryset
            captured["kwargs"] = kwargs
            return locked_queryset

        with patch.object(QuerySet, "select_for_update", new=capture_lock):
            with transaction.atomic():
                _owned_map(concept_map.public_id, self.owner, for_update=True)

        postgres = DatabaseWrapper(
            {
                "NAME": "lock_compilation_test",
                "USER": "",
                "PASSWORD": "",
                "HOST": "",
                "PORT": "",
                "OPTIONS": {},
                "AUTOCOMMIT": False,
                "TIME_ZONE": None,
                "CONN_HEALTH_CHECKS": False,
                "CONN_MAX_AGE": 0,
            },
            alias="lock_compilation_test",
        )
        postgres.get_autocommit = lambda: False
        sql, _ = captured["queryset"].query.get_compiler(connection=postgres).as_sql()

        self.assertEqual(captured["kwargs"], {"of": ("self",)})
        self.assertIn("LEFT OUTER JOIN", sql)
        self.assertIn('FOR UPDATE OF "maps_conceptmap"', sql)

    def test_free_map_quota_blocks_create_and_fork(self):
        source = self.create_draft()
        version = publish_map(source)

        create_result = self.invoke(
            "create_map",
            {
                "source": {"kind": "concepts", "items": ["memory", "dream"]},
                "idempotency_key": str(uuid4()),
            },
        )
        fork_result = self.invoke(
            "fork_map_version",
            {
                "map_id": str(source.public_id),
                "version_number": version.version_number,
                "idempotency_key": str(uuid4()),
            },
        )

        self.assertEqual(error_code(create_result), "UPGRADE_REQUIRED")
        self.assertEqual(error_code(fork_result), "UPGRADE_REQUIRED")
        self.assertEqual(ConceptMap.objects.filter(owner=self.owner).count(), 1)

    @patch("maps.jobs.enqueue_map_generation_job")
    def test_pro_map_quota_allows_create_and_fork(self, enqueue_job):
        source = self.create_draft()
        version = publish_map(source)
        profile = self.owner.profile
        profile.stripe_subscription_id = "sub_agent_pro"
        profile.stripe_product_id = "prod_agent_pro"
        profile.stripe_subscription_status = "active"
        profile.save()

        create_result = self.invoke(
            "create_map",
            {
                "source": {"kind": "concepts", "items": ["memory", "dream"]},
                "idempotency_key": str(uuid4()),
            },
        )
        fork_result = self.invoke(
            "fork_map_version",
            {
                "map_id": str(source.public_id),
                "version_number": version.version_number,
                "idempotency_key": str(uuid4()),
            },
        )

        self.assertIn("job", create_result["data"])
        self.assertIn("map", fork_result["data"])
        self.assertEqual(ConceptMap.objects.filter(owner=self.owner).count(), 2)
        self.assertFalse(MapCreationReservation.objects.filter(owner=self.owner).exists())
        enqueue_job.assert_called_once()

    @patch("maps.jobs.enqueue_map_generation_job")
    def test_create_map_is_async_idempotent_and_detects_key_reuse(self, enqueue_job):
        key = str(uuid4())
        arguments = {
            "source": {"kind": "concepts", "items": ["memory", "dream", "city"]},
            "idempotency_key": key,
        }
        first = self.invoke("create_map", arguments)
        retry = self.invoke("create_map", arguments)
        conflict = self.invoke(
            "create_map",
            {
                "source": {"kind": "concepts", "items": ["ritual", "city"]},
                "idempotency_key": key,
            },
        )

        self.assertEqual(first["data"], retry["data"])
        self.assertEqual(MapGenerationJob.objects.count(), 1)
        self.assertEqual(AgentMutationReceipt.objects.count(), 1)
        self.assertEqual(error_code(conflict), "IDEMPOTENCY_CONFLICT")
        enqueue_job.assert_called_once()

    @patch("maps.jobs.enqueue_map_generation_job")
    def test_replace_map_draft_queues_typed_source_and_rejects_stale_revision(self, enqueue_job):
        concept_map = self.create_draft()
        revision = draft_revision(concept_map)
        arguments = {
            "map_id": str(concept_map.public_id),
            "expected_revision": revision,
            "source": {
                "kind": "sets",
                "sets": [
                    {"label": "Figures", "items": ["memory", "dream"]},
                    {"label": "Places", "items": ["city", "forest"]},
                ],
            },
            "idempotency_key": str(uuid4()),
        }
        queued = self.invoke("replace_map_draft", arguments)
        job = MapGenerationJob.objects.get(id=queued["data"]["job"]["job_id"])
        stale = self.invoke(
            "replace_map_draft",
            {**arguments, "expected_revision": "dr1_stale", "idempotency_key": str(uuid4())},
        )

        self.assertEqual(job.input_payload["agent_source"]["kind"], "sets")
        self.assertEqual(job.input_payload["expected_revision"], revision)
        self.assertEqual(error_code(stale), "STALE_REVISION")
        enqueue_job.assert_called_once_with(job.id)

    def test_rename_advances_revision_and_retries_without_duplicate_mutation(self):
        concept_map = self.create_draft()
        old_revision = draft_revision(concept_map)
        key = str(uuid4())
        arguments = {
            "map_id": str(concept_map.public_id),
            "expected_revision": old_revision,
            "title": "Renamed Map",
            "idempotency_key": key,
        }

        result = self.invoke("rename_map_draft", arguments)
        retry = self.invoke("rename_map_draft", arguments)
        stale = self.invoke(
            "rename_map_draft",
            {**arguments, "title": "Again", "idempotency_key": str(uuid4())},
        )

        new_revision = result["data"]["map"]["artifact"]["revision"]
        self.assertNotEqual(new_revision, old_revision)
        self.assertEqual(result["data"], retry["data"])
        self.assertEqual(error_code(stale), "STALE_REVISION")

    def test_draft_mutation_is_blocked_while_replacement_job_is_active(self):
        concept_map = self.create_draft()
        MapGenerationJob.objects.create(
            owner=self.owner,
            concept_map=concept_map,
            operation=MapGenerationJob.OPERATION_UPDATE,
            status=MapGenerationJob.STATUS_RUNNING,
            input_payload={"agent_source": {"kind": "brief", "text": "memory"}},
        )

        result = self.invoke(
            "rename_map_draft",
            {
                "map_id": str(concept_map.public_id),
                "expected_revision": draft_revision(concept_map),
                "title": "Blocked rename",
                "idempotency_key": str(uuid4()),
            },
        )

        self.assertEqual(error_code(result), "JOB_IN_PROGRESS")
        concept_map.refresh_from_db()
        self.assertEqual(concept_map.draft_title, "Test Map")

    def test_remove_item_requires_revision_scoped_node_id_and_updates_graph(self):
        concept_map = self.create_draft()
        graph_result = self.invoke(
            "get_map",
            {"map_id": str(concept_map.public_id), "artifact": "draft", "detail": "graph"},
        )
        map_data = graph_result["data"]["map"]
        node_id = map_data["graph"]["nodes"][1]["node_id"]
        with patch("maps.services._openai_client", side_effect=AssertionError("No AI call expected")):
            removed = self.invoke(
                "remove_map_draft_item",
                {
                    "map_id": str(concept_map.public_id),
                    "expected_revision": map_data["artifact"]["revision"],
                    "node_id": node_id,
                    "idempotency_key": str(uuid4()),
                },
            )

        self.assertEqual(removed["data"]["map"]["stats"]["node_count"], 2)
        self.assertNotIn(node_id, {node["node_id"] for node in removed["data"]["map"]["graph"]["nodes"]})

    def test_publish_is_immutable_idempotent_and_rejects_no_changes(self):
        concept_map = self.create_draft()
        revision = draft_revision(concept_map)
        key = str(uuid4())
        arguments = {
            "map_id": str(concept_map.public_id),
            "expected_revision": revision,
            "idempotency_key": key,
        }
        first = self.invoke("publish_map", arguments)
        retry = self.invoke("publish_map", arguments)
        no_changes = self.invoke(
            "publish_map",
            {**arguments, "idempotency_key": str(uuid4())},
        )

        self.assertEqual(first["data"], retry["data"])
        self.assertEqual(concept_map.versions.count(), 1)
        self.assertEqual(error_code(no_changes), "NO_CHANGES")

    def test_fork_uses_exact_public_version_and_preserves_attribution(self):
        source = self.create_draft()
        version = publish_map(source)
        forked = invoke_tool(
            "fork_map_version",
            {
                "map_id": str(source.public_id),
                "version_number": version.version_number,
                "title": "My Fork",
                "idempotency_key": str(uuid4()),
            },
            actor=self.viewer,
        )

        data = forked["data"]["map"]
        self.assertEqual(data["title"], "My Fork")
        self.assertEqual(data["forked_from"]["map_id"], str(source.public_id))
        self.assertEqual(data["forked_from"]["version_number"], version.version_number)

    def test_expired_idempotency_receipt_can_be_reused(self):
        concept_map = self.create_draft()
        key = uuid4()
        old_revision = draft_revision(concept_map)
        receipt = AgentMutationReceipt.objects.create(
            owner=self.owner,
            tool_name="rename_map_draft",
            idempotency_key=key,
            request_hash="expired",
            state=AgentMutationReceipt.STATE_COMPLETE,
            response_data={"expired": True},
        )
        AgentMutationReceipt.objects.filter(pk=receipt.pk).update(
            created_at=timezone.now() - timedelta(hours=25)
        )

        result = self.invoke(
            "rename_map_draft",
            {
                "map_id": str(concept_map.public_id),
                "expected_revision": old_revision,
                "title": "Fresh Request",
                "idempotency_key": str(key),
            },
        )

        self.assertEqual(result["data"]["map"]["title"], "Fresh Request")
        self.assertEqual(AgentMutationReceipt.objects.filter(idempotency_key=key).count(), 1)


class AgentContractJobTests(AgentContractTestCase):
    @patch("maps.services._openai_client", return_value=FakeOpenAI())
    def test_agent_concepts_job_completes_and_exposes_safe_owner_scoped_result(self, _client):
        job = MapGenerationJob.objects.create(
            owner=self.owner,
            operation=MapGenerationJob.OPERATION_CREATE,
            input_payload={
                "agent_source": {
                    "kind": "concepts",
                    "items": ["memory", "dream", "city"],
                    "title": "Agent Map",
                    "expand": False,
                    "relationship_mode": "clustered",
                }
            },
        )

        run_map_generation_job(job.id)
        owner_result = self.invoke("get_map_generation_job", {"job_id": str(job.id)})
        hidden_result = invoke_tool(
            "get_map_generation_job",
            {"job_id": str(job.id)},
            actor=self.viewer,
        )

        job.refresh_from_db()
        self.assertEqual(job.status, MapGenerationJob.STATUS_SUCCEEDED)
        self.assertEqual(owner_result["data"]["job"]["result"]["map_id"], str(job.concept_map.public_id))
        self.assertEqual(error_code(hidden_result), "NOT_FOUND")

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_agent_brief_job_uses_explicit_brief_interpretation(self, _client):
        brief = "başlıca dinler ve inanç sistemleri"
        job = MapGenerationJob.objects.create(
            owner=self.owner,
            operation=MapGenerationJob.OPERATION_CREATE,
            input_payload={"agent_source": {"kind": "brief", "text": brief}},
        )

        run_map_generation_job(job.id)

        job.refresh_from_db()
        self.assertEqual(job.status, MapGenerationJob.STATUS_SUCCEEDED)
        self.assertEqual(job.concept_map.draft_brief, brief)
        self.assertEqual(job.concept_map.draft_model_metadata["generation_source"], "ai_brief")

    @patch("maps.services._openai_client", return_value=FakeOpenAI())
    def test_agent_sets_job_preserves_multi_set_metadata(self, _client):
        job = MapGenerationJob.objects.create(
            owner=self.owner,
            operation=MapGenerationJob.OPERATION_CREATE,
            input_payload={
                "agent_source": {
                    "kind": "sets",
                    "sets": [
                        {"label": "Inner", "items": ["memory", "dream"]},
                        {"label": "Outer", "items": ["city", "ritual"]},
                    ],
                    "title": "Set Map",
                    "relationship_mode": "balanced",
                }
            },
        )

        run_map_generation_job(job.id)

        job.refresh_from_db()
        self.assertEqual(job.status, MapGenerationJob.STATUS_SUCCEEDED)
        self.assertEqual(job.concept_map.draft_graph_json["meta"]["map_mode"], "multi_set")
        self.assertEqual(
            [item["label"] for item in job.concept_map.draft_graph_json["meta"]["sets"]],
            ["Inner", "Outer"],
        )

    def test_stale_agent_replace_job_fails_with_stable_error_code(self):
        concept_map = self.create_draft()
        stale_revision = draft_revision(concept_map)
        concept_map.draft_updated_at = timezone.now() + timedelta(seconds=1)
        concept_map.save(update_fields=["draft_updated_at", "updated_at"])
        job = MapGenerationJob.objects.create(
            owner=self.owner,
            concept_map=concept_map,
            operation=MapGenerationJob.OPERATION_UPDATE,
            input_payload={
                "agent_source": {"kind": "brief", "text": "a map of memory"},
                "expected_revision": stale_revision,
            },
        )

        run_map_generation_job(job.id)

        job.refresh_from_db()
        self.assertEqual(job.status, MapGenerationJob.STATUS_FAILED)
        self.assertEqual(job.error_code, "STALE_REVISION")

    @patch("maps.services._openai_client", return_value=SeedOpenAI())
    def test_generated_draft_is_not_committed_when_revision_changes_during_work(self, _client):
        concept_map = self.create_draft()
        expected_updated_at = concept_map.draft_updated_at
        newer_updated_at = expected_updated_at + timedelta(seconds=1)
        ConceptMap.objects.filter(pk=concept_map.pk).update(
            draft_title="Concurrent edit",
            draft_updated_at=newer_updated_at,
        )

        with self.assertRaises(DraftRevisionError):
            update_map_draft_from_terms(
                concept_map,
                terms=parse_concepts("cat\ndog\nhamster"),
                expected_draft_updated_at=expected_updated_at,
            )

        concept_map.refresh_from_db()
        self.assertEqual(concept_map.draft_title, "Concurrent edit")
        self.assertEqual(concept_map.draft_updated_at, newer_updated_at)


class AgentContractAnchorTests(AgentContractTestCase):
    def setUp(self):
        super().setUp()
        self.concept_map = self.create_draft()
        self.version = publish_map(self.concept_map)

    def test_owner_anchor_is_public_overlay_uses_contract_ids_and_default_is_direct(self):
        with patch("maps.anchors._openai_client", return_value=SeedOpenAI()):
            created = self.invoke(
                "create_map_anchor",
                {
                    "map_id": str(self.concept_map.public_id),
                    "target": {"kind": "version", "version_number": self.version.version_number},
                    "label": "freedom",
                    "idempotency_key": str(uuid4()),
                },
            )
        anchor_id = created["data"]["anchor"]["id"]
        defaulted = self.invoke(
            "set_default_map_anchor",
            {
                "map_id": str(self.concept_map.public_id),
                "anchor_id": anchor_id,
                "idempotency_key": str(uuid4()),
            },
        )
        overlay = self.invoke(
            "get_map_anchor_overlay",
            {
                "map_id": str(self.concept_map.public_id),
                "anchor_id": anchor_id,
                "target": {"kind": "version", "version_number": self.version.version_number},
            },
        )

        self.assertEqual(created["data"]["anchor"]["visibility"], "public")
        self.assertTrue(all(node["node_id"].startswith("nd1_") for node in overlay["data"]["overlay"]["nodes"]))
        self.assertEqual(defaulted["data"]["default_anchor_id"], anchor_id)

    def test_viewer_anchor_is_private_hidden_from_owner_and_creator_can_delete_it(self):
        with patch("maps.anchors._openai_client", return_value=SeedOpenAI()):
            created = invoke_tool(
                "create_map_anchor",
                {
                    "map_id": str(self.concept_map.public_id),
                    "target": {"kind": "version", "version_number": self.version.version_number},
                    "label": "freedom",
                    "idempotency_key": str(uuid4()),
                },
                actor=self.viewer,
            )
        anchor_id = created["data"]["anchor"]["id"]
        owner_map = self.invoke(
            "get_map",
            {
                "map_id": str(self.concept_map.public_id),
                "artifact": "version",
                "version_number": self.version.version_number,
            },
        )
        deleted = invoke_tool(
            "delete_map_anchor",
            {
                "map_id": str(self.concept_map.public_id),
                "anchor_id": anchor_id,
                "idempotency_key": str(uuid4()),
            },
            actor=self.viewer,
        )

        self.assertEqual(created["data"]["anchor"]["visibility"], "private")
        self.assertNotIn(anchor_id, {item["id"] for item in owner_map["data"]["map"]["anchors"]})
        self.assertEqual(deleted["data"]["deleted_anchor_id"], anchor_id)
