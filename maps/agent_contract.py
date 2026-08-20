from __future__ import annotations

import hashlib
import json
import logging
from copy import deepcopy
from dataclasses import dataclass
from datetime import timedelta
from typing import Annotated, Any, Callable, Literal
from uuid import UUID, uuid4

import cohere
import openai
from django.core import signing
from django.db import IntegrityError, transaction
from django.db.models import Q
from django.urls import reverse
from django.utils import timezone
from django.utils.crypto import salted_hmac
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    create_model,
    field_validator,
    model_validator,
)

from .anchors import (
    MAX_ANCHORS_PER_USER,
    AnchorConflictError,
    AnchorLimitError,
    AnchorPermissionError,
    accessible_anchor_or_error,
    anchor_collection_payload,
    anchor_payload,
    base_graph_payload,
    create_anchor,
    default_anchor,
    delete_anchor,
    evaluation_payload,
    resolve_evaluation,
    set_default_anchor,
)
from .entitlements import (
    ProRequiredError,
    attach_reservation_to_job,
    create_with_entitlement,
    entitlement_snapshot,
    release_map_creation,
    reserve_map_creation,
)
from .models import (
    AgentMutationReceipt,
    ConceptMap,
    MapAnchor,
    MapGenerationJob,
)
from .services import (
    GraphInputError,
    OpenAISetupError,
    base_graph_json_for_version,
    fork_version,
    publish_map,
    remove_map_draft_element,
    strict_graph_json_payload,
    update_map_draft_title,
    validate_map_brief,
)


logger = logging.getLogger(__name__)

CONTRACT_VERSION = "unconscious-network.agent.v1"
IDEMPOTENCY_TTL = timedelta(hours=24)
MAX_BRIEF_LENGTH = 4000
MAX_LABEL_LENGTH = 180
MAX_SEARCH_QUERY_LENGTH = 200
MAX_MAP_ITEMS = 80
MIN_MAP_ITEMS = 2

RelationshipMode = Literal["clustered", "balanced", "broad"]
Label = Annotated[str, Field(min_length=1, max_length=MAX_LABEL_LENGTH)]


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


def _normalize_items(items: list[str]) -> list[str]:
    cleaned = [" ".join(item.strip().split()) for item in items]
    if any(not item for item in cleaned):
        raise ValueError("Map items cannot be empty.")
    normalized = [item.casefold() for item in cleaned]
    if len(normalized) != len(set(normalized)):
        raise ValueError("Map items must be unique, ignoring case and whitespace.")
    return cleaned


class BriefSource(ContractModel):
    kind: Literal["brief"]
    text: str = Field(min_length=1, max_length=MAX_BRIEF_LENGTH)


class ConceptsSource(ContractModel):
    kind: Literal["concepts"]
    items: list[Label] = Field(min_length=MIN_MAP_ITEMS, max_length=MAX_MAP_ITEMS)
    title: str | None = Field(default=None, max_length=MAX_LABEL_LENGTH)
    expand: bool = False
    relationship_mode: RelationshipMode = "clustered"

    @field_validator("items")
    @classmethod
    def validate_unique_items(cls, value: list[str]) -> list[str]:
        return _normalize_items(value)


class MapSetSource(ContractModel):
    label: Label
    items: list[Label] = Field(min_length=1, max_length=MAX_MAP_ITEMS)

    @field_validator("items")
    @classmethod
    def validate_unique_items(cls, value: list[str]) -> list[str]:
        return _normalize_items(value)


class SetsSource(ContractModel):
    kind: Literal["sets"]
    sets: list[MapSetSource] = Field(min_length=2, max_length=MAX_MAP_ITEMS)
    title: str | None = Field(default=None, max_length=MAX_LABEL_LENGTH)
    relationship_mode: RelationshipMode = "clustered"

    @model_validator(mode="after")
    def validate_total_items(self):
        items = [item for concept_set in self.sets for item in concept_set.items]
        if not MIN_MAP_ITEMS <= len(items) <= MAX_MAP_ITEMS:
            raise ValueError(f"Use between {MIN_MAP_ITEMS} and {MAX_MAP_ITEMS} total map items.")
        _normalize_items(items)
        return self


MapSource = Annotated[
    BriefSource | ConceptsSource | SetsSource,
    Field(discriminator="kind"),
]


class GetAccountCapabilitiesInput(ContractModel):
    pass


class SearchMapsInput(ContractModel):
    query: str | None = Field(default=None, max_length=MAX_SEARCH_QUERY_LENGTH)
    scope: Literal["public", "mine", "all"] = "all"
    state: Literal["published", "draft", "all"] = "all"
    owner_handle: str | None = Field(default=None, max_length=30)
    cursor: str | None = Field(default=None, max_length=2000)
    limit: int = Field(default=10, ge=1, le=20)

    @model_validator(mode="after")
    def validate_scope_and_state(self):
        if self.scope == "public" and self.state == "draft":
            raise ValueError("Public scope cannot be combined with draft state.")
        return self


class GetMapInput(ContractModel):
    map_id: UUID
    artifact: Literal["latest_published", "draft", "version"] = "latest_published"
    version_number: int | None = Field(default=None, ge=1)
    detail: Literal["summary", "graph"] = "summary"

    @model_validator(mode="after")
    def validate_version_number(self):
        if self.artifact == "version" and self.version_number is None:
            raise ValueError("version_number is required for a version artifact.")
        if self.artifact != "version" and self.version_number is not None:
            raise ValueError("version_number is only valid for a version artifact.")
        return self


class GetMapGenerationJobInput(ContractModel):
    job_id: UUID


class CreateMapInput(ContractModel):
    source: MapSource
    idempotency_key: UUID


class ReplaceMapDraftInput(ContractModel):
    map_id: UUID
    expected_revision: str = Field(min_length=4, max_length=128)
    source: MapSource
    idempotency_key: UUID


class RenameMapDraftInput(ContractModel):
    map_id: UUID
    expected_revision: str = Field(min_length=4, max_length=128)
    title: str = Field(min_length=1, max_length=MAX_LABEL_LENGTH)
    idempotency_key: UUID


class RemoveMapDraftItemInput(ContractModel):
    map_id: UUID
    expected_revision: str = Field(min_length=4, max_length=128)
    node_id: str = Field(min_length=4, max_length=128)
    idempotency_key: UUID


class PublishMapInput(ContractModel):
    map_id: UUID
    expected_revision: str = Field(min_length=4, max_length=128)
    idempotency_key: UUID


class ForkMapVersionInput(ContractModel):
    map_id: UUID
    version_number: int = Field(ge=1)
    title: str | None = Field(default=None, max_length=MAX_LABEL_LENGTH)
    idempotency_key: UUID


class DraftTarget(ContractModel):
    kind: Literal["draft"]
    revision: str = Field(min_length=4, max_length=128)


class VersionTarget(ContractModel):
    kind: Literal["version"]
    version_number: int = Field(ge=1)


ArtifactTarget = Annotated[
    DraftTarget | VersionTarget,
    Field(discriminator="kind"),
]


class CreateMapAnchorInput(ContractModel):
    map_id: UUID
    target: ArtifactTarget
    label: str = Field(min_length=1, max_length=MAX_LABEL_LENGTH)
    idempotency_key: UUID


class GetMapAnchorOverlayInput(ContractModel):
    map_id: UUID
    anchor_id: UUID
    target: ArtifactTarget


class SetDefaultMapAnchorInput(ContractModel):
    map_id: UUID
    anchor_id: UUID | None
    idempotency_key: UUID


class DeleteMapAnchorInput(ContractModel):
    map_id: UUID
    anchor_id: UUID
    idempotency_key: UUID


class ContractErrorBody(ContractModel):
    code: str
    message: str
    retryable: bool = False
    details: dict[str, Any] | None = None


class MapCapabilities(ContractModel):
    owned: int = Field(ge=0)
    limit: int | None = Field(ge=1)
    can_create: bool
    active_generation_reservation: bool


class AnchorCapabilities(ContractModel):
    limit_per_user_per_map: int = Field(ge=1)


class AccountCapabilitiesData(ContractModel):
    plan: Literal["free", "pro"]
    maps: MapCapabilities
    anchors: AnchorCapabilities


class SearchMapsData(ContractModel):
    maps: list[dict[str, Any]]
    next_cursor: str | None


class MapResultData(ContractModel):
    map: dict[str, Any]


class JobResultData(ContractModel):
    job: dict[str, Any]


class AnchorCreatedData(ContractModel):
    anchor: dict[str, Any]
    overlay: dict[str, Any]


class AnchorOverlayData(ContractModel):
    overlay: dict[str, Any]


class AnchorCollectionData(ContractModel):
    map_id: str
    default_anchor_id: str | None
    anchors: list[dict[str, Any]]


class AnchorDeletedData(AnchorCollectionData):
    deleted_anchor_id: str


class ContractSuccessEnvelope(ContractModel):
    contract_version: Literal[CONTRACT_VERSION]
    data: dict[str, Any]
    request_id: UUID


class ContractErrorEnvelope(ContractModel):
    contract_version: Literal[CONTRACT_VERSION]
    error: ContractErrorBody
    request_id: UUID


CONTRACT_OUTPUT_ADAPTER = TypeAdapter(ContractSuccessEnvelope | ContractErrorEnvelope)


class AgentContractError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        details: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.details = details


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    title: str
    description: str
    input_model: type[ContractModel]
    handler: Callable[[ContractModel, Any], dict[str, Any]]
    output_model: type[ContractModel]
    annotations: dict[str, bool]
    requires_confirmation: bool = False


def _tool_output_adapter(definition: ToolDefinition) -> TypeAdapter:
    success_model = create_model(
        f"{definition.input_model.__name__.removesuffix('Input')}SuccessEnvelope",
        __base__=ContractModel,
        contract_version=(Literal[CONTRACT_VERSION], CONTRACT_VERSION),
        data=(definition.output_model, ...),
        request_id=(UUID, ...),
    )
    return TypeAdapter(success_model | ContractErrorEnvelope)


def _authenticated(actor) -> bool:
    return bool(actor is not None and getattr(actor, "is_authenticated", False))


def _require_authentication(actor) -> None:
    if not _authenticated(actor):
        raise AgentContractError("AUTHENTICATION_REQUIRED", "Authentication is required.")


def draft_revision(concept_map: ConceptMap) -> str | None:
    if not concept_map.draft_updated_at:
        return None
    value = f"{concept_map.public_id}:{concept_map.draft_updated_at.isoformat()}"
    digest = salted_hmac("unconscious-network-agent-draft", value).hexdigest()[:40]
    return f"dr1_{digest}"


def _node_id(concept_map: ConceptMap, artifact_key: str, stored_id: str) -> str:
    value = f"{concept_map.public_id}:{artifact_key}:{stored_id}"
    digest = salted_hmac("unconscious-network-agent-node", value).hexdigest()[:40]
    return f"nd1_{digest}"


def _ensure_expected_revision(concept_map: ConceptMap, expected_revision: str) -> None:
    current_revision = draft_revision(concept_map)
    if not current_revision or current_revision != expected_revision:
        raise AgentContractError(
            "STALE_REVISION",
            "The draft changed. Reload it before applying this operation.",
            details={"current_revision": current_revision},
        )


def _ensure_no_active_generation(concept_map: ConceptMap) -> None:
    if MapGenerationJob.objects.filter(
        concept_map=concept_map,
        status__in=(MapGenerationJob.STATUS_QUEUED, MapGenerationJob.STATUS_RUNNING),
    ).exists():
        raise AgentContractError(
            "JOB_IN_PROGRESS",
            "This draft is already being regenerated.",
            retryable=True,
        )


def _get_map(map_id: UUID) -> ConceptMap:
    concept_map = (
        ConceptMap.objects.select_related(
            "owner",
            "owner__profile",
            "latest_published_version",
            "forked_from_version",
            "forked_from_version__concept_map",
        )
        .filter(public_id=map_id)
        .first()
    )
    if concept_map is None:
        raise AgentContractError("NOT_FOUND", "Map not found.")
    return concept_map


def _visible_map(map_id: UUID, actor) -> ConceptMap:
    concept_map = _get_map(map_id)
    is_owner = _authenticated(actor) and concept_map.owner_id == actor.id
    if not concept_map.latest_published_version_id and not is_owner:
        raise AgentContractError("NOT_FOUND", "Map not found.")
    return concept_map


def _owned_map(map_id: UUID, actor, *, for_update: bool = False) -> ConceptMap:
    _require_authentication(actor)
    queryset = ConceptMap.objects.select_related(
        "owner",
        "owner__profile",
        "latest_published_version",
        "forked_from_version",
        "forked_from_version__concept_map",
    )
    if for_update:
        queryset = queryset.select_for_update(of=("self",))
    concept_map = queryset.filter(public_id=map_id).first()
    if concept_map is None:
        raise AgentContractError("NOT_FOUND", "Map not found.")
    if concept_map.owner_id != actor.id:
        if concept_map.latest_published_version_id:
            raise AgentContractError("FORBIDDEN", "Only the map owner can modify this draft.")
        raise AgentContractError("NOT_FOUND", "Map not found.")
    return concept_map


def _owner_summary(concept_map: ConceptMap) -> dict[str, Any]:
    profile = getattr(concept_map.owner, "profile", None)
    handle = getattr(profile, "handle", None) or None
    display_name = getattr(profile, "display_name", "") or handle or "explorer"
    return {"handle": handle, "display_name": display_name}


def _fork_summary(concept_map: ConceptMap) -> dict[str, Any] | None:
    version = concept_map.forked_from_version
    if version is None:
        return None
    return {
        "map_id": str(version.concept_map.public_id),
        "version_number": version.version_number,
        "title": version.title,
    }


def _available_artifacts(concept_map: ConceptMap, actor) -> dict[str, Any]:
    is_owner = _authenticated(actor) and concept_map.owner_id == actor.id
    latest = concept_map.latest_published_version
    return {
        "draft": (
            {"revision": draft_revision(concept_map)}
            if is_owner and concept_map.draft_graph_json and concept_map.draft_updated_at
            else None
        ),
        "latest_published": (
            {"version_number": latest.version_number} if latest is not None else None
        ),
        "versions": list(
            concept_map.versions.order_by("version_number").values_list("version_number", flat=True)
        ),
    }


def _cluster_summaries(meta: dict[str, Any]) -> list[dict[str, Any]]:
    summaries = []
    for cluster in meta.get("clusters") or []:
        if not isinstance(cluster, dict):
            continue
        summaries.append(
            {
                key: cluster[key]
                for key in ("id", "label", "rationale", "size")
                if key in cluster
            }
        )
    return summaries


def _sanitize_value(value: Any) -> Any:
    blocked_exact = {
        "api_key",
        "context_text",
        "email",
        "embedding_vector",
        "internal_username",
        "username",
    }
    if isinstance(value, dict):
        sanitized = {}
        for key, item in value.items():
            lowered = str(key).casefold()
            if (
                lowered in blocked_exact
                or lowered.startswith("embedding_")
                or "access_token" in lowered
                or "secret" in lowered
            ):
                continue
            sanitized[key] = _sanitize_value(item)
        return sanitized
    if isinstance(value, list):
        return [_sanitize_value(item) for item in value]
    return value


def _remap_graph_ids(
    graph: dict[str, Any],
    concept_map: ConceptMap,
    artifact_key: str,
) -> dict[str, Any]:
    payload = _sanitize_value(base_graph_payload(deepcopy(graph)))
    node_map = {
        str(node.get("id")): _node_id(concept_map, artifact_key, str(node.get("id")))
        for node in payload.get("nodes") or []
    }
    for node in payload.get("nodes") or []:
        contract_id = node_map[str(node.get("id"))]
        node["id"] = contract_id
        node["node_id"] = contract_id
    for collection_name in ("edges", "distances"):
        for record in payload.get(collection_name) or []:
            for key in ("source", "target"):
                stored_id = str(record.get(key))
                if stored_id in node_map:
                    record[key] = node_map[stored_id]

    meta = payload.get("meta") or {}
    cluster_collections = [meta.get("clusters") or []]
    cluster_collections.extend(
        variant.get("clusters") or []
        for variant in meta.get("cluster_variants") or []
        if isinstance(variant, dict)
    )
    for clusters in cluster_collections:
        for cluster in clusters:
            if not isinstance(cluster, dict):
                continue
            if isinstance(cluster.get("member_ids"), list):
                cluster["member_ids"] = [
                    node_map.get(str(member_id), str(member_id))
                    for member_id in cluster["member_ids"]
                ]
    return payload


def _artifact_context(
    concept_map: ConceptMap,
    actor,
    *,
    artifact: str,
    version_number: int | None = None,
) -> dict[str, Any]:
    is_owner = _authenticated(actor) and concept_map.owner_id == actor.id
    if artifact == "draft":
        if not is_owner or not concept_map.draft_graph_json or not concept_map.draft_updated_at:
            raise AgentContractError("NOT_FOUND", "Map draft not found.")
        revision = draft_revision(concept_map)
        graph = strict_graph_json_payload(
            concept_map.draft_graph_json,
            concept_map.draft_node_records,
            include_descriptions=True,
        )
        return {
            "kind": "draft",
            "title": concept_map.draft_title,
            "brief": concept_map.draft_brief,
            "revision": revision,
            "version_number": None,
            "published_at": None,
            "updated_at": concept_map.draft_updated_at,
            "graph": base_graph_payload(graph),
            "artifact_key": f"draft:{revision}",
            "visibility": "private",
        }

    if artifact == "latest_published":
        version = concept_map.latest_published_version
    else:
        version = concept_map.versions.filter(version_number=version_number).first()
    if version is None:
        raise AgentContractError("NOT_FOUND", "Published map version not found.")
    return {
        "kind": "version",
        "title": version.title,
        "brief": "",
        "revision": None,
        "version_number": version.version_number,
        "published_at": version.published_at,
        "updated_at": version.published_at,
        "graph": base_graph_json_for_version(version),
        "artifact_key": f"version:{version.version_number}",
        "visibility": "public",
    }


def _map_summary(
    concept_map: ConceptMap,
    actor,
    context: dict[str, Any],
    *,
    include_graph: bool = False,
) -> dict[str, Any]:
    graph = context["graph"]
    meta = graph.get("meta") or {}
    anchors = anchor_collection_payload(concept_map, actor)
    current_default = default_anchor(concept_map)
    is_owner = _authenticated(actor) and concept_map.owner_id == actor.id
    artifact = {
        "kind": context["kind"],
        "revision": context["revision"],
        "version_number": context["version_number"],
        "visibility": context["visibility"],
    }
    summary = {
        "map_id": str(concept_map.public_id),
        "title": context["title"],
        "owner": _owner_summary(concept_map),
        "artifact": {key: value for key, value in artifact.items() if value is not None},
        "available_artifacts": _available_artifacts(concept_map, actor),
        "stats": {
            "node_count": int(meta.get("node_count") or len(graph.get("nodes") or [])),
            "edge_count": int(meta.get("edge_count") or len(graph.get("edges") or [])),
            "distance_count": int(meta.get("distance_count") or len(graph.get("distances") or [])),
            "map_mode": meta.get("map_mode") or "single_set",
            "relationship_mode": meta.get("relationship_mode") or "clustered",
            "available_cluster_counts": [
                variant.get("cluster_count")
                for variant in meta.get("cluster_variants") or []
                if isinstance(variant, dict) and isinstance(variant.get("cluster_count"), int)
            ],
        },
        "clusters": _cluster_summaries(meta),
        "anchors": anchors["anchors"],
        "default_anchor_id": str(current_default.id) if current_default else None,
        "forked_from": _fork_summary(concept_map),
        "web_url": reverse("maps:detail", args=[concept_map.public_id]),
        "updated_at": context["updated_at"].isoformat() if context["updated_at"] else None,
    }
    if context["published_at"]:
        summary["published_at"] = context["published_at"].isoformat()
    if context["kind"] == "draft" and is_owner:
        summary["brief"] = context["brief"]
        summary["has_unpublished_changes"] = concept_map.has_unpublished_changes
    if include_graph:
        summary["graph"] = _remap_graph_ids(
            graph,
            concept_map,
            context["artifact_key"],
        )
    return summary


def _search_context(concept_map: ConceptMap, actor, preferred_state: str) -> dict[str, Any]:
    is_owner = _authenticated(actor) and concept_map.owner_id == actor.id
    if preferred_state != "published" and is_owner and concept_map.draft_graph_json:
        return _artifact_context(concept_map, actor, artifact="draft")
    return _artifact_context(concept_map, actor, artifact="latest_published")


def _search_maps(payload: SearchMapsInput, actor) -> dict[str, Any]:
    if payload.scope in {"mine", "all"} and not _authenticated(actor):
        if payload.scope == "mine":
            _require_authentication(actor)
    public_q = Q(latest_published_version__isnull=False)
    mine_q = Q(pk__in=[])
    if _authenticated(actor):
        mine_q = Q(owner_id=actor.id)

    if payload.scope == "public":
        visibility_q = public_q
    elif payload.scope == "mine":
        visibility_q = mine_q
    else:
        visibility_q = public_q | mine_q

    if payload.state == "published":
        state_q = public_q
    elif payload.state == "draft":
        state_q = mine_q & Q(draft_graph_json__isnull=False)
    else:
        state_q = public_q | (mine_q & Q(draft_graph_json__isnull=False))

    queryset = ConceptMap.objects.select_related(
        "owner",
        "owner__profile",
        "latest_published_version",
        "forked_from_version",
        "forked_from_version__concept_map",
    ).filter(visibility_q & state_q)

    if payload.owner_handle:
        queryset = queryset.filter(owner__profile__handle__iexact=payload.owner_handle)

    if payload.query:
        public_match = Q(latest_published_version__title__icontains=payload.query) | Q(
            latest_published_version__nodes__label__icontains=payload.query
        ) | Q(owner__profile__handle__icontains=payload.query)
        private_match = mine_q & (
            Q(draft_title__icontains=payload.query)
            | Q(draft_brief__icontains=payload.query)
            | Q(draft_raw_input__icontains=payload.query)
        )
        queryset = queryset.filter(public_match | private_match)

    queryset = queryset.order_by("-updated_at", "-pk").distinct()
    offset = 0
    if payload.cursor:
        try:
            cursor_data = signing.loads(
                payload.cursor,
                salt="unconscious-network-agent-search",
                max_age=86400,
            )
            offset = int(cursor_data["offset"])
            if offset < 0:
                raise ValueError
        except (signing.BadSignature, KeyError, TypeError, ValueError):
            raise AgentContractError("VALIDATION_ERROR", "The search cursor is invalid or expired.")

    page = list(queryset[offset : offset + payload.limit + 1])
    has_more = len(page) > payload.limit
    page = page[: payload.limit]
    results = [
        _map_summary(
            concept_map,
            actor,
            _search_context(concept_map, actor, payload.state),
        )
        for concept_map in page
    ]
    next_cursor = None
    if has_more:
        next_cursor = signing.dumps(
            {"offset": offset + payload.limit},
            salt="unconscious-network-agent-search",
            compress=True,
        )
    return {"maps": results, "next_cursor": next_cursor}


def _get_account_capabilities(
    payload: GetAccountCapabilitiesInput,
    actor,
) -> dict[str, Any]:
    _require_authentication(actor)
    snapshot = entitlement_snapshot(actor)
    is_pro = bool(snapshot["is_pro"])
    return {
        "plan": "pro" if is_pro else "free",
        "maps": {
            "owned": snapshot["map_count"],
            "limit": None if is_pro else snapshot["map_limit"],
            "can_create": snapshot["can_create_map"],
            "active_generation_reservation": snapshot["has_active_reservation"],
        },
        "anchors": {
            "limit_per_user_per_map": MAX_ANCHORS_PER_USER,
        },
    }


def _get_map_tool(payload: GetMapInput, actor) -> dict[str, Any]:
    concept_map = _visible_map(payload.map_id, actor)
    context = _artifact_context(
        concept_map,
        actor,
        artifact=payload.artifact,
        version_number=payload.version_number,
    )
    return {"map": _map_summary(concept_map, actor, context, include_graph=payload.detail == "graph")}


def _job_data(job: MapGenerationJob, actor) -> dict[str, Any]:
    data = {
        "job_id": str(job.id),
        "operation": job.operation,
        "status": job.status,
        "progress": job.progress,
        "message": job.message,
        "poll_after_ms": 1500 if job.status in {job.STATUS_QUEUED, job.STATUS_RUNNING} else None,
        "created_at": job.created_at.isoformat(),
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "finished_at": job.finished_at.isoformat() if job.finished_at else None,
        "result": None,
        "error": None,
    }
    if job.status == job.STATUS_SUCCEEDED and job.concept_map_id:
        concept_map = ConceptMap.objects.select_related(
            "owner", "owner__profile", "latest_published_version"
        ).get(pk=job.concept_map_id)
        data["result"] = {
            "map_id": str(concept_map.public_id),
            "draft_revision": draft_revision(concept_map),
            "web_url": reverse("maps:detail", args=[concept_map.public_id]),
        }
    if job.status == job.STATUS_FAILED:
        data["error"] = {
            "code": job.error_code or "INTERNAL_ERROR",
            "message": job.error or "The map could not be generated.",
        }
    return data


def _get_map_generation_job(payload: GetMapGenerationJobInput, actor) -> dict[str, Any]:
    _require_authentication(actor)
    job = MapGenerationJob.objects.select_related("concept_map").filter(id=payload.job_id).first()
    if job is None or job.owner_id != actor.id:
        raise AgentContractError("NOT_FOUND", "Generation job not found.")
    return {"job": _job_data(job, actor)}


def _request_hash(payload: ContractModel) -> str:
    data = payload.model_dump(mode="json")
    data.pop("idempotency_key", None)
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _idempotent_mutation(
    actor,
    tool_name: str,
    payload: ContractModel,
    operation: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    _require_authentication(actor)
    key = payload.idempotency_key
    request_hash = _request_hash(payload)
    cutoff = timezone.now() - IDEMPOTENCY_TTL

    AgentMutationReceipt.objects.filter(owner=actor, created_at__lt=cutoff).delete()

    receipt = AgentMutationReceipt.objects.filter(
        owner=actor,
        tool_name=tool_name,
        idempotency_key=key,
    ).first()
    if receipt:
        if receipt.request_hash != request_hash:
            raise AgentContractError(
                "IDEMPOTENCY_CONFLICT",
                "This idempotency key was already used with different input.",
            )
        if receipt.state == AgentMutationReceipt.STATE_COMPLETE:
            return deepcopy(receipt.response_data)
        raise AgentContractError(
            "JOB_IN_PROGRESS",
            "An identical mutation is already being processed.",
            retryable=True,
        )

    try:
        with transaction.atomic():
            receipt = AgentMutationReceipt.objects.create(
                owner=actor,
                tool_name=tool_name,
                idempotency_key=key,
                request_hash=request_hash,
            )
    except IntegrityError:
        receipt = AgentMutationReceipt.objects.get(
            owner=actor,
            tool_name=tool_name,
            idempotency_key=key,
        )
        if receipt.request_hash != request_hash:
            raise AgentContractError(
                "IDEMPOTENCY_CONFLICT",
                "This idempotency key was already used with different input.",
            )
        if receipt.state == AgentMutationReceipt.STATE_COMPLETE:
            return deepcopy(receipt.response_data)
        raise AgentContractError(
            "JOB_IN_PROGRESS",
            "An identical mutation is already being processed.",
            retryable=True,
        )

    try:
        response = operation()
    except Exception:
        AgentMutationReceipt.objects.filter(pk=receipt.pk, state="pending").delete()
        raise
    receipt.state = AgentMutationReceipt.STATE_COMPLETE
    receipt.response_data = response
    receipt.completed_at = timezone.now()
    receipt.save(update_fields=["state", "response_data", "completed_at"])
    return response


def _queue_agent_job(
    *,
    owner,
    operation: str,
    source: MapSource,
    concept_map: ConceptMap | None = None,
    expected_revision: str = "",
) -> MapGenerationJob:
    reservation = None
    if operation == MapGenerationJob.OPERATION_CREATE:
        reservation = reserve_map_creation(owner)
    job = None
    try:
        job = MapGenerationJob.objects.create(
            owner=owner,
            concept_map=concept_map,
            operation=operation,
            input_payload={
                "agent_source": source.model_dump(mode="json"),
                **({"expected_revision": expected_revision} if expected_revision else {}),
            },
        )
        attach_reservation_to_job(reservation, job)
        from .jobs import enqueue_map_generation_job

        enqueue_map_generation_job(job.id)
    except Exception:
        if job is not None:
            job.delete()
        release_map_creation(reservation)
        raise
    return job


def _create_map(payload: CreateMapInput, actor) -> dict[str, Any]:
    def operation():
        if isinstance(payload.source, BriefSource):
            validate_map_brief(payload.source.text)
        job = _queue_agent_job(
            owner=actor,
            operation=MapGenerationJob.OPERATION_CREATE,
            source=payload.source,
        )
        return {"job": _job_data(job, actor)}

    return _idempotent_mutation(actor, "create_map", payload, operation)


def _replace_map_draft(payload: ReplaceMapDraftInput, actor) -> dict[str, Any]:
    def operation():
        concept_map = _owned_map(payload.map_id, actor)
        _ensure_expected_revision(concept_map, payload.expected_revision)
        if isinstance(payload.source, BriefSource):
            validate_map_brief(payload.source.text)
        _ensure_no_active_generation(concept_map)
        job = _queue_agent_job(
            owner=actor,
            operation=MapGenerationJob.OPERATION_UPDATE,
            source=payload.source,
            concept_map=concept_map,
            expected_revision=payload.expected_revision,
        )
        return {"job": _job_data(job, actor)}

    return _idempotent_mutation(actor, "replace_map_draft", payload, operation)


def _rename_map_draft(payload: RenameMapDraftInput, actor) -> dict[str, Any]:
    def operation():
        with transaction.atomic():
            concept_map = _owned_map(payload.map_id, actor, for_update=True)
            _ensure_expected_revision(concept_map, payload.expected_revision)
            _ensure_no_active_generation(concept_map)
            concept_map = update_map_draft_title(concept_map, title=payload.title)
        context = _artifact_context(concept_map, actor, artifact="draft")
        return {"map": _map_summary(concept_map, actor, context)}

    return _idempotent_mutation(actor, "rename_map_draft", payload, operation)


def _remove_map_draft_item(payload: RemoveMapDraftItemInput, actor) -> dict[str, Any]:
    def operation():
        with transaction.atomic():
            concept_map = _owned_map(payload.map_id, actor, for_update=True)
            _ensure_expected_revision(concept_map, payload.expected_revision)
            _ensure_no_active_generation(concept_map)
            matching_index = None
            artifact_key = f"draft:{payload.expected_revision}"
            for index, record in enumerate(concept_map.draft_node_records or []):
                stored_id = str(record.get("index", index)) if isinstance(record, dict) else str(index)
                if _node_id(concept_map, artifact_key, stored_id) == payload.node_id:
                    matching_index = index
                    break
            if matching_index is None:
                raise AgentContractError("NOT_FOUND", "Draft item not found.")
            concept_map = remove_map_draft_element(concept_map, element_index=matching_index)
        context = _artifact_context(concept_map, actor, artifact="draft")
        return {"map": _map_summary(concept_map, actor, context, include_graph=True)}

    return _idempotent_mutation(actor, "remove_map_draft_item", payload, operation)


def _publish_map(payload: PublishMapInput, actor) -> dict[str, Any]:
    def operation():
        with transaction.atomic():
            concept_map = _owned_map(payload.map_id, actor, for_update=True)
            _ensure_expected_revision(concept_map, payload.expected_revision)
            _ensure_no_active_generation(concept_map)
            if not concept_map.has_unpublished_changes:
                raise AgentContractError("NO_CHANGES", "There are no unpublished draft changes.")
            version = publish_map(concept_map)
        concept_map.refresh_from_db()
        context = _artifact_context(
            concept_map,
            actor,
            artifact="version",
            version_number=version.version_number,
        )
        return {"map": _map_summary(concept_map, actor, context)}

    return _idempotent_mutation(actor, "publish_map", payload, operation)


def _fork_map_version(payload: ForkMapVersionInput, actor) -> dict[str, Any]:
    def operation():
        concept_map = _visible_map(payload.map_id, actor)
        version = concept_map.versions.filter(version_number=payload.version_number).first()
        if version is None:
            raise AgentContractError("NOT_FOUND", "Published map version not found.")
        forked = create_with_entitlement(actor, lambda: fork_version(version, actor))
        if payload.title is not None:
            forked = update_map_draft_title(forked, title=payload.title)
        context = _artifact_context(forked, actor, artifact="draft")
        return {"map": _map_summary(forked, actor, context)}

    return _idempotent_mutation(actor, "fork_map_version", payload, operation)


def _target_arguments(concept_map: ConceptMap, actor, target: ArtifactTarget) -> tuple[str, int | None, str]:
    if isinstance(target, DraftTarget):
        if not _authenticated(actor) or concept_map.owner_id != actor.id:
            raise AgentContractError("NOT_FOUND", "Map draft not found.")
        _ensure_expected_revision(concept_map, target.revision)
        return "draft", None, f"draft:{target.revision}"
    return "version", target.version_number, f"version:{target.version_number}"


def _contract_overlay(
    concept_map: ConceptMap,
    actor,
    anchor: MapAnchor,
    evaluation,
    artifact_key: str,
) -> dict[str, Any]:
    payload = evaluation_payload(anchor, evaluation, actor)
    payload.pop("artifact_key", None)
    for node in payload.get("nodes") or []:
        node["id"] = _node_id(concept_map, artifact_key, str(node["id"]))
        node["node_id"] = node["id"]
    payload["artifact"] = (
        {"kind": "draft", "revision": artifact_key.removeprefix("draft:")}
        if artifact_key.startswith("draft:")
        else {"kind": "version", "version_number": int(artifact_key.removeprefix("version:"))}
    )
    return _sanitize_value(payload)


def _create_map_anchor(payload: CreateMapAnchorInput, actor) -> dict[str, Any]:
    def operation():
        _require_authentication(actor)
        concept_map = _visible_map(payload.map_id, actor)
        target, version_number, artifact_key = _target_arguments(concept_map, actor, payload.target)
        anchor, evaluation = create_anchor(
            concept_map,
            actor,
            label=payload.label,
            target=target,
            version_number=version_number,
        )
        return {
            "anchor": anchor_payload(anchor, actor),
            "overlay": _contract_overlay(
                concept_map,
                actor,
                anchor,
                evaluation,
                artifact_key,
            ),
        }

    return _idempotent_mutation(actor, "create_map_anchor", payload, operation)


def _get_map_anchor_overlay(payload: GetMapAnchorOverlayInput, actor) -> dict[str, Any]:
    concept_map = _visible_map(payload.map_id, actor)
    target, version_number, artifact_key = _target_arguments(concept_map, actor, payload.target)
    try:
        anchor = accessible_anchor_or_error(concept_map, payload.anchor_id, actor)
    except AnchorPermissionError:
        raise AgentContractError("NOT_FOUND", "Anchor not found.")
    evaluation = resolve_evaluation(
        anchor,
        target=target,
        version_number=version_number,
        user=actor,
    )
    return {
        "overlay": _contract_overlay(
            concept_map,
            actor,
            anchor,
            evaluation,
            artifact_key,
        )
    }


def _set_default_map_anchor(payload: SetDefaultMapAnchorInput, actor) -> dict[str, Any]:
    def operation():
        with transaction.atomic():
            concept_map = _owned_map(payload.map_id, actor, for_update=True)
            if payload.anchor_id is None:
                MapAnchor.objects.filter(concept_map=concept_map, is_default=True).update(
                    is_default=False,
                    updated_at=timezone.now(),
                )
            else:
                anchor = concept_map.anchors.filter(pk=payload.anchor_id).first()
                if anchor is None:
                    raise AgentContractError("NOT_FOUND", "Anchor not found.")
                try:
                    set_default_anchor(anchor, actor, True)
                except AnchorPermissionError as exc:
                    raise AgentContractError("FORBIDDEN", str(exc))
        collection = anchor_collection_payload(concept_map, actor)
        return {
            "map_id": str(concept_map.public_id),
            "default_anchor_id": collection["active_anchor_id"],
            "anchors": collection["anchors"],
        }

    return _idempotent_mutation(actor, "set_default_map_anchor", payload, operation)


def _delete_map_anchor(payload: DeleteMapAnchorInput, actor) -> dict[str, Any]:
    def operation():
        _require_authentication(actor)
        concept_map = _visible_map(payload.map_id, actor)
        try:
            anchor = accessible_anchor_or_error(concept_map, payload.anchor_id, actor)
        except AnchorPermissionError:
            raise AgentContractError("NOT_FOUND", "Anchor not found.")
        try:
            delete_anchor(anchor, actor)
        except AnchorPermissionError as exc:
            raise AgentContractError("FORBIDDEN", str(exc))
        collection = anchor_collection_payload(concept_map, actor)
        return {
            "map_id": str(concept_map.public_id),
            "deleted_anchor_id": str(payload.anchor_id),
            "default_anchor_id": collection["active_anchor_id"],
            "anchors": collection["anchors"],
        }

    return _idempotent_mutation(actor, "delete_map_anchor", payload, operation)


TOOLS: dict[str, ToolDefinition] = {
    definition.name: definition
    for definition in (
        ToolDefinition(
            "get_account_capabilities",
            "Get account capabilities",
            "Inspect the authenticated user's current Free or Pro map and anchor limits before planning work. This is a point-in-time snapshot; create_map and fork_map_version atomically recheck the shared map quota when called.",
            GetAccountCapabilitiesInput,
            _get_account_capabilities,
            AccountCapabilitiesData,
            {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
        ),
        ToolDefinition(
            "search_maps",
            "Search maps",
            "Find public maps and, when authenticated, the user's private drafts using lexical filters.",
            SearchMapsInput,
            _search_maps,
            SearchMapsData,
            {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
        ),
        ToolDefinition(
            "get_map",
            "Get a map",
            "Inspect a specific draft or immutable published map, with an optional complete base graph.",
            GetMapInput,
            _get_map_tool,
            MapResultData,
            {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
        ),
        ToolDefinition(
            "get_map_generation_job",
            "Get map generation status",
            "Check progress or the final result of the authenticated user's map generation job.",
            GetMapGenerationJobInput,
            _get_map_generation_job,
            JobResultData,
            {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
        ),
        ToolDefinition(
            "create_map",
            "Create a map",
            "Start an asynchronous private map draft from a brief, concept list, or set comparison.",
            CreateMapInput,
            _create_map,
            JobResultData,
            {"readOnlyHint": False, "destructiveHint": False, "openWorldHint": False},
        ),
        ToolDefinition(
            "replace_map_draft",
            "Replace a map draft",
            "Asynchronously replace the owner's current private draft using an exact draft revision.",
            ReplaceMapDraftInput,
            _replace_map_draft,
            JobResultData,
            {"readOnlyHint": False, "destructiveHint": True, "openWorldHint": False},
        ),
        ToolDefinition(
            "rename_map_draft",
            "Rename a map draft",
            "Change only the title of the owner's current private draft.",
            RenameMapDraftInput,
            _rename_map_draft,
            MapResultData,
            {"readOnlyHint": False, "destructiveHint": False, "openWorldHint": False},
        ),
        ToolDefinition(
            "remove_map_draft_item",
            "Remove a draft item",
            "Permanently remove one item from the exact private draft revision and recalculate its geometry.",
            RemoveMapDraftItemInput,
            _remove_map_draft_item,
            MapResultData,
            {"readOnlyHint": False, "destructiveHint": True, "openWorldHint": False},
            requires_confirmation=True,
        ),
        ToolDefinition(
            "publish_map",
            "Publish a map",
            "Create a new immutable public version from the owner's exact private draft revision.",
            PublishMapInput,
            _publish_map,
            MapResultData,
            {"readOnlyHint": False, "destructiveHint": True, "openWorldHint": True},
            requires_confirmation=True,
        ),
        ToolDefinition(
            "fork_map_version",
            "Fork a map version",
            "Copy an immutable public map version into a new attributed private draft.",
            ForkMapVersionInput,
            _fork_map_version,
            MapResultData,
            {"readOnlyHint": False, "destructiveHint": False, "openWorldHint": False},
        ),
        ToolDefinition(
            "create_map_anchor",
            "Create an anchor lens",
            "Create and evaluate a map anchor; owner anchors are public and viewer anchors are private.",
            CreateMapAnchorInput,
            _create_map_anchor,
            AnchorCreatedData,
            {"readOnlyHint": False, "destructiveHint": False, "openWorldHint": True},
        ),
        ToolDefinition(
            "get_map_anchor_overlay",
            "Get an anchor overlay",
            "Evaluate a visible anchor against a specific draft revision or immutable version without changing geometry.",
            GetMapAnchorOverlayInput,
            _get_map_anchor_overlay,
            AnchorOverlayData,
            {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
        ),
        ToolDefinition(
            "set_default_map_anchor",
            "Set the default anchor",
            "Choose or clear the public default anchor on a map owned by the authenticated user.",
            SetDefaultMapAnchorInput,
            _set_default_map_anchor,
            AnchorCollectionData,
            {"readOnlyHint": False, "destructiveHint": False, "openWorldHint": True},
        ),
        ToolDefinition(
            "delete_map_anchor",
            "Delete an anchor",
            "Permanently delete an anchor created by the authenticated user and its cached evaluations.",
            DeleteMapAnchorInput,
            _delete_map_anchor,
            AnchorDeletedData,
            {"readOnlyHint": False, "destructiveHint": True, "openWorldHint": True},
            requires_confirmation=True,
        ),
    )
}


def get_tool_manifest() -> dict[str, Any]:
    return {
        "contract_version": CONTRACT_VERSION,
        "tools": [
            {
                "name": definition.name,
                "title": definition.title,
                "description": definition.description,
                "inputSchema": definition.input_model.model_json_schema(),
                "outputSchema": _tool_output_adapter(definition).json_schema(),
                "annotations": definition.annotations,
                "requiresConfirmation": definition.requires_confirmation,
            }
            for definition in TOOLS.values()
        ],
    }


def _error_envelope(request_id: UUID, error: AgentContractError) -> dict[str, Any]:
    envelope = ContractErrorEnvelope(
        contract_version=CONTRACT_VERSION,
        request_id=request_id,
        error=ContractErrorBody(
            code=error.code,
            message=error.message,
            retryable=error.retryable,
            details=error.details,
        ),
    )
    return envelope.model_dump(mode="json", exclude_none=True)


def invoke_tool(name: str, arguments: dict[str, Any], *, actor=None) -> dict[str, Any]:
    request_id = uuid4()
    definition = TOOLS.get(name)
    if definition is None:
        return _error_envelope(
            request_id,
            AgentContractError("NOT_FOUND", f"Unknown agent tool: {name}."),
        )
    try:
        payload = definition.input_model.model_validate(arguments)
        data = definition.output_model.model_validate(
            definition.handler(payload, actor)
        ).model_dump(mode="json")
        envelope = ContractSuccessEnvelope(
            contract_version=CONTRACT_VERSION,
            request_id=request_id,
            data=data,
        )
        result = envelope.model_dump(mode="json", exclude_none=True)
        CONTRACT_OUTPUT_ADAPTER.validate_python(result)
        return result
    except ValidationError as exc:
        details = {
            "issues": [
                {"location": list(issue["loc"]), "message": issue["msg"], "type": issue["type"]}
                for issue in exc.errors(include_input=False, include_url=False)
            ]
        }
        return _error_envelope(
            request_id,
            AgentContractError("VALIDATION_ERROR", "Tool input is invalid.", details=details),
        )
    except AgentContractError as exc:
        return _error_envelope(request_id, exc)
    except ProRequiredError as exc:
        return _error_envelope(
            request_id,
            AgentContractError(
                "UPGRADE_REQUIRED",
                str(exc),
                details={"upgrade_url": reverse("pro")},
            ),
        )
    except AnchorLimitError as exc:
        return _error_envelope(
            request_id,
            AgentContractError("LIMIT_EXCEEDED", str(exc)),
        )
    except AnchorConflictError as exc:
        return _error_envelope(
            request_id,
            AgentContractError("VALIDATION_ERROR", str(exc)),
        )
    except AnchorPermissionError as exc:
        return _error_envelope(
            request_id,
            AgentContractError("FORBIDDEN", str(exc)),
        )
    except GraphInputError as exc:
        return _error_envelope(
            request_id,
            AgentContractError("VALIDATION_ERROR", str(exc)),
        )
    except OpenAISetupError as exc:
        return _error_envelope(
            request_id,
            AgentContractError("PROVIDER_UNAVAILABLE", str(exc), retryable=True),
        )
    except (openai.RateLimitError, cohere.TooManyRequestsError):
        return _error_envelope(
            request_id,
            AgentContractError(
                "RATE_LIMITED",
                "The AI provider is rate limited. Please try again shortly.",
                retryable=True,
            ),
        )
    except (
        openai.APIConnectionError,
        openai.APITimeoutError,
        cohere.GatewayTimeoutError,
        cohere.InternalServerError,
        cohere.ServiceUnavailableError,
    ):
        return _error_envelope(
            request_id,
            AgentContractError(
                "PROVIDER_UNAVAILABLE",
                "The AI provider is temporarily unavailable.",
                retryable=True,
            ),
        )
    except Exception:
        logger.exception("Agent contract tool %s failed unexpectedly", name)
        return _error_envelope(
            request_id,
            AgentContractError(
                "INTERNAL_ERROR",
                "The operation could not be completed. Please try again.",
                retryable=True,
            ),
        )
