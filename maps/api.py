from uuid import UUID

from django.shortcuts import get_object_or_404
from django.urls import reverse
from ninja import NinjaAPI, Schema
from ninja.errors import HttpError
from pydantic import Field

from .entitlements import (
    ProRequiredError,
    attach_reservation_to_job,
    create_with_entitlement,
    release_map_creation,
    reserve_map_creation,
)
from .jobs import enqueue_map_generation_job
from .anchors import (
    AnchorConflictError,
    AnchorLimitError,
    AnchorPermissionError,
    accessible_anchor_or_error,
    accessible_anchors,
    anchor_collection_payload,
    anchor_payload,
    create_anchor,
    delete_anchor,
    evaluation_payload,
    resolve_evaluation,
    set_default_anchor,
)
from .models import ConceptMap, ConceptMapVersion, MapGenerationJob
from .services import (
    DEFAULT_RELATIONSHIP_MODE,
    GraphInputError,
    OpenAISetupError,
    create_map_draft,
    create_map_draft_from_seed,
    draft_payload,
    fork_version,
    latest_published_versions,
    map_payload,
    normalize_relationship_mode,
    parse_concepts,
    publish_map,
    remove_map_draft_element,
    update_map_draft,
    update_map_draft_title,
    update_map_draft_from_seed,
    update_map_draft_from_terms,
    validate_map_brief,
    version_payload,
)


class MapSetIn(Schema):
    label: str = ""
    items: str = ""


class MapDraftIn(Schema):
    seed: str = ""
    title: str = ""
    concepts: str = ""
    anchor: str | None = None
    expand: bool = False
    relationship_mode: str = DEFAULT_RELATIONSHIP_MODE
    sets: list[MapSetIn] = Field(default_factory=list)


class DraftItemsIn(Schema):
    items: str = ""
    anchor: str | None = None
    expand: bool = False
    sets: list[MapSetIn] = Field(default_factory=list)


class DraftTitleIn(Schema):
    title: str


class MapGenerationIn(Schema):
    seed: str = ""
    anchor: str | None = None


class DraftGenerationIn(Schema):
    items: str = ""
    brief: str = ""
    anchor: str | None = None
    expand: bool = False


class AnchorCreateIn(Schema):
    label: str
    target: str = "version"
    version: int | None = None


class AnchorUpdateIn(Schema):
    is_default: bool


api = NinjaAPI(title="Unconscious Network Atlas API")


def _require_auth(request):
    if not request.user.is_authenticated:
        raise HttpError(401, "Authentication required.")


def _owned_map_or_403(public_id: UUID, user):
    concept_map = get_object_or_404(
        ConceptMap.objects.select_related("owner", "latest_published_version"),
        public_id=public_id,
    )
    if concept_map.owner_id != user.id:
        raise HttpError(403, "Only the owner can modify this map.")
    return concept_map


def _handle_generation_error(exc):
    if isinstance(exc, OpenAISetupError):
        raise HttpError(503, str(exc))
    if isinstance(exc, GraphInputError):
        raise HttpError(400, str(exc))
    raise exc


def _handle_anchor_error(exc):
    if isinstance(exc, AnchorPermissionError):
        raise HttpError(403, str(exc))
    if isinstance(exc, (AnchorConflictError, AnchorLimitError)):
        raise HttpError(409, str(exc))
    _handle_generation_error(exc)


def _pro_required_response(request, exc):
    return api.create_response(
        request,
        {
            "code": "pro_required",
            "detail": str(exc),
            "upgrade_url": reverse("pro"),
        },
        status=402,
    )


def _draft_relationship_mode(concept_map: ConceptMap, requested_mode: str | None = None) -> str:
    return normalize_relationship_mode(
        requested_mode or concept_map.draft_model_metadata.get("relationship_mode")
    )


def _set_entries(sets: list[MapSetIn]) -> list[dict[str, str]]:
    return [{"label": item.label, "items": item.items} for item in sets or []]


def _items_from_set_entries(sets: list[MapSetIn]) -> str:
    return "\n".join(item.items for item in sets or [] if item.items.strip())


def _has_set_entries(sets: list[MapSetIn]) -> bool:
    return any((item.label or item.items).strip() for item in sets or [])


def _job_payload(job: MapGenerationJob, request_user) -> dict:
    payload = {
        "id": str(job.id),
        "operation": job.operation,
        "status": job.status,
        "progress": job.progress,
        "message": job.message,
        "error_code": job.error_code,
        "error": job.error,
        "status_url": f"/api/map-generation-jobs/{job.id}/",
        "redirect_url": "",
        "result": None,
    }
    if job.status == MapGenerationJob.STATUS_SUCCEEDED and job.concept_map_id:
        payload["redirect_url"] = reverse("maps:detail", args=[job.concept_map.public_id])
        payload["result"] = draft_payload(job.concept_map, request_user)
    return payload


@api.post("/map-generation-jobs/")
def start_map_generation(request, payload: MapGenerationIn):
    _require_auth(request)
    try:
        seed = validate_map_brief(payload.seed)
    except GraphInputError as exc:
        raise HttpError(400, str(exc))
    try:
        reservation = reserve_map_creation(request.user)
    except ProRequiredError as exc:
        return _pro_required_response(request, exc)
    job = None
    try:
        job = MapGenerationJob.objects.create(
            owner=request.user,
            operation=MapGenerationJob.OPERATION_CREATE,
            input_payload={
                "seed": seed,
                **({"anchor": payload.anchor} if payload.anchor is not None else {}),
            },
        )
        attach_reservation_to_job(reservation, job)
        enqueue_map_generation_job(job.id)
    except Exception:
        if job is not None:
            job.delete()
        release_map_creation(reservation)
        raise
    return api.create_response(request, _job_payload(job, request.user), status=202)


@api.post("/maps/{public_id}/draft/generation-jobs/")
def start_draft_generation(request, public_id: UUID, payload: DraftGenerationIn):
    _require_auth(request)
    concept_map = _owned_map_or_403(public_id, request.user)
    brief = payload.brief.strip()
    if brief and payload.items.strip():
        raise HttpError(400, "Send either a map brief or an item list, not both.")
    try:
        if brief:
            brief = validate_map_brief(brief)
        else:
            parse_concepts(payload.items)
    except GraphInputError as exc:
        raise HttpError(400, str(exc))
    if MapGenerationJob.objects.filter(
        concept_map=concept_map,
        status__in=(MapGenerationJob.STATUS_QUEUED, MapGenerationJob.STATUS_RUNNING),
    ).exists():
        raise HttpError(409, "This draft is already being regenerated.")
    job = MapGenerationJob.objects.create(
        owner=request.user,
        concept_map=concept_map,
        operation=MapGenerationJob.OPERATION_UPDATE,
        input_payload={
            **({"brief": brief} if brief else {"items": payload.items, "expand": payload.expand}),
            **({"anchor": payload.anchor} if payload.anchor is not None else {}),
        },
    )
    enqueue_map_generation_job(job.id)
    return api.create_response(request, _job_payload(job, request.user), status=202)


@api.get("/map-generation-jobs/{job_id}/")
def get_map_generation_job(request, job_id: UUID):
    _require_auth(request)
    job = get_object_or_404(
        MapGenerationJob.objects.select_related("concept_map", "concept_map__owner"),
        id=job_id,
    )
    if job.owner_id != request.user.id:
        raise HttpError(403, "Only the owner can view this generation job.")
    return _job_payload(job, request.user)


@api.post("/maps/")
def create_map(request, payload: MapDraftIn):
    _require_auth(request)

    def creator():
        if _has_set_entries(payload.sets):
            return create_map_draft_from_seed(
                request.user,
                seed=_items_from_set_entries(payload.sets),
                anchor=payload.anchor or "",
            )
        if payload.seed:
            return create_map_draft_from_seed(
                request.user,
                seed=payload.seed,
                anchor=payload.anchor or "",
            )
        return create_map_draft(
            request.user,
            title=payload.title,
            raw_input=payload.concepts,
            anchor=payload.anchor or "",
            expand=payload.expand,
            relationship_mode=normalize_relationship_mode(payload.relationship_mode),
        )

    try:
        concept_map = create_with_entitlement(request.user, creator)
    except ProRequiredError as exc:
        return _pro_required_response(request, exc)
    except (GraphInputError, OpenAISetupError) as exc:
        _handle_generation_error(exc)
    return draft_payload(concept_map, request.user)


@api.patch("/maps/{public_id}/draft/items/")
def update_draft_items(request, public_id: UUID, payload: DraftItemsIn):
    _require_auth(request)
    concept_map = _owned_map_or_403(public_id, request.user)
    try:
        if _has_set_entries(payload.sets):
            concept_map = update_map_draft_from_terms(
                concept_map,
                terms=parse_concepts(_items_from_set_entries(payload.sets)),
                relationship_mode=_draft_relationship_mode(concept_map),
                anchor=payload.anchor,
            )
        else:
            concept_map = update_map_draft_from_terms(
                concept_map,
                terms=parse_concepts(payload.items),
                relationship_mode=_draft_relationship_mode(concept_map),
                expand_with_ai=payload.expand,
                anchor=payload.anchor,
            )
    except (GraphInputError, OpenAISetupError) as exc:
        _handle_generation_error(exc)
    return draft_payload(concept_map, request.user)


@api.delete("/maps/{public_id}/draft/items/{element_index}/")
def delete_draft_item(request, public_id: UUID, element_index: int):
    _require_auth(request)
    concept_map = _owned_map_or_403(public_id, request.user)
    try:
        concept_map = remove_map_draft_element(concept_map, element_index=element_index)
    except GraphInputError as exc:
        raise HttpError(400, str(exc))
    return draft_payload(concept_map, request.user)


@api.patch("/maps/{public_id}/draft/title/")
def update_draft_title(request, public_id: UUID, payload: DraftTitleIn):
    _require_auth(request)
    concept_map = _owned_map_or_403(public_id, request.user)
    concept_map = update_map_draft_title(concept_map, title=payload.title)
    return draft_payload(concept_map, request.user)


@api.patch("/maps/{public_id}/draft/")
def update_draft(request, public_id: UUID, payload: MapDraftIn):
    _require_auth(request)
    concept_map = _owned_map_or_403(public_id, request.user)
    try:
        if _has_set_entries(payload.sets):
            concept_map = update_map_draft_from_seed(
                concept_map,
                seed=_items_from_set_entries(payload.sets),
                anchor=payload.anchor,
            )
        elif payload.seed:
            concept_map = update_map_draft_from_seed(concept_map, seed=payload.seed, anchor=payload.anchor)
        else:
            concept_map = update_map_draft(
                concept_map,
                title=payload.title,
                raw_input=payload.concepts,
                expand=payload.expand,
                relationship_mode=normalize_relationship_mode(payload.relationship_mode),
                anchor=payload.anchor,
            )
    except (GraphInputError, OpenAISetupError) as exc:
        _handle_generation_error(exc)
    return draft_payload(concept_map, request.user)


@api.post("/maps/{public_id}/publish/")
def publish(request, public_id: UUID):
    _require_auth(request)
    concept_map = _owned_map_or_403(public_id, request.user)
    try:
        version = publish_map(concept_map)
    except GraphInputError as exc:
        raise HttpError(400, str(exc))
    return version_payload(version, request.user)


@api.get("/maps/")
def list_maps(request, limit: int = 20):
    limit = max(1, min(limit, 50))
    return [
        version_payload(concept_map.latest_published_version, request.user)
        for concept_map in latest_published_versions(limit=limit)
    ]


def _visible_map_or_404(request, public_id: UUID) -> ConceptMap:
    concept_map = get_object_or_404(
        ConceptMap.objects.select_related("owner", "latest_published_version"),
        public_id=public_id,
    )
    is_owner = request.user.is_authenticated and concept_map.owner_id == request.user.id
    if not concept_map.latest_published_version_id and not is_owner:
        raise HttpError(404, "Map not found.")
    return concept_map


@api.get("/maps/{public_id}/anchors/")
def list_anchors(request, public_id: UUID):
    concept_map = _visible_map_or_404(request, public_id)
    return anchor_collection_payload(concept_map, request.user)


@api.post("/maps/{public_id}/anchors/")
def add_anchor(request, public_id: UUID, payload: AnchorCreateIn):
    _require_auth(request)
    concept_map = _visible_map_or_404(request, public_id)
    try:
        anchor, evaluation = create_anchor(
            concept_map,
            request.user,
            label=payload.label,
            target=payload.target,
            version_number=payload.version,
        )
    except (AnchorConflictError, AnchorLimitError, AnchorPermissionError, GraphInputError, OpenAISetupError) as exc:
        _handle_anchor_error(exc)
    return {
        "anchor": anchor_payload(anchor, request.user),
        "overlay": evaluation_payload(anchor, evaluation, request.user),
        **anchor_collection_payload(concept_map, request.user),
    }


@api.get("/maps/{public_id}/anchors/{anchor_id}/overlay/")
def get_anchor_overlay(
    request,
    public_id: UUID,
    anchor_id: UUID,
    target: str = "version",
    version: int | None = None,
):
    concept_map = _visible_map_or_404(request, public_id)
    try:
        anchor = accessible_anchor_or_error(concept_map, anchor_id, request.user)
        evaluation = resolve_evaluation(
            anchor,
            target=target,
            version_number=version,
            user=request.user,
        )
    except AnchorPermissionError as exc:
        raise HttpError(404, str(exc))
    except (GraphInputError, OpenAISetupError) as exc:
        _handle_anchor_error(exc)
    return evaluation_payload(anchor, evaluation, request.user)


@api.patch("/maps/{public_id}/anchors/{anchor_id}/")
def update_anchor(request, public_id: UUID, anchor_id: UUID, payload: AnchorUpdateIn):
    _require_auth(request)
    concept_map = _visible_map_or_404(request, public_id)
    try:
        anchor = accessible_anchor_or_error(concept_map, anchor_id, request.user)
        anchor = set_default_anchor(anchor, request.user, payload.is_default)
    except AnchorPermissionError as exc:
        if not accessible_anchors(concept_map, request.user).filter(pk=anchor_id).exists():
            raise HttpError(404, "Anchor not found.")
        _handle_anchor_error(exc)
    return {
        "anchor": anchor_payload(anchor, request.user),
        **anchor_collection_payload(concept_map, request.user),
    }


@api.delete("/maps/{public_id}/anchors/{anchor_id}/")
def remove_anchor(request, public_id: UUID, anchor_id: UUID):
    _require_auth(request)
    concept_map = _visible_map_or_404(request, public_id)
    try:
        anchor = accessible_anchor_or_error(concept_map, anchor_id, request.user)
        delete_anchor(anchor, request.user)
    except AnchorPermissionError as exc:
        if not accessible_anchors(concept_map, request.user).filter(pk=anchor_id).exists():
            raise HttpError(404, "Anchor not found.")
        _handle_anchor_error(exc)
    return anchor_collection_payload(concept_map, request.user)


@api.get("/maps/{public_id}/")
def get_map(request, public_id: UUID):
    concept_map = _visible_map_or_404(request, public_id)
    return map_payload(concept_map, request.user)


@api.get("/maps/{public_id}/draft/")
def get_draft(request, public_id: UUID):
    concept_map = (
        ConceptMap.objects.select_related("owner", "latest_published_version")
        .filter(public_id=public_id, owner_id=request.user.id)
        .first()
    )
    if concept_map is None:
        raise HttpError(404, "Map not found.")
    return draft_payload(concept_map, request.user)


@api.get("/maps/{public_id}/versions/{version_number}/")
def get_version(request, public_id: UUID, version_number: int):
    version = get_object_or_404(
        ConceptMapVersion.objects.select_related(
            "concept_map",
            "concept_map__owner",
            "concept_map__latest_published_version",
        ),
        concept_map__public_id=public_id,
        version_number=version_number,
    )
    return version_payload(version, request.user)


@api.post("/maps/{public_id}/versions/{version_number}/fork/")
def fork(request, public_id: UUID, version_number: int):
    _require_auth(request)
    version = get_object_or_404(
        ConceptMapVersion.objects.select_related("concept_map", "concept_map__owner"),
        concept_map__public_id=public_id,
        version_number=version_number,
    )
    try:
        concept_map = create_with_entitlement(
            request.user,
            lambda: fork_version(version, request.user),
        )
    except ProRequiredError as exc:
        return _pro_required_response(request, exc)
    return draft_payload(concept_map, request.user)
