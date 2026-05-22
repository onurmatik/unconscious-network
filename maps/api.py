from uuid import UUID

from django.shortcuts import get_object_or_404
from ninja import NinjaAPI, Schema
from ninja.errors import HttpError

from .models import ConceptMap, ConceptMapVersion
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
    publish_map,
    update_map_draft,
    update_map_draft_from_seed,
    version_payload,
)


class MapDraftIn(Schema):
    seed: str = ""
    title: str = ""
    concepts: str = ""
    expand: bool = False
    relationship_mode: str = DEFAULT_RELATIONSHIP_MODE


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


@api.post("/maps/")
def create_map(request, payload: MapDraftIn):
    _require_auth(request)
    try:
        if payload.seed:
            concept_map = create_map_draft_from_seed(request.user, seed=payload.seed)
        else:
            concept_map = create_map_draft(
                request.user,
                title=payload.title,
                raw_input=payload.concepts,
                expand=payload.expand,
                relationship_mode=normalize_relationship_mode(payload.relationship_mode),
            )
    except (GraphInputError, OpenAISetupError) as exc:
        _handle_generation_error(exc)
    return draft_payload(concept_map, request.user)


@api.patch("/maps/{public_id}/draft/")
def update_draft(request, public_id: UUID, payload: MapDraftIn):
    _require_auth(request)
    concept_map = _owned_map_or_403(public_id, request.user)
    try:
        if payload.seed:
            concept_map = update_map_draft_from_seed(concept_map, seed=payload.seed)
        else:
            concept_map = update_map_draft(
                concept_map,
                title=payload.title,
                raw_input=payload.concepts,
                expand=payload.expand,
                relationship_mode=normalize_relationship_mode(payload.relationship_mode),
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


@api.get("/maps/{public_id}/")
def get_map(request, public_id: UUID):
    concept_map = get_object_or_404(
        ConceptMap.objects.select_related("owner", "latest_published_version"),
        public_id=public_id,
    )
    if not concept_map.latest_published_version_id and (
        not request.user.is_authenticated or concept_map.owner_id != request.user.id
    ):
        raise HttpError(404, "Map not found.")
    return map_payload(concept_map, request.user)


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
    concept_map = fork_version(version, request.user)
    return draft_payload(concept_map, request.user)
