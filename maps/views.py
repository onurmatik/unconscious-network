from uuid import UUID

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.http import Http404
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.views.decorators.http import require_POST

from .models import ConceptMap, ConceptMapVersion, MapOfDaySelection
from .services import (
    GraphInputError,
    OpenAISetupError,
    create_map_draft,
    create_map_draft_from_seed,
    fork_version,
    latest_published_versions,
    map_of_day_version,
    normalize_relationship_mode,
    publish_map,
    relationship_mode_options,
    terms_from_element_payload,
    update_map_draft,
    update_map_draft_from_terms,
)


def index(request):
    today = timezone.localdate()
    editorial_selection = (
        MapOfDaySelection.objects.filter(date=today)
        .select_related("version", "version__concept_map", "version__concept_map__owner")
        .first()
    )
    featured_version = editorial_selection.version if editorial_selection else map_of_day_version(today)
    recent_maps = latest_published_versions(limit=8)
    return render(
        request,
        "maps/index.html",
        {
            "featured_version": featured_version,
            "editorial_selection": editorial_selection,
            "recent_maps": recent_maps,
        },
    )


@login_required
def new_map(request):
    context = {
        "seed": "",
    }
    if request.method == "POST":
        context["seed"] = request.POST.get("seed", "")
        try:
            concept_map = create_map_draft_from_seed(
                request.user,
                seed=context["seed"],
            )
        except (GraphInputError, OpenAISetupError) as exc:
            messages.error(request, str(exc))
        else:
            messages.success(request, "Private draft created. Publish it when the graph is ready.")
            return redirect("maps:detail", public_id=concept_map.public_id)
    return render(request, "maps/new.html", context)


def detail(request, public_id: UUID):
    concept_map = get_object_or_404(
        ConceptMap.objects.select_related(
            "owner",
            "latest_published_version",
            "forked_from_version",
            "forked_from_version__concept_map",
        ),
        public_id=public_id,
    )
    is_owner = request.user.is_authenticated and concept_map.owner_id == request.user.id

    if not concept_map.latest_published_version_id and not is_owner:
        raise Http404("Map not found.")

    showing_draft = bool(is_owner and concept_map.draft_graph_json and concept_map.has_unpublished_changes)
    if is_owner and concept_map.draft_graph_json and not concept_map.latest_published_version_id:
        showing_draft = True

    version = None if showing_draft else concept_map.latest_published_version
    graph_payload = concept_map.draft_graph_json if showing_draft else version.graph_json
    title = concept_map.draft_title if showing_draft else version.title
    draft_relationship_mode = normalize_relationship_mode(
        concept_map.draft_model_metadata.get("relationship_mode")
    )

    return render(
        request,
        "maps/detail.html",
        {
            "concept_map": concept_map,
            "version": version,
            "version_history": concept_map.versions.all(),
            "graph_payload": graph_payload,
            "title": title,
            "is_owner": is_owner,
            "showing_draft": showing_draft,
            "has_unpublished_changes": concept_map.has_unpublished_changes,
            "draft_title": concept_map.draft_title,
            "draft_raw_input": concept_map.draft_raw_input,
            "draft_elements": draft_elements(concept_map),
            "draft_expand": concept_map.draft_expand,
            "draft_relationship_mode": draft_relationship_mode,
            "relationship_mode_options": relationship_mode_options(),
        },
    )


def version_detail(request, public_id: UUID, version_number: int):
    version = get_object_or_404(
        ConceptMapVersion.objects.select_related(
            "concept_map",
            "concept_map__owner",
            "concept_map__latest_published_version",
            "concept_map__forked_from_version",
            "concept_map__forked_from_version__concept_map",
        ),
        concept_map__public_id=public_id,
        version_number=version_number,
    )
    concept_map = version.concept_map
    is_owner = request.user.is_authenticated and concept_map.owner_id == request.user.id
    draft_relationship_mode = normalize_relationship_mode(
        concept_map.draft_model_metadata.get("relationship_mode")
    )
    return render(
        request,
        "maps/detail.html",
        {
            "concept_map": concept_map,
            "version": version,
            "version_history": concept_map.versions.all(),
            "graph_payload": version.graph_json,
            "title": version.title,
            "is_owner": is_owner,
            "showing_draft": False,
            "has_unpublished_changes": concept_map.has_unpublished_changes,
            "draft_title": concept_map.draft_title,
            "draft_raw_input": concept_map.draft_raw_input,
            "draft_elements": draft_elements(concept_map),
            "draft_expand": concept_map.draft_expand,
            "draft_relationship_mode": draft_relationship_mode,
            "relationship_mode_options": relationship_mode_options(),
            "permalink_view": True,
        },
    )


@login_required
@require_POST
def update_draft(request, public_id: UUID):
    concept_map = _owned_map(public_id, request.user)
    try:
        if request.POST.get("draft_action") in {"regenerate", "expand"} or request.POST.getlist("element_label"):
            terms = terms_from_element_payload(
                request.POST.getlist("element_label"),
                request.POST.getlist("element_description"),
                request.POST.getlist("element_source_type"),
            )
            update_map_draft_from_terms(
                concept_map,
                terms=terms,
                relationship_mode=normalize_relationship_mode(request.POST.get("relationship_mode")),
                expand_with_ai=request.POST.get("draft_action") == "expand",
            )
        else:
            update_map_draft(
                concept_map,
                title=request.POST.get("title", ""),
                raw_input=request.POST.get("concepts", ""),
                expand=request.POST.get("expand") == "on",
                relationship_mode=normalize_relationship_mode(request.POST.get("relationship_mode")),
            )
    except (GraphInputError, OpenAISetupError) as exc:
        messages.error(request, str(exc))
    else:
        messages.success(request, "Draft updated. Publish to create a public version.")
    return redirect("maps:detail", public_id=concept_map.public_id)


@login_required
@require_POST
def publish(request, public_id: UUID):
    concept_map = _owned_map(public_id, request.user)
    try:
        version = publish_map(concept_map)
    except GraphInputError as exc:
        messages.error(request, str(exc))
        return redirect("maps:detail", public_id=concept_map.public_id)
    messages.success(request, f"Published version {version.version_number}.")
    return redirect(
        "maps:version",
        public_id=concept_map.public_id,
        version_number=version.version_number,
    )


@login_required
@require_POST
def fork(request, public_id: UUID, version_number: int):
    version = get_object_or_404(
        ConceptMapVersion.objects.select_related("concept_map"),
        concept_map__public_id=public_id,
        version_number=version_number,
    )
    concept_map = fork_version(version, request.user)
    messages.success(request, "Fork created as a private draft.")
    return redirect("maps:detail", public_id=concept_map.public_id)


def _owned_map(public_id, user):
    concept_map = get_object_or_404(ConceptMap, public_id=public_id)
    if concept_map.owner_id != user.id:
        raise Http404("Map not found.")
    return concept_map


def draft_elements(concept_map):
    return [
        {
            "label": record.get("label", ""),
            "description": record.get("description", ""),
            "source_type": record.get("source_type", "user"),
        }
        for record in concept_map.draft_node_records
    ]
