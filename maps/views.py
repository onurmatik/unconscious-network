from uuid import UUID

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.http import Http404, HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.views.decorators.cache import cache_control
from django.views.decorators.http import require_POST, require_safe

from .entitlements import ProRequiredError, create_with_entitlement
from .anchors import anchor_collection_payload, graph_with_default_anchor
from .models import ConceptMap, ConceptMapVersion
from .social import render_social_image, social_preview_for_version
from .services import (
    GraphInputError,
    OpenAISetupError,
    create_map_draft,
    create_map_draft_from_seed,
    fork_version,
    graph_json_for_version,
    strict_graph_json_payload,
    latest_published_versions,
    normalize_relationship_mode,
    parse_concepts,
    publish_map,
    remove_map_draft_element,
    terms_from_element_payload,
    update_map_draft,
    update_map_draft_title,
    update_map_draft_from_terms,
)


def _graph_payload_or_error(loader):
    try:
        return loader()
    except GraphInputError as exc:
        return {"error": str(exc)}


def _draft_api_url(concept_map: ConceptMap) -> str:
    return f"/api/maps/{concept_map.public_id}/draft/"


def _version_api_url(version: ConceptMapVersion) -> str:
    return f"/api/maps/{version.concept_map.public_id}/versions/{version.version_number}/"


def _landing_map_card(concept_map):
    version = concept_map.latest_published_version
    graph = _graph_payload_or_error(lambda: graph_json_for_version(version))
    nodes = graph.get("nodes", []) if isinstance(graph, dict) else []
    distances = graph.get("distances", []) if isinstance(graph, dict) else []
    meta = graph.get("meta", {}) if isinstance(graph, dict) else {}
    anchor = meta.get("anchor") if isinstance(meta, dict) else None
    anchor = anchor if isinstance(anchor, dict) and str(anchor.get("label") or "").strip() else None

    anchor_nodes = []
    closest_pairs = []
    if anchor:
        anchor_nodes = sorted(
            (
                {
                    "label": str(node.get("label") or ""),
                    "rank": int(node["anchor_rank"]),
                    "similarity": float(node["anchor_similarity"]),
                }
                for node in nodes
                if str(node.get("label") or "").strip()
                and isinstance(node.get("anchor_rank"), int)
                and isinstance(node.get("anchor_similarity"), (int, float))
            ),
            key=lambda item: (item["rank"], item["label"].casefold()),
        )[:3]
    else:
        nodes_by_id = {str(node.get("id")): node for node in nodes}
        for distance in distances:
            source = nodes_by_id.get(str(distance.get("source")))
            target = nodes_by_id.get(str(distance.get("target")))
            similarity = distance.get("similarity")
            if not source or not target or not isinstance(similarity, (int, float)):
                continue
            labels = sorted(
                (str(source.get("label") or ""), str(target.get("label") or "")),
                key=str.casefold,
            )
            if not all(labels):
                continue
            closest_pairs.append(
                {
                    "source_label": labels[0],
                    "target_label": labels[1],
                    "similarity": float(similarity),
                }
            )
        closest_pairs.sort(
            key=lambda item: (
                -item["similarity"],
                item["source_label"].casefold(),
                item["target_label"].casefold(),
            )
        )
        closest_pairs = closest_pairs[:3]

    return {
        "concept_map": concept_map,
        "version": version,
        "graph": graph,
        "anchor": anchor,
        "anchor_nodes": anchor_nodes,
        "closest_pairs": closest_pairs,
    }


def index(request):
    latest_maps = []
    for position, concept_map in enumerate(latest_published_versions(limit=5), start=1):
        card = _landing_map_card(concept_map)
        card.update(
            {
                "position": position,
                "is_primary": position <= 2,
                "graph_id": f"landing-map-{position}",
                "graph_data_id": f"landing-map-data-{position}",
            }
        )
        latest_maps.append(card)
    return render(
        request,
        "maps/index.html",
        {"latest_maps": latest_maps},
    )


def methodology(request):
    return render(request, "maps/methodology.html")


@login_required
def my_maps(request):
    owned_maps = (
        ConceptMap.objects.filter(owner=request.user)
        .select_related(
            "latest_published_version",
            "forked_from_version",
            "forked_from_version__concept_map",
        )
        .order_by("-updated_at")
    )
    return render(request, "maps/my_maps.html", {"owned_maps": owned_maps})


@login_required
def new_map(request):
    context = {
        "seed": "",
    }
    if request.method == "POST":
        context["seed"] = request.POST.get("seed", "")
        try:
            concept_map = create_with_entitlement(
                request.user,
                lambda: create_map_draft_from_seed(
                    request.user,
                    seed=context["seed"],
                ),
            )
        except ProRequiredError as exc:
            messages.info(request, str(exc))
            return redirect("pro")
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
    graph_payload = _graph_payload_or_error(
        lambda: (
            graph_with_default_anchor(
                strict_graph_json_payload(
                    concept_map.draft_graph_json,
                    concept_map.draft_node_records,
                    include_descriptions=True,
                ),
                concept_map,
            )[0]
            if showing_draft
            else graph_json_for_version(version)
        )
    )
    anchors = anchor_collection_payload(concept_map, request.user)
    active_anchor = graph_payload.get("meta", {}).get("anchor") if isinstance(graph_payload, dict) else None
    title = concept_map.draft_title if showing_draft else version.title
    api_json_url = _draft_api_url(concept_map) if showing_draft else _version_api_url(version)
    social_preview = None
    if concept_map.latest_published_version:
        social_preview = social_preview_for_version(
            request,
            concept_map,
            concept_map.latest_published_version,
            canonical_path=reverse("maps:detail", args=[concept_map.public_id]),
        )

    return render(
        request,
        "maps/detail.html",
        {
            "concept_map": concept_map,
            "version": version,
            "version_history": concept_map.versions.all(),
            "graph_payload": graph_payload,
            "api_json_url": api_json_url,
            "title": title,
            "social_preview": social_preview,
            "is_owner": is_owner,
            "showing_draft": showing_draft,
            "has_unpublished_changes": concept_map.has_unpublished_changes,
            "draft_title": concept_map.draft_title,
            "draft_brief": concept_map.draft_brief,
            "draft_raw_input": concept_map.draft_raw_input,
            "draft_elements": draft_elements(concept_map),
            "draft_items_text": draft_items_text(concept_map),
            "draft_sets": draft_sets(concept_map),
            "draft_is_multi_set": draft_is_multi_set(concept_map),
            "draft_anchor_suggestions": anchor_suggestions_from_metadata(
                concept_map.draft_model_metadata if showing_draft else version.model_metadata
            ),
            "draft_expand": concept_map.draft_expand,
            "map_anchors": anchors["anchors"],
            "active_anchor_id": str(active_anchor.get("id")) if isinstance(active_anchor, dict) and active_anchor.get("id") else "",
            "anchor_limit": anchors["limit"],
            "can_add_anchor": anchors["can_add"],
            "anchor_target": "draft" if showing_draft else "version",
            "anchor_version": version.version_number if version else None,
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
    social_preview = social_preview_for_version(
        request,
        concept_map,
        version,
        canonical_path=reverse(
            "maps:version",
            args=[concept_map.public_id, version.version_number],
        ),
    )
    graph_payload = _graph_payload_or_error(lambda: graph_json_for_version(version))
    anchors = anchor_collection_payload(concept_map, request.user)
    active_anchor = graph_payload.get("meta", {}).get("anchor") if isinstance(graph_payload, dict) else None
    return render(
        request,
        "maps/detail.html",
        {
            "concept_map": concept_map,
            "version": version,
            "version_history": concept_map.versions.all(),
            "graph_payload": graph_payload,
            "api_json_url": _version_api_url(version),
            "title": version.title,
            "social_preview": social_preview,
            "is_owner": is_owner,
            "showing_draft": False,
            "has_unpublished_changes": concept_map.has_unpublished_changes,
            "draft_title": concept_map.draft_title,
            "draft_brief": concept_map.draft_brief,
            "draft_raw_input": concept_map.draft_raw_input,
            "draft_elements": draft_elements(concept_map),
            "draft_items_text": draft_items_text(concept_map),
            "draft_sets": draft_sets(concept_map),
            "draft_is_multi_set": draft_is_multi_set(concept_map),
            "draft_anchor_suggestions": anchor_suggestions_from_metadata(version.model_metadata),
            "draft_expand": concept_map.draft_expand,
            "permalink_view": True,
            "map_anchors": anchors["anchors"],
            "active_anchor_id": str(active_anchor.get("id")) if isinstance(active_anchor, dict) and active_anchor.get("id") else "",
            "anchor_limit": anchors["limit"],
            "can_add_anchor": anchors["can_add"],
            "anchor_target": "version",
            "anchor_version": version.version_number,
        },
    )


@require_safe
@cache_control(public=True, max_age=31536000, immutable=True)
def social_image(request, public_id: UUID, version_number: int):
    version = get_object_or_404(
        ConceptMapVersion.objects.select_related(
            "concept_map",
            "concept_map__owner",
            "concept_map__owner__profile",
        ),
        concept_map__public_id=public_id,
        version_number=version_number,
    )
    try:
        graph_payload = graph_json_for_version(version)
    except GraphInputError as exc:
        raise Http404("Map image unavailable.") from exc
    response = HttpResponse(
        render_social_image(version, graph_payload),
        content_type="image/png",
    )
    response["Content-Disposition"] = (
        f'inline; filename="semantic-map-v{version.version_number}.png"'
    )
    return response


@login_required
@require_POST
def update_draft(request, public_id: UUID):
    concept_map = _owned_map(public_id, request.user)
    action = request.POST.get("draft_action")
    try:
        if action == "remove_element":
            try:
                element_index = int(request.POST.get("element_index", "-1"))
            except ValueError as exc:
                raise GraphInputError("Item not found.") from exc
            remove_map_draft_element(concept_map, element_index=element_index)
            messages.success(request, "Item removed.")
            return redirect("maps:detail", public_id=concept_map.public_id)
        elif action == "rename":
            update_map_draft_title(concept_map, title=request.POST.get("title", ""))
        elif action in {"regenerate", "expand"} or request.POST.getlist("element_label"):
            if "items_text" in request.POST:
                terms = parse_concepts(request.POST.get("items_text", ""))
                update_map_draft_from_terms(
                    concept_map,
                    terms=terms,
                    relationship_mode=_draft_relationship_mode(concept_map, request.POST.get("relationship_mode")),
                    expand_with_ai=action == "expand",
                    anchor=request.POST.get("anchor"),
                )
            else:
                terms = terms_from_element_payload(
                    request.POST.getlist("element_label"),
                    source_types=request.POST.getlist("element_source_type"),
                )
                update_map_draft_from_terms(
                    concept_map,
                    terms=terms,
                    relationship_mode=_draft_relationship_mode(concept_map, request.POST.get("relationship_mode")),
                    expand_with_ai=action == "expand",
                    anchor=request.POST.get("anchor"),
                )
        else:
            update_map_draft(
                concept_map,
                title=request.POST.get("title", ""),
                raw_input=request.POST.get("concepts", ""),
                expand=request.POST.get("expand") == "on",
                relationship_mode=_draft_relationship_mode(concept_map, request.POST.get("relationship_mode")),
                anchor=request.POST.get("anchor"),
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
    try:
        concept_map = create_with_entitlement(
            request.user,
            lambda: fork_version(version, request.user),
        )
    except ProRequiredError as exc:
        messages.info(request, str(exc))
        return redirect("pro")
    messages.success(request, "Private editable draft created.")
    return redirect("maps:detail", public_id=concept_map.public_id)


def _owned_map(public_id, user):
    concept_map = get_object_or_404(ConceptMap, public_id=public_id)
    if concept_map.owner_id != user.id:
        raise Http404("Map not found.")
    return concept_map


def _draft_relationship_mode(concept_map, requested_mode=None):
    return normalize_relationship_mode(
        requested_mode or concept_map.draft_model_metadata.get("relationship_mode")
    )


def draft_elements(concept_map):
    return [
        {
            "index": index,
            "label": record.get("label", ""),
            "set_label": _record_set_value(record, "set_label"),
            "set_color": _record_set_value(record, "set_color"),
        }
        for index, record in enumerate(concept_map.draft_node_records)
    ]


def draft_items_text(concept_map):
    return "\n".join(record.get("label", "") for record in concept_map.draft_node_records)


def draft_is_multi_set(concept_map):
    return concept_map.draft_model_metadata.get("map_mode") == "multi_set"


def anchor_suggestions_from_metadata(metadata):
    suggestions = (metadata or {}).get("anchor_suggestions") or []
    if not isinstance(suggestions, list):
        return []
    return [
        {
            "label": str(suggestion.get("label") or ""),
            "rationale": str(suggestion.get("rationale") or ""),
            "selected": False,
        }
        for suggestion in suggestions
        if isinstance(suggestion, dict) and suggestion.get("label")
    ]


def draft_sets(concept_map):
    sets = concept_map.draft_model_metadata.get("sets") or []
    grouped = []
    for concept_set in sets:
        set_id = str(concept_set.get("id") or "")
        items = [
            str(record.get("label", "")).strip()
            for record in concept_map.draft_node_records
            if _record_set_value(record, "set_id") == set_id and record.get("label")
        ]
        grouped.append(
            {
                "id": set_id,
                "label": str(concept_set.get("label") or set_id),
                "color": str(concept_set.get("color") or ""),
                "items_text": "\n".join(items),
            }
        )
    return grouped


def _set_entries_from_post(post_data):
    labels = post_data.getlist("set_label")
    items = post_data.getlist("set_items")
    if not labels and not items:
        return [
            {"label": "Set 1", "items": ""},
            {"label": "Set 2", "items": ""},
        ]
    max_count = max(len(labels), len(items))
    return [
        {
            "label": labels[index] if index < len(labels) else "",
            "items": items[index] if index < len(items) else "",
        }
        for index in range(max_count)
    ]


def _record_set_value(record, key):
    projection = record.get("projection_metadata") if isinstance(record.get("projection_metadata"), dict) else {}
    return str(record.get(key) or projection.get(key) or "")
