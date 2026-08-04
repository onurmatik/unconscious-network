from __future__ import annotations

from copy import deepcopy
from typing import Any

from django.db import IntegrityError, transaction
from django.db.models import Q

from . import services as graph_services
from .models import ConceptMap, ConceptMapVersion, ConceptNode, MapAnchor, MapAnchorEvaluation
from .services import (
    ConceptTerm,
    EmbeddingRuntimeConfig,
    GraphInputError,
    OpenAISetupError,
    cosine_similarity,
    describe_anchor_context,
    display_label,
    embed_terms,
    embedding_input,
    normalize_label,
    resolve_embedding_config,
)


MAX_ANCHORS_PER_USER = 20
ANCHOR_NODE_KEYS = ("anchor_similarity", "anchor_score", "anchor_rank")


def _openai_client():
    return graph_services._openai_client()


def _cohere_client():
    return graph_services._cohere_client()


class AnchorConflictError(ValueError):
    pass


class AnchorLimitError(ValueError):
    pass


class AnchorPermissionError(PermissionError):
    pass


def accessible_anchors(concept_map: ConceptMap, user=None):
    queryset = concept_map.anchors.select_related("creator", "concept_map__owner")
    if user is not None and getattr(user, "is_authenticated", False):
        return queryset.filter(
            Q(visibility=MapAnchor.VISIBILITY_PUBLIC) | Q(creator=user)
        ).order_by("visibility", "created_at", "id")
    return queryset.filter(visibility=MapAnchor.VISIBILITY_PUBLIC).order_by(
        "created_at", "id"
    )


def default_anchor(concept_map: ConceptMap) -> MapAnchor | None:
    return (
        concept_map.anchors.select_related("creator")
        .filter(visibility=MapAnchor.VISIBILITY_PUBLIC, is_default=True)
        .first()
    )


def anchor_payload(anchor: MapAnchor, user=None) -> dict[str, Any]:
    authenticated = bool(user is not None and getattr(user, "is_authenticated", False))
    is_creator = bool(authenticated and anchor.creator_id == user.id)
    is_map_owner = bool(authenticated and anchor.concept_map.owner_id == user.id)
    return {
        "id": str(anchor.id),
        "label": anchor.label,
        "visibility": anchor.visibility,
        "scope": "map" if anchor.visibility == MapAnchor.VISIBILITY_PUBLIC else "mine",
        "is_default": anchor.is_default,
        "is_mine": is_creator,
        "can_delete": is_creator,
        "can_set_default": is_map_owner and anchor.visibility == MapAnchor.VISIBILITY_PUBLIC,
    }


def anchor_collection_payload(concept_map: ConceptMap, user=None) -> dict[str, Any]:
    anchors = list(accessible_anchors(concept_map, user))
    default = next((anchor for anchor in anchors if anchor.is_default), None)
    return {
        "anchors": [anchor_payload(anchor, user) for anchor in anchors],
        "active_anchor_id": str(default.id) if default else None,
        "limit": MAX_ANCHORS_PER_USER,
        "can_add": bool(user is not None and getattr(user, "is_authenticated", False)),
    }


def _target_version(
    concept_map: ConceptMap,
    *,
    target: str,
    version_number: int | None,
    user=None,
) -> ConceptMapVersion | None:
    if target == "draft":
        if not user or not getattr(user, "is_authenticated", False) or concept_map.owner_id != user.id:
            raise AnchorPermissionError("Only the owner can use anchors on a private draft.")
        if not concept_map.draft_graph_json or not concept_map.draft_updated_at:
            raise GraphInputError("This map does not have an anchor-ready draft.")
        return None
    if target != "version":
        raise GraphInputError("Anchor target must be draft or version.")
    if version_number is None:
        version = concept_map.latest_published_version
    else:
        version = concept_map.versions.filter(version_number=version_number).first()
    if version is None:
        raise GraphInputError("Published map version not found.")
    return version


def _terms_for_version(version: ConceptMapVersion) -> list[ConceptTerm]:
    return [
        ConceptTerm(
            label=node.label,
            normalized_label=node.normalized_label,
            source_type=node.source_type,
            description=str((node.projection_metadata or {}).get("description") or ""),
            relation_type=str((node.projection_metadata or {}).get("relation_type") or ""),
            set_id=str((node.projection_metadata or {}).get("set_id") or ""),
            set_label=str((node.projection_metadata or {}).get("set_label") or ""),
            set_color=str((node.projection_metadata or {}).get("set_color") or ""),
        )
        for node in version.nodes.all().order_by("id")
    ]


def _terms_for_draft(concept_map: ConceptMap) -> list[ConceptTerm]:
    terms = []
    for record in concept_map.draft_node_records or []:
        if not isinstance(record, dict):
            continue
        projection = record.get("projection_metadata")
        projection = projection if isinstance(projection, dict) else {}
        label = str(record.get("label") or "")
        terms.append(
            ConceptTerm(
                label=label,
                normalized_label=str(record.get("normalized_label") or normalize_label(label)),
                source_type=str(record.get("source_type") or ConceptNode.SOURCE_USER),
                description=str(record.get("description") or projection.get("description") or ""),
                relation_type=str(record.get("relation_type") or projection.get("relation_type") or ""),
                set_id=str(record.get("set_id") or projection.get("set_id") or ""),
                set_label=str(record.get("set_label") or projection.get("set_label") or ""),
                set_color=str(record.get("set_color") or projection.get("set_color") or ""),
            )
        )
    return terms


def _target_terms(concept_map: ConceptMap, version: ConceptMapVersion | None) -> list[ConceptTerm]:
    return _terms_for_version(version) if version else _terms_for_draft(concept_map)


def _target_metadata(concept_map: ConceptMap, version: ConceptMapVersion | None) -> dict[str, Any]:
    return dict(version.model_metadata if version else concept_map.draft_model_metadata or {})


def _target_records(
    concept_map: ConceptMap,
    version: ConceptMapVersion | None,
) -> list[dict[str, Any]]:
    if version:
        graph_nodes = version.graph_json.get("nodes", []) if isinstance(version.graph_json, dict) else []
        records = []
        for index, node in enumerate(version.nodes.all().order_by("id")):
            graph_node = graph_nodes[index] if index < len(graph_nodes) and isinstance(graph_nodes[index], dict) else {}
            records.append(
                {
                    "id": str(graph_node.get("id", index)),
                    "label": node.label,
                    "embedding_vector": node.embedding_vector,
                }
            )
        return records
    return [
        {
            "id": str(record.get("index", index)),
            "label": str(record.get("label") or ""),
            "embedding_vector": record.get("embedding_vector"),
        }
        for index, record in enumerate(concept_map.draft_node_records or [])
        if isinstance(record, dict)
    ]


def _artifact_key(concept_map: ConceptMap, version: ConceptMapVersion | None) -> str:
    if version:
        return f"version:{version.pk}"
    if not concept_map.draft_updated_at:
        raise GraphInputError("This draft has no stable revision.")
    return f"draft:{concept_map.draft_updated_at.isoformat()}"


def _embedding_config(metadata: dict[str, Any]) -> EmbeddingRuntimeConfig:
    provider = str(metadata.get("embedding_provider") or "").strip().casefold()
    model = str(metadata.get("embedding_model") or "").strip()
    if provider not in {"openai", "cohere"} or not model:
        return resolve_embedding_config()
    raw_dimensions = metadata.get("embedding_dimensions")
    try:
        dimensions = int(raw_dimensions) if raw_dimensions else None
    except (TypeError, ValueError):
        dimensions = None
    return EmbeddingRuntimeConfig(
        requested_provider=provider,
        provider=provider,
        model=model,
        dimensions=dimensions,
        input_type=str(metadata.get("embedding_input_type") or "clustering"),
    )


def _anchor_embedding(anchor: MapAnchor, config: EmbeddingRuntimeConfig) -> list[float]:
    client = _openai_client() if config.provider == "openai" else _cohere_client()
    text = anchor.context_text.strip() or anchor.label
    term = ConceptTerm(
        label=text,
        normalized_label=normalize_label(anchor.label),
        source_type=ConceptNode.SOURCE_USER,
    )
    try:
        vectors = embed_terms([term], client=client, embedding_config=config)
    except (GraphInputError, OpenAISetupError):
        raise
    except Exception as exc:
        raise GraphInputError(
            "The anchor lens could not be calculated. Please try again."
        ) from exc
    if not vectors:
        raise GraphInputError("The anchor embedding could not be generated.")
    return vectors[0]


def evaluate_anchor(
    anchor: MapAnchor,
    *,
    version: ConceptMapVersion | None = None,
) -> MapAnchorEvaluation:
    concept_map = anchor.concept_map
    artifact_key = _artifact_key(concept_map, version)
    cached = anchor.evaluations.filter(artifact_key=artifact_key).first()
    if cached:
        return cached

    metadata = _target_metadata(concept_map, version)
    config = _embedding_config(metadata)
    embedding = _anchor_embedding(anchor, config)
    records = _target_records(concept_map, version)
    similarities = []
    for record in records:
        node_embedding = record.get("embedding_vector")
        if not isinstance(node_embedding, list):
            raise GraphInputError("Every map node needs a stored embedding vector.")
        similarities.append((record, cosine_similarity(node_embedding, embedding)))
    if not similarities:
        raise GraphInputError("This map has no nodes to compare with the anchor.")

    values = [similarity for _, similarity in similarities]
    similarity_min = min(values)
    similarity_max = max(values)
    range_size = similarity_max - similarity_min
    ranked = sorted(
        similarities,
        key=lambda item: (-item[1], str(item[0].get("label") or "").casefold()),
    )
    ranks = {str(record["id"]): rank for rank, (record, _) in enumerate(ranked, start=1)}
    overlay = {}
    for record, similarity in similarities:
        score = 0.5 if range_size <= 1e-9 else (similarity - similarity_min) / range_size
        node_id = str(record["id"])
        overlay[node_id] = {
            "anchor_similarity": round(similarity, 6),
            "anchor_score": round(max(0.0, min(1.0, score)), 6),
            "anchor_rank": ranks[node_id],
        }

    evaluation_metadata = {
        "provider": config.provider,
        "model": config.model,
        "similarity_min": round(similarity_min, 6),
        "similarity_max": round(similarity_max, 6),
        "similarity_metric": "cosine",
        "score_method": "within_map_min_max",
        "rank_method": "descending_similarity",
    }
    try:
        evaluation, _ = MapAnchorEvaluation.objects.update_or_create(
            anchor=anchor,
            artifact_key=artifact_key,
            defaults={
                "version": version,
                "draft_revision": None if version else concept_map.draft_updated_at,
                "provider": config.provider,
                "model": config.model,
                "dimensions": len(embedding),
                "node_overlay": overlay,
                "metadata": evaluation_metadata,
            },
        )
    except IntegrityError:
        evaluation = anchor.evaluations.get(artifact_key=artifact_key)
    if version is None:
        anchor.evaluations.filter(version__isnull=True).exclude(pk=evaluation.pk).delete()
    return evaluation


def base_graph_payload(graph: dict[str, Any]) -> dict[str, Any]:
    payload = deepcopy(graph)
    meta = dict(payload.get("meta") or {})
    meta.pop("anchor", None)
    payload["meta"] = meta
    clean_nodes = []
    for node in payload.get("nodes") or []:
        clean_node = dict(node)
        for key in ANCHOR_NODE_KEYS:
            clean_node.pop(key, None)
        clean_nodes.append(clean_node)
    payload["nodes"] = clean_nodes
    return payload


def apply_evaluation(
    graph: dict[str, Any],
    anchor: MapAnchor,
    evaluation: MapAnchorEvaluation,
) -> dict[str, Any]:
    payload = base_graph_payload(graph)
    overlay = evaluation.node_overlay if isinstance(evaluation.node_overlay, dict) else {}
    for node in payload.get("nodes") or []:
        node_overlay = overlay.get(str(node.get("id")))
        if not isinstance(node_overlay, dict) or any(key not in node_overlay for key in ANCHOR_NODE_KEYS):
            raise GraphInputError("The cached anchor lens does not match this map version.")
        node.update({key: node_overlay[key] for key in ANCHOR_NODE_KEYS})
    payload["meta"]["anchor"] = {
        "id": str(anchor.id),
        "label": anchor.label,
        **dict(evaluation.metadata or {}),
    }
    return payload


def graph_with_default_anchor(
    graph: dict[str, Any],
    concept_map: ConceptMap,
    *,
    version: ConceptMapVersion | None = None,
) -> tuple[dict[str, Any], MapAnchor | None]:
    base = base_graph_payload(graph)
    anchor = default_anchor(concept_map)
    if not anchor:
        return base, None
    try:
        evaluation = evaluate_anchor(anchor, version=version)
        return apply_evaluation(base, anchor, evaluation), anchor
    except (GraphInputError, OpenAISetupError):
        return base, None


def evaluation_payload(anchor: MapAnchor, evaluation: MapAnchorEvaluation, user=None) -> dict[str, Any]:
    return {
        "anchor": anchor_payload(anchor, user),
        "meta": {"id": str(anchor.id), "label": anchor.label, **dict(evaluation.metadata or {})},
        "nodes": [
            {"id": str(node_id), **dict(values)}
            for node_id, values in (evaluation.node_overlay or {}).items()
        ],
        "artifact_key": evaluation.artifact_key,
    }


def create_anchor(
    concept_map: ConceptMap,
    creator,
    *,
    label: str,
    target: str,
    version_number: int | None = None,
) -> tuple[MapAnchor, MapAnchorEvaluation]:
    if not getattr(creator, "is_authenticated", False):
        raise AnchorPermissionError("Authentication required.")
    version = _target_version(
        concept_map,
        target=target,
        version_number=version_number,
        user=creator,
    )
    clean_label = display_label(label)[:180]
    normalized = normalize_label(clean_label)[:180]
    if not normalized:
        raise GraphInputError("Enter an anchor concept.")
    if concept_map.owner_id != creator.id and not concept_map.latest_published_version_id:
        raise AnchorPermissionError("This map is not published.")
    if concept_map.anchors.filter(
        creator=creator,
        normalized_label=normalized,
    ).exists():
        raise AnchorConflictError("That anchor is already available on this map.")
    if concept_map.anchors.filter(creator=creator).count() >= MAX_ANCHORS_PER_USER:
        raise AnchorLimitError(f"You can save up to {MAX_ANCHORS_PER_USER} anchors per map.")

    terms = _target_terms(concept_map, version)
    context = describe_anchor_context(clean_label, terms, client=_openai_client())
    if not context.description:
        raise GraphInputError(
            "The anchor concept could not be contextualized. Please try again."
        )
    context_text = embedding_input(context)
    visibility = (
        MapAnchor.VISIBILITY_PUBLIC
        if concept_map.owner_id == creator.id
        else MapAnchor.VISIBILITY_PRIVATE
    )
    try:
        with transaction.atomic():
            ConceptMap.objects.select_for_update().only("pk").get(pk=concept_map.pk)
            if concept_map.anchors.filter(creator=creator).count() >= MAX_ANCHORS_PER_USER:
                raise AnchorLimitError(f"You can save up to {MAX_ANCHORS_PER_USER} anchors per map.")
            anchor = MapAnchor.objects.create(
                concept_map=concept_map,
                creator=creator,
                label=clean_label,
                normalized_label=normalized,
                context_text=context_text,
                visibility=visibility,
            )
    except IntegrityError as exc:
        raise AnchorConflictError("That anchor is already available on this map.") from exc
    try:
        evaluation = evaluate_anchor(anchor, version=version)
    except Exception:
        anchor.delete()
        raise
    return anchor, evaluation


def set_default_anchor(anchor: MapAnchor, user, is_default: bool) -> MapAnchor:
    if not getattr(user, "is_authenticated", False) or anchor.concept_map.owner_id != user.id:
        raise AnchorPermissionError("Only the map owner can choose the default anchor.")
    if anchor.visibility != MapAnchor.VISIBILITY_PUBLIC:
        raise AnchorPermissionError("Only public map anchors can be the default.")
    with transaction.atomic():
        ConceptMap.objects.select_for_update().only("pk").get(pk=anchor.concept_map_id)
        MapAnchor.objects.filter(
            concept_map=anchor.concept_map,
            is_default=True,
        ).exclude(pk=anchor.pk).update(is_default=False)
        anchor.is_default = bool(is_default)
        anchor.save(update_fields=["is_default", "updated_at"])
    return anchor


def delete_anchor(anchor: MapAnchor, user) -> None:
    if not getattr(user, "is_authenticated", False) or anchor.creator_id != user.id:
        raise AnchorPermissionError("You can only delete anchors you created.")
    anchor.delete()


def upsert_legacy_owner_anchor(
    concept_map: ConceptMap,
    anchor_label: str | None,
    *,
    target: str = "draft",
    version_number: int | None = None,
) -> MapAnchor | None:
    if anchor_label is None:
        return None
    normalized = normalize_label(anchor_label)
    if not normalized:
        concept_map.anchors.filter(is_default=True).update(is_default=False)
        return None
    anchor = concept_map.anchors.filter(
        creator=concept_map.owner,
        normalized_label=normalized,
    ).first()
    version = _target_version(
        concept_map,
        target=target,
        version_number=version_number,
        user=concept_map.owner,
    )
    if anchor is None:
        anchor, _ = create_anchor(
            concept_map,
            concept_map.owner,
            label=anchor_label,
            target=target,
            version_number=version_number,
        )
    else:
        evaluate_anchor(anchor, version=version)
    return set_default_anchor(anchor, concept_map.owner, True)


def accessible_anchor_or_error(concept_map: ConceptMap, anchor_id, user=None) -> MapAnchor:
    anchor = accessible_anchors(concept_map, user).filter(pk=anchor_id).first()
    if anchor is None:
        raise AnchorPermissionError("Anchor not found.")
    return anchor


def resolve_evaluation(
    anchor: MapAnchor,
    *,
    target: str,
    version_number: int | None,
    user=None,
) -> MapAnchorEvaluation:
    version = _target_version(
        anchor.concept_map,
        target=target,
        version_number=version_number,
        user=user,
    )
    return evaluate_anchor(anchor, version=version)
