import json
import math
import re
from dataclasses import dataclass
from typing import Any

from django.conf import settings
from django.db import transaction
from django.db.models import F
from django.utils import timezone

from .models import (
    ConceptEdge,
    ConceptMap,
    ConceptMapVersion,
    ConceptNode,
    MapOfDaySelection,
)


DEFAULT_TITLE = "Untitled map"
DEFAULT_THRESHOLD = 0.35
DEFAULT_TOP_K = 4
MAX_FINAL_CONCEPTS = 80
MIN_CONCEPTS = 2


class GraphInputError(ValueError):
    pass


class OpenAISetupError(RuntimeError):
    pass


@dataclass(frozen=True)
class ConceptTerm:
    label: str
    normalized_label: str
    source_type: str


def normalize_label(value: str) -> str:
    return " ".join(value.strip().split()).casefold()


def display_label(value: str) -> str:
    return " ".join(value.strip().split())


def parse_concepts(raw_input: str) -> list[ConceptTerm]:
    parts = re.split(r"[\n,]+", raw_input or "")
    seen: set[str] = set()
    concepts: list[ConceptTerm] = []

    for part in parts:
        label = display_label(part)
        if not label:
            continue
        normalized = normalize_label(label)
        if normalized in seen:
            continue
        seen.add(normalized)
        concepts.append(
            ConceptTerm(
                label=label,
                normalized_label=normalized,
                source_type=ConceptNode.SOURCE_USER,
            )
        )

    if len(concepts) < MIN_CONCEPTS:
        raise GraphInputError("Enter at least two unique concepts.")
    if len(concepts) > MAX_FINAL_CONCEPTS:
        raise GraphInputError(f"Use {MAX_FINAL_CONCEPTS} or fewer unique concepts.")
    return concepts


def dedupe_terms(terms: list[ConceptTerm]) -> list[ConceptTerm]:
    seen: set[str] = set()
    deduped: list[ConceptTerm] = []
    for term in terms:
        if term.normalized_label in seen:
            continue
        seen.add(term.normalized_label)
        deduped.append(term)
    return deduped


def _openai_client():
    api_key = getattr(settings, "OPENAI_API_KEY", "")
    if not api_key:
        raise OpenAISetupError("OPENAI_API_KEY is required to generate maps.")

    from openai import OpenAI

    return OpenAI(api_key=api_key)


def expand_concepts(user_terms: list[ConceptTerm], client: Any | None = None) -> list[ConceptTerm]:
    client = client or _openai_client()
    labels = [term.label for term in user_terms]
    response = client.responses.create(
        model=getattr(settings, "OPENAI_EXPANSION_MODEL", "gpt-5-mini"),
        instructions=(
            "Generate 3 to 8 related concepts for a semantic network map. "
            "Return only JSON with a top-level key named concepts containing an array of concise labels. "
            "Do not include concepts already present in the input."
        ),
        input=json.dumps({"concepts": labels}, ensure_ascii=False),
        max_output_tokens=300,
        store=False,
    )
    text = getattr(response, "output_text", "") or ""
    generated_labels = _parse_expansion_text(text)

    expanded: list[ConceptTerm] = []
    for label in generated_labels[:8]:
        label = display_label(label)
        if not label:
            continue
        expanded.append(
            ConceptTerm(
                label=label,
                normalized_label=normalize_label(label),
                source_type=ConceptNode.SOURCE_AI_EXPANDED,
            )
        )
    return expanded


def _parse_expansion_text(text: str) -> list[str]:
    if not text:
        return []

    candidates = [text.strip()]
    match = re.search(r"(\{.*\}|\[.*\])", text, flags=re.DOTALL)
    if match:
        candidates.insert(0, match.group(1))

    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            values = payload.get("concepts", [])
        else:
            values = payload
        if isinstance(values, list):
            return [str(value) for value in values if str(value).strip()]

    lines = re.split(r"[\n,]+", text)
    return [re.sub(r"^[\-\d\.\)\s]+", "", line).strip() for line in lines if line.strip()]


def embed_terms(terms: list[ConceptTerm], client: Any | None = None) -> list[list[float]]:
    client = client or _openai_client()
    response = client.embeddings.create(
        model=getattr(settings, "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        input=[term.label for term in terms],
    )
    ordered = sorted(response.data, key=lambda item: item.index)
    return [list(item.embedding) for item in ordered]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        raise GraphInputError("Embedding vectors must have matching dimensions.")
    dot = sum(left * right for left, right in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(value * value for value in a))
    norm_b = math.sqrt(sum(value * value for value in b))
    if not norm_a or not norm_b:
        return 0.0
    return dot / (norm_a * norm_b)


def generate_graph_payload(
    raw_input: str,
    *,
    title: str = "",
    expand: bool = False,
    client: Any | None = None,
) -> dict[str, Any]:
    user_terms = parse_concepts(raw_input)
    openai_client = client or _openai_client()
    terms = user_terms

    if expand:
        expanded_terms = expand_concepts(user_terms, client=openai_client)
        terms = dedupe_terms(user_terms + expanded_terms)
        if len(terms) > MAX_FINAL_CONCEPTS:
            terms = terms[:MAX_FINAL_CONCEPTS]

    embeddings = embed_terms(terms, client=openai_client)
    if len(embeddings) != len(terms):
        raise GraphInputError("Embedding response did not match the concept count.")

    edge_records = build_edge_records(embeddings)
    clusters = assign_clusters(len(terms), edge_records)
    node_records = build_node_records(terms, embeddings, clusters, edge_records)
    graph_json = build_graph_json(node_records, edge_records)

    model_metadata = {
        "embedding_model": getattr(settings, "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        "expansion_model": getattr(settings, "OPENAI_EXPANSION_MODEL", "gpt-5-mini") if expand else "",
        "threshold": DEFAULT_THRESHOLD,
        "top_k": DEFAULT_TOP_K,
        "input_count": len(user_terms),
        "expanded_count": max(0, len(terms) - len(user_terms)),
        "final_count": len(terms),
    }
    graph_json["meta"].update(model_metadata)

    return {
        "title": normalize_title(title),
        "raw_input": raw_input,
        "expand": expand,
        "model_metadata": model_metadata,
        "graph_json": graph_json,
        "node_records": node_records,
        "edge_records": edge_records,
    }


def build_edge_records(
    embeddings: list[list[float]],
    *,
    threshold: float = DEFAULT_THRESHOLD,
    top_k: int = DEFAULT_TOP_K,
) -> list[dict[str, Any]]:
    candidates: dict[int, list[tuple[int, float]]] = {index: [] for index in range(len(embeddings))}
    for source_index in range(len(embeddings)):
        for target_index in range(source_index + 1, len(embeddings)):
            similarity = cosine_similarity(embeddings[source_index], embeddings[target_index])
            if similarity < threshold:
                continue
            candidates[source_index].append((target_index, similarity))
            candidates[target_index].append((source_index, similarity))

    selected: dict[tuple[int, int], float] = {}
    for source_index, neighbors in candidates.items():
        neighbors.sort(key=lambda item: item[1], reverse=True)
        for target_index, similarity in neighbors[:top_k]:
            pair = tuple(sorted((source_index, target_index)))
            selected[pair] = max(selected.get(pair, similarity), similarity)

    return [
        {
            "source_index": source_index,
            "target_index": target_index,
            "similarity": round(similarity, 6),
            "weight": round(max(0.0, min(1.0, similarity)), 6),
        }
        for (source_index, target_index), similarity in sorted(
            selected.items(),
            key=lambda item: item[1],
            reverse=True,
        )
    ]


def assign_clusters(node_count: int, edge_records: list[dict[str, Any]]) -> list[int]:
    adjacency = {index: set() for index in range(node_count)}
    for edge in edge_records:
        source = edge["source_index"]
        target = edge["target_index"]
        adjacency[source].add(target)
        adjacency[target].add(source)

    clusters = [-1] * node_count
    cluster_id = 0
    for index in range(node_count):
        if clusters[index] != -1:
            continue
        stack = [index]
        clusters[index] = cluster_id
        while stack:
            current = stack.pop()
            for neighbor in adjacency[current]:
                if clusters[neighbor] == -1:
                    clusters[neighbor] = cluster_id
                    stack.append(neighbor)
        cluster_id += 1
    return clusters


def build_node_records(
    terms: list[ConceptTerm],
    embeddings: list[list[float]],
    clusters: list[int],
    edge_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    degree = {index: 0 for index in range(len(terms))}
    for edge in edge_records:
        degree[edge["source_index"]] += 1
        degree[edge["target_index"]] += 1

    node_count = max(1, len(terms))
    records = []
    for index, term in enumerate(terms):
        angle = (2 * math.pi * index) / node_count
        projection = {
            "x": round(math.cos(angle), 6),
            "y": round(math.sin(angle), 6),
        }
        records.append(
            {
                "index": index,
                "label": term.label,
                "normalized_label": term.normalized_label,
                "source_type": term.source_type,
                "embedding_vector": embeddings[index],
                "projection_metadata": projection,
                "cluster": clusters[index],
                "degree": degree[index],
            }
        )
    return records


def build_graph_json(
    node_records: list[dict[str, Any]],
    edge_records: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "nodes": [
            {
                "id": str(record["index"]),
                "label": record["label"],
                "source": record["source_type"],
                "cluster": record["cluster"],
                "degree": record["degree"],
                "x": record["projection_metadata"]["x"],
                "y": record["projection_metadata"]["y"],
            }
            for record in node_records
        ],
        "edges": [
            {
                "source": str(record["source_index"]),
                "target": str(record["target_index"]),
                "similarity": record["similarity"],
                "weight": record["weight"],
            }
            for record in edge_records
        ],
        "meta": {
            "node_count": len(node_records),
            "edge_count": len(edge_records),
            "threshold": DEFAULT_THRESHOLD,
            "top_k": DEFAULT_TOP_K,
        },
    }


def normalize_title(title: str) -> str:
    title = display_label(title)
    return title[:180] if title else DEFAULT_TITLE


@transaction.atomic
def create_map_draft(owner, *, title: str, raw_input: str, expand: bool = False) -> ConceptMap:
    draft = generate_graph_payload(raw_input, title=title, expand=expand)
    return ConceptMap.objects.create(
        owner=owner,
        draft_title=draft["title"],
        draft_raw_input=draft["raw_input"],
        draft_expand=draft["expand"],
        draft_model_metadata=draft["model_metadata"],
        draft_graph_json=draft["graph_json"],
        draft_node_records=draft["node_records"],
        draft_edge_records=draft["edge_records"],
        draft_updated_at=timezone.now(),
    )


@transaction.atomic
def update_map_draft(
    concept_map: ConceptMap,
    *,
    title: str,
    raw_input: str,
    expand: bool = False,
) -> ConceptMap:
    draft = generate_graph_payload(raw_input, title=title, expand=expand)
    concept_map.draft_title = draft["title"]
    concept_map.draft_raw_input = draft["raw_input"]
    concept_map.draft_expand = draft["expand"]
    concept_map.draft_model_metadata = draft["model_metadata"]
    concept_map.draft_graph_json = draft["graph_json"]
    concept_map.draft_node_records = draft["node_records"]
    concept_map.draft_edge_records = draft["edge_records"]
    concept_map.draft_updated_at = timezone.now()
    concept_map.save(
        update_fields=[
            "draft_title",
            "draft_raw_input",
            "draft_expand",
            "draft_model_metadata",
            "draft_graph_json",
            "draft_node_records",
            "draft_edge_records",
            "draft_updated_at",
            "updated_at",
        ]
    )
    return concept_map


@transaction.atomic
def publish_map(concept_map: ConceptMap) -> ConceptMapVersion:
    if not concept_map.draft_graph_json:
        raise GraphInputError("There is no draft to publish.")

    next_number = (
        ConceptMapVersion.objects.filter(concept_map=concept_map)
        .order_by("-version_number")
        .values_list("version_number", flat=True)
        .first()
        or 0
    ) + 1

    version = ConceptMapVersion.objects.create(
        concept_map=concept_map,
        version_number=next_number,
        title=concept_map.draft_title or DEFAULT_TITLE,
        raw_input=concept_map.draft_raw_input,
        expand=concept_map.draft_expand,
        model_metadata=concept_map.draft_model_metadata,
        graph_json=concept_map.draft_graph_json,
    )
    node_by_index = _create_version_nodes(version, concept_map.draft_node_records)
    _create_version_edges(version, concept_map.draft_edge_records, node_by_index)

    concept_map.latest_published_version = version
    concept_map.save(update_fields=["latest_published_version", "updated_at"])
    return version


def _create_version_nodes(version: ConceptMapVersion, node_records: list[dict[str, Any]]):
    nodes = [
        ConceptNode.objects.create(
            version=version,
            label=record["label"],
            normalized_label=record["normalized_label"],
            source_type=record["source_type"],
            embedding_vector=record["embedding_vector"],
            projection_metadata=record["projection_metadata"],
            cluster=record["cluster"],
        )
        for record in node_records
    ]
    return {record["index"]: node for record, node in zip(node_records, nodes, strict=True)}


def _create_version_edges(version, edge_records, node_by_index):
    ConceptEdge.objects.bulk_create(
        [
            ConceptEdge(
                version=version,
                source=node_by_index[record["source_index"]],
                target=node_by_index[record["target_index"]],
                similarity=record["similarity"],
                weight=record["weight"],
            )
            for record in edge_records
        ]
    )


@transaction.atomic
def fork_version(version: ConceptMapVersion, owner) -> ConceptMap:
    node_records = [
        {
            "index": index,
            "label": node.label,
            "normalized_label": node.normalized_label,
            "source_type": node.source_type,
            "embedding_vector": node.embedding_vector,
            "projection_metadata": node.projection_metadata,
            "cluster": node.cluster,
            "degree": _node_degree(node),
        }
        for index, node in enumerate(version.nodes.all().order_by("id"))
    ]
    node_index_by_id = {node.id: index for index, node in enumerate(version.nodes.all().order_by("id"))}
    edge_records = [
        {
            "source_index": node_index_by_id[edge.source_id],
            "target_index": node_index_by_id[edge.target_id],
            "similarity": edge.similarity,
            "weight": edge.weight,
        }
        for edge in version.edges.select_related("source", "target").all()
    ]
    title = f"{version.title} copy"
    return ConceptMap.objects.create(
        owner=owner,
        forked_from_version=version,
        draft_title=title[:180],
        draft_raw_input=version.raw_input,
        draft_expand=version.expand,
        draft_model_metadata=version.model_metadata,
        draft_graph_json=version.graph_json,
        draft_node_records=node_records,
        draft_edge_records=edge_records,
        draft_updated_at=timezone.now(),
    )


def _node_degree(node: ConceptNode) -> int:
    return node.outgoing_edges.count() + node.incoming_edges.count()


def latest_published_versions(limit: int = 20):
    return (
        ConceptMap.objects.filter(latest_published_version__isnull=False)
        .select_related("owner", "latest_published_version")
        .order_by(F("latest_published_version__published_at").desc(nulls_last=True))[:limit]
    )


def map_of_day_version(date=None) -> ConceptMapVersion | None:
    date = date or timezone.localdate()
    selection = (
        MapOfDaySelection.objects.filter(date=date)
        .select_related("version", "version__concept_map", "version__concept_map__owner")
        .first()
    )
    if selection:
        return selection.version

    concept_map = latest_published_versions(limit=1).first()
    return concept_map.latest_published_version if concept_map else None


def version_payload(version: ConceptMapVersion, request_user=None) -> dict[str, Any]:
    concept_map = version.concept_map
    is_owner = bool(request_user and request_user.is_authenticated and concept_map.owner_id == request_user.id)
    return {
        "public_id": str(concept_map.public_id),
        "version": version.version_number,
        "title": version.title,
        "owner": _owner_payload(concept_map.owner),
        "published_at": version.published_at.isoformat(),
        "is_owner": is_owner,
        "is_latest": concept_map.latest_published_version_id == version.id,
        "forked_from": _fork_payload(concept_map.forked_from_version),
        "graph": version.graph_json,
        "meta": version.model_metadata,
    }


def draft_payload(concept_map: ConceptMap, request_user=None) -> dict[str, Any]:
    is_owner = bool(request_user and request_user.is_authenticated and concept_map.owner_id == request_user.id)
    return {
        "public_id": str(concept_map.public_id),
        "title": concept_map.draft_title or DEFAULT_TITLE,
        "owner": _owner_payload(concept_map.owner),
        "is_owner": is_owner,
        "has_unpublished_changes": concept_map.has_unpublished_changes,
        "graph": concept_map.draft_graph_json,
        "meta": concept_map.draft_model_metadata,
    }


def map_payload(concept_map: ConceptMap, request_user=None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "public_id": str(concept_map.public_id),
        "owner": _owner_payload(concept_map.owner),
        "latest_version": None,
        "draft": None,
        "forked_from": _fork_payload(concept_map.forked_from_version),
    }
    if concept_map.latest_published_version_id:
        payload["latest_version"] = version_payload(concept_map.latest_published_version, request_user)
    if request_user and request_user.is_authenticated and concept_map.owner_id == request_user.id:
        payload["draft"] = draft_payload(concept_map, request_user)
    return payload


def _owner_payload(user):
    profile = getattr(user, "profile", None)
    return {
        "username": user.get_username(),
        "display_name": profile.public_name if profile else user.get_username(),
    }


def _fork_payload(version: ConceptMapVersion | None):
    if not version:
        return None
    return {
        "public_id": str(version.concept_map.public_id),
        "version": version.version_number,
        "title": version.title,
    }
