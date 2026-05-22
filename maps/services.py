import json
import math
import re
from dataclasses import dataclass, replace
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
DEFAULT_EXPANSION_MIN = 3
DEFAULT_EXPANSION_MAX = 8
DEFAULT_RELATIONSHIP_MODE = "clustered"
DEFAULT_SET_ELEMENT_COUNT = 12
MAX_FINAL_CONCEPTS = 80
MIN_CONCEPTS = 2
ALL_PAIR_DISTANCE_LAYOUT = "all_pair_cosine_distance"
SPARSE_EDGE_FALLBACK_LAYOUT = "sparse_edge_fallback"

RELATIONSHIP_MODES = {
    "clustered": {
        "label": "Clustered",
        "threshold": 0.42,
        "top_k": 3,
        "weight_curve": "square",
    },
    "balanced": {
        "label": "Balanced",
        "threshold": DEFAULT_THRESHOLD,
        "top_k": DEFAULT_TOP_K,
        "weight_curve": "linear",
    },
    "broad": {
        "label": "Broad",
        "threshold": 0.28,
        "top_k": 5,
        "weight_curve": "sqrt",
    },
}


class GraphInputError(ValueError):
    pass


class OpenAISetupError(RuntimeError):
    pass


@dataclass(frozen=True)
class ConceptTerm:
    label: str
    normalized_label: str
    source_type: str
    description: str = ""


@dataclass(frozen=True)
class ExpansionResult:
    expanded_terms: list[ConceptTerm]
    descriptions_by_normalized_label: dict[str, str]


@dataclass(frozen=True)
class SeedInterpretation:
    input_type: str
    title: str
    relationship_mode: str
    terms: list[ConceptTerm]


def normalize_label(value: str) -> str:
    return " ".join(value.strip().split()).casefold()


def display_label(value: str) -> str:
    return " ".join(value.strip().split())


def clean_label(value: str) -> str:
    return display_label(value)[:180]


def clean_description(value: str) -> str:
    return display_label(value)[:240]


def parse_concepts(raw_input: str) -> list[ConceptTerm]:
    parts = re.split(r"[\n,]+", raw_input or "")
    seen: set[str] = set()
    concepts: list[ConceptTerm] = []

    for part in parts:
        label = clean_label(part)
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


def validate_term_count(terms: list[ConceptTerm]) -> None:
    if len(terms) < MIN_CONCEPTS:
        raise GraphInputError("Use at least two unique elements.")
    if len(terms) > MAX_FINAL_CONCEPTS:
        raise GraphInputError(f"Use {MAX_FINAL_CONCEPTS} or fewer unique elements.")


def dedupe_terms(terms: list[ConceptTerm]) -> list[ConceptTerm]:
    seen: set[str] = set()
    deduped: list[ConceptTerm] = []
    for term in terms:
        if term.normalized_label in seen:
            continue
        seen.add(term.normalized_label)
        deduped.append(term)
    return deduped


def normalize_relationship_mode(value: str | None) -> str:
    mode = normalize_label(value or DEFAULT_RELATIONSHIP_MODE)
    return mode if mode in RELATIONSHIP_MODES else DEFAULT_RELATIONSHIP_MODE


def relationship_mode_options() -> list[dict[str, str]]:
    return [
        {"value": value, "label": mode_settings["label"]}
        for value, mode_settings in RELATIONSHIP_MODES.items()
    ]


def relationship_mode_settings(value: str | None) -> dict[str, Any]:
    mode = normalize_relationship_mode(value)
    return RELATIONSHIP_MODES[mode]


def _openai_client():
    api_key = getattr(settings, "OPENAI_API_KEY", "")
    if not api_key:
        raise OpenAISetupError("OPENAI_API_KEY is required to generate maps.")

    from openai import OpenAI

    return OpenAI(api_key=api_key)


def interpret_seed(seed: str, client: Any | None = None) -> SeedInterpretation:
    seed = (seed or "").strip()
    if not seed:
        raise GraphInputError("Describe a set or enter at least two concepts.")

    client = client or _openai_client()
    response = client.responses.create(
        model=getattr(settings, "OPENAI_EXPANSION_MODEL", "gpt-5-mini"),
        instructions=(
            "Interpret a user's map creation input for a semantic network draft. "
            "Classify the input as either an explicit concept list or a set description. "
            "If it is a list, preserve the user's concept labels exactly and provide private embedding-helper descriptions. "
            f"If it is a set description, generate about {DEFAULT_SET_ELEMENT_COUNT} representative elements. "
            "Choose the best relationship_mode from clustered, balanced, or broad. "
            "Infer each label's intended meaning from the seed and neighboring elements; for ambiguous labels, "
            "choose the sense that best fits the map context, such as spider as an arthropod animal in an "
            "animal context or web crawler in a web technology context. Return only concise, concrete map elements."
        ),
        input=json.dumps(
            {
                "seed": seed,
                "target_set_element_count": DEFAULT_SET_ELEMENT_COUNT,
                "min_elements": MIN_CONCEPTS,
                "max_elements": MAX_FINAL_CONCEPTS,
                "relationship_modes": list(RELATIONSHIP_MODES.keys()),
            },
            ensure_ascii=False,
        ),
        max_output_tokens=2500,
        reasoning={"effort": "minimal"},
        store=False,
        text={
            "verbosity": "low",
            "format": {
                "type": "json_schema",
                "name": "map_seed_interpretation",
                "strict": True,
                "schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["input_type", "title", "relationship_mode", "elements"],
                    "properties": {
                        "input_type": {
                            "type": "string",
                            "enum": ["list", "set_description"],
                        },
                        "title": {"type": "string"},
                        "relationship_mode": {
                            "type": "string",
                            "enum": list(RELATIONSHIP_MODES.keys()),
                        },
                        "elements": {
                            "type": "array",
                            "items": _concept_schema(),
                        },
                    },
                },
            },
        },
    )
    payload = _load_expansion_json(getattr(response, "output_text", "") or "")
    if not isinstance(payload, dict):
        payload = {}

    input_type = normalize_label(str(payload.get("input_type") or ""))
    if input_type not in {"list", "set_description"}:
        input_type = "list" if _seed_looks_like_list(seed) else "set_description"

    entries = _coerce_entry_list(payload.get("elements") or payload.get("concepts") or [])
    if input_type == "list":
        terms = _terms_from_seed_list(seed, entries)
    else:
        terms = _terms_from_entries(entries, source_type=ConceptNode.SOURCE_AI_EXPANDED)
        if len(terms) < MIN_CONCEPTS:
            try:
                terms = _terms_from_seed_list(seed, entries)
                input_type = "list"
            except GraphInputError:
                pass

    validate_term_count(terms)
    title = normalize_title(str(payload.get("title") or ""))
    if title == DEFAULT_TITLE:
        title = fallback_title_from_terms(terms)
    return SeedInterpretation(
        input_type=input_type,
        title=title,
        relationship_mode=normalize_relationship_mode(str(payload.get("relationship_mode") or "")),
        terms=terms,
    )


def _seed_looks_like_list(seed: str) -> bool:
    return len([part for part in re.split(r"[\n,;]+", seed) if display_label(part)]) >= MIN_CONCEPTS


def _terms_from_seed_list(seed: str, entries: list[Any]) -> list[ConceptTerm]:
    descriptions = _descriptions_from_entries(entries)
    try:
        parsed_terms = parse_concepts(seed)
    except GraphInputError:
        parsed_terms = _terms_from_entries(entries, source_type=ConceptNode.SOURCE_USER)

    return [
        replace(term, description=descriptions.get(term.normalized_label, term.description))
        for term in parsed_terms
    ]


def _terms_from_entries(entries: list[Any], *, source_type: str) -> list[ConceptTerm]:
    terms: list[ConceptTerm] = []
    for entry in entries:
        label = clean_label(_entry_label(entry))
        if not label:
            continue
        terms.append(
            ConceptTerm(
                label=label,
                normalized_label=normalize_label(label),
                source_type=normalize_source_type(source_type),
                description=clean_description(_entry_description(entry)),
            )
        )
    return dedupe_terms(terms)


def _descriptions_from_entries(entries: list[Any]) -> dict[str, str]:
    descriptions = {}
    for entry in entries:
        label = clean_label(_entry_label(entry))
        description = clean_description(_entry_description(entry))
        if label and description:
            descriptions[normalize_label(label)] = description
    return descriptions


def describe_terms_context(
    terms: list[ConceptTerm],
    *,
    relationship_mode: str = DEFAULT_RELATIONSHIP_MODE,
    client: Any | None = None,
) -> tuple[str, list[ConceptTerm]]:
    validate_term_count(dedupe_terms(terms))
    client = client or _openai_client()
    response = client.responses.create(
        model=getattr(settings, "OPENAI_EXPANSION_MODEL", "gpt-5-mini"),
        instructions=(
            "Prepare an editable semantic network draft from a fixed element list. "
            "Do not add, remove, rename, or reorder elements. "
            "Generate a concise map title and private embedding-helper descriptions for each element. "
            "Descriptions are not shown to users; they only disambiguate labels before embeddings are created. "
            "Infer each label's intended meaning from the full element list. For ambiguous labels, choose the "
            "sense that best fits the map context, such as spider as an arthropod animal in an animal context "
            "or web crawler in a web technology context. Use the selected relationship mode only as context "
            "for the title and descriptions."
        ),
        input=json.dumps(
            {
                "relationship_mode": normalize_relationship_mode(relationship_mode),
                "elements": [
                    {"label": term.label, "description": term.description}
                    for term in terms
                ],
            },
            ensure_ascii=False,
        ),
        max_output_tokens=2200,
        reasoning={"effort": "minimal"},
        store=False,
        text={
            "verbosity": "low",
            "format": {
                "type": "json_schema",
                "name": "draft_element_descriptions",
                "strict": True,
                "schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["title", "elements"],
                    "properties": {
                        "title": {"type": "string"},
                        "elements": {
                            "type": "array",
                            "items": _concept_schema(),
                        },
                    },
                },
            },
        },
    )
    payload = _load_expansion_json(getattr(response, "output_text", "") or "")
    if not isinstance(payload, dict):
        payload = {}

    descriptions = _descriptions_from_entries(_coerce_entry_list(payload.get("elements") or []))
    described_terms = [
        replace(term, description=descriptions.get(term.normalized_label, term.description))
        for term in terms
    ]
    title = normalize_title(str(payload.get("title") or ""))
    if title == DEFAULT_TITLE:
        title = fallback_title_from_terms(described_terms)
    return title, described_terms


def expand_concepts(user_terms: list[ConceptTerm], client: Any | None = None) -> list[ConceptTerm]:
    return expand_concept_context(user_terms, client=client).expanded_terms


def expand_concept_context(user_terms: list[ConceptTerm], client: Any | None = None) -> ExpansionResult:
    client = client or _openai_client()
    labels = [term.label for term in user_terms]
    target_count = min(DEFAULT_EXPANSION_MAX, max(DEFAULT_EXPANSION_MIN, len(user_terms)))
    response = client.responses.create(
        model=getattr(settings, "OPENAI_EXPANSION_MODEL", "gpt-5-mini"),
        instructions=(
            "Generate semantic context for a network map. "
            "For each input concept, provide a private embedding-helper definition that disambiguates the intended meaning. "
            f"Then generate exactly {target_count} related concepts that fit the same semantic field but are not already present. "
            "Infer ambiguous meanings from the full input set, such as spider as an arthropod animal in an animal "
            "context or web crawler in a web technology context. Use concise labels and short dictionary-style descriptions."
        ),
        input=json.dumps({"concepts": labels, "new_concept_count": target_count}, ensure_ascii=False),
        max_output_tokens=1200,
        reasoning={"effort": "minimal"},
        store=False,
        text={
            "verbosity": "low",
            "format": {
                "type": "json_schema",
                "name": "concept_expansion",
                "strict": True,
                "schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["input_concepts", "concepts"],
                    "properties": {
                        "input_concepts": {
                            "type": "array",
                            "items": _concept_schema(),
                        },
                        "concepts": {
                            "type": "array",
                            "items": _concept_schema(),
                        },
                    },
                },
            },
        },
    )
    text = getattr(response, "output_text", "") or ""
    input_entries, generated_entries = _parse_expansion_payload(text)

    descriptions_by_normalized_label: dict[str, str] = {}
    for entry in input_entries + generated_entries:
        label = _entry_label(entry)
        description = _entry_description(entry)
        if label and description:
            descriptions_by_normalized_label[normalize_label(label)] = display_label(description)[:240]

    expanded: list[ConceptTerm] = []
    existing = {term.normalized_label for term in user_terms}
    for entry in generated_entries:
        label = _entry_label(entry)
        label = display_label(label)
        if not label:
            continue
        normalized_label = normalize_label(label)
        if normalized_label in existing:
            continue
        existing.add(normalized_label)
        expanded.append(
            ConceptTerm(
                label=label,
                normalized_label=normalized_label,
                source_type=ConceptNode.SOURCE_AI_EXPANDED,
                description=descriptions_by_normalized_label.get(normalized_label, ""),
            )
        )
        if len(expanded) >= target_count:
            break
    return ExpansionResult(expanded, descriptions_by_normalized_label)


def _concept_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["label", "description"],
        "properties": {
            "label": {"type": "string"},
            "description": {"type": "string"},
        },
    }


def _parse_expansion_payload(text: str) -> tuple[list[Any], list[Any]]:
    payload = _load_expansion_json(text)
    if isinstance(payload, dict):
        input_values = payload.get("input_concepts", [])
        concept_values = payload.get("concepts", [])
        return _coerce_entry_list(input_values), _coerce_entry_list(concept_values)
    if isinstance(payload, list):
        return [], _coerce_entry_list(payload)
    return [], [{"label": label, "description": ""} for label in _parse_expansion_text(text)]


def _load_expansion_json(text: str) -> Any | None:
    if not text:
        return None

    candidates = [text.strip()]
    match = re.search(r"(\{.*\}|\[.*\])", text, flags=re.DOTALL)
    if match:
        candidates.insert(0, match.group(1))

    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        return payload

    return None


def _coerce_entry_list(values: Any) -> list[Any]:
    if isinstance(values, list):
        return [value for value in values if _entry_label(value)]
    return []


def _entry_label(entry: Any) -> str:
    if isinstance(entry, dict):
        value = entry.get("label") or entry.get("concept") or entry.get("term") or entry.get("name")
    else:
        value = entry
    return str(value).strip() if value is not None else ""


def _entry_description(entry: Any) -> str:
    if not isinstance(entry, dict):
        return ""
    value = entry.get("description") or entry.get("definition") or entry.get("gloss") or ""
    return str(value).strip()


def _parse_expansion_text(text: str) -> list[str]:
    payload = _load_expansion_json(text)
    if isinstance(payload, dict):
        values = payload.get("concepts", [])
        return [_entry_label(value) for value in _coerce_entry_list(values)]
    if isinstance(payload, list):
        return [_entry_label(value) for value in _coerce_entry_list(payload)]

    quoted_values = [
        value.strip()
        for value in re.findall(r'"([^"]{2,180})"', text)
        if value.strip() not in {"concepts", "input_concepts", "label", "description"}
    ]
    if quoted_values:
        return quoted_values

    lines = re.split(r"[\n,]+", text)
    return [
        re.sub(r"^[\-\d\.\)\s]+", "", line).strip().strip("\"'[]{}")
        for line in lines
        if line.strip()
    ]


def embed_terms(terms: list[ConceptTerm], client: Any | None = None) -> list[list[float]]:
    client = client or _openai_client()
    response = client.embeddings.create(
        model=getattr(settings, "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        input=[embedding_input(term) for term in terms],
    )
    ordered = sorted(response.data, key=lambda item: item.index)
    return [list(item.embedding) for item in ordered]


def embedding_input(term: ConceptTerm) -> str:
    if term.description:
        return f"{term.label}: {term.description}"
    return term.label


def apply_descriptions(
    terms: list[ConceptTerm],
    descriptions_by_normalized_label: dict[str, str],
) -> list[ConceptTerm]:
    described_terms = []
    for term in terms:
        description = descriptions_by_normalized_label.get(term.normalized_label, term.description)
        described_terms.append(replace(term, description=description))
    return described_terms


def normalize_source_type(value: str | None) -> str:
    if value == ConceptNode.SOURCE_AI_EXPANDED:
        return ConceptNode.SOURCE_AI_EXPANDED
    return ConceptNode.SOURCE_USER


def terms_from_element_payload(
    labels: list[str],
    descriptions: list[str] | None = None,
    source_types: list[str] | None = None,
) -> list[ConceptTerm]:
    descriptions = descriptions or []
    source_types = source_types or []
    terms: list[ConceptTerm] = []
    for index, raw_label in enumerate(labels):
        label = clean_label(raw_label)
        if not label:
            continue
        description = clean_description(descriptions[index]) if index < len(descriptions) else ""
        source_type = normalize_source_type(source_types[index]) if index < len(source_types) else ConceptNode.SOURCE_USER
        terms.append(
            ConceptTerm(
                label=label,
                normalized_label=normalize_label(label),
                source_type=source_type,
                description=description,
            )
        )
    terms = dedupe_terms(terms)
    validate_term_count(terms)
    return terms


def raw_input_from_terms(terms: list[ConceptTerm]) -> str:
    return "\n".join(term.label for term in terms)


def raw_input_from_node_records(node_records: list[dict[str, Any]]) -> str:
    return "\n".join(str(record.get("label", "")).strip() for record in node_records if record.get("label"))


def fallback_title_from_terms(terms: list[ConceptTerm]) -> str:
    labels = [term.label for term in terms[:3]]
    if not labels:
        return DEFAULT_TITLE
    if len(labels) == 1:
        return normalize_title(f"{labels[0]} Map")
    return normalize_title(f"{', '.join(labels)} Map")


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
    relationship_mode: str = DEFAULT_RELATIONSHIP_MODE,
    client: Any | None = None,
) -> dict[str, Any]:
    user_terms = parse_concepts(raw_input)
    openai_client = client or _openai_client()
    terms = user_terms
    mode = normalize_relationship_mode(relationship_mode)

    if expand:
        expansion = expand_concept_context(user_terms, client=openai_client)
        expanded_terms = expansion.expanded_terms
        user_terms = apply_descriptions(user_terms, expansion.descriptions_by_normalized_label)
        terms = dedupe_terms(user_terms + expanded_terms)
        if len(terms) > MAX_FINAL_CONCEPTS:
            terms = terms[:MAX_FINAL_CONCEPTS]

    return generate_graph_payload_from_terms(
        terms,
        title=title,
        raw_input=raw_input,
        relationship_mode=mode,
        input_count=len(user_terms),
        expanded_count=max(0, len(terms) - len(user_terms)),
        expansion_model_used=expand,
        client=openai_client,
    )


def generate_graph_payload_from_terms(
    terms: list[ConceptTerm],
    *,
    title: str,
    raw_input: str,
    relationship_mode: str = DEFAULT_RELATIONSHIP_MODE,
    input_count: int | None = None,
    expanded_count: int = 0,
    expansion_model_used: bool = False,
    input_type: str = "",
    generation_source: str = "",
    client: Any | None = None,
) -> dict[str, Any]:
    terms = dedupe_terms(terms)
    validate_term_count(terms)
    openai_client = client or _openai_client()
    mode = normalize_relationship_mode(relationship_mode)
    mode_settings = relationship_mode_settings(mode)

    embeddings = embed_terms(terms, client=openai_client)
    if len(embeddings) != len(terms):
        raise GraphInputError("Embedding response did not match the concept count.")

    edge_records = build_edge_records(
        embeddings,
        threshold=mode_settings["threshold"],
        top_k=mode_settings["top_k"],
        weight_curve=mode_settings["weight_curve"],
    )
    distance_records = build_distance_records(embeddings)
    clusters = assign_clusters(len(terms), edge_records)
    node_records = build_node_records(terms, embeddings, clusters, edge_records)
    graph_json = build_graph_json(
        node_records,
        edge_records,
        distance_records,
        threshold=mode_settings["threshold"],
        top_k=mode_settings["top_k"],
    )

    model_metadata = {
        "embedding_model": getattr(settings, "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        "expansion_model": getattr(settings, "OPENAI_EXPANSION_MODEL", "gpt-5-mini") if expansion_model_used else "",
        "generation_model": getattr(settings, "OPENAI_EXPANSION_MODEL", "gpt-5-mini") if generation_source else "",
        "relationship_mode": mode,
        "relationship_mode_label": mode_settings["label"],
        "threshold": mode_settings["threshold"],
        "top_k": mode_settings["top_k"],
        "weight_curve": mode_settings["weight_curve"],
        "input_count": len(terms) if input_count is None else input_count,
        "expanded_count": expanded_count,
        "final_count": len(terms),
        "described_count": len([term for term in terms if term.description]),
    }
    if input_type:
        model_metadata["input_type"] = input_type
    if generation_source:
        model_metadata["generation_source"] = generation_source
    graph_json["meta"].update(model_metadata)

    return {
        "title": normalize_title(title),
        "raw_input": raw_input,
        "expand": expansion_model_used,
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
    weight_curve: str = "linear",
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
            "weight": round(relationship_weight(similarity, weight_curve), 6),
        }
        for (source_index, target_index), similarity in sorted(
            selected.items(),
            key=lambda item: item[1],
            reverse=True,
        )
    ]


def build_distance_records(embeddings: list[list[float]]) -> list[dict[str, Any]]:
    records = []
    for source_index in range(len(embeddings)):
        for target_index in range(source_index + 1, len(embeddings)):
            similarity = cosine_similarity(embeddings[source_index], embeddings[target_index])
            records.append(
                {
                    "source_index": source_index,
                    "target_index": target_index,
                    "similarity": round(similarity, 6),
                    "distance": round(1 - similarity, 6),
                }
            )
    return records


def relationship_weight(similarity: float, weight_curve: str = "linear") -> float:
    similarity = max(0.0, min(1.0, similarity))
    if weight_curve == "square":
        return similarity * similarity
    if weight_curve == "sqrt":
        return math.sqrt(similarity)
    return similarity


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
        if term.description:
            projection["description"] = term.description
        records.append(
            {
                "index": index,
                "label": term.label,
                "normalized_label": term.normalized_label,
                "source_type": term.source_type,
                "description": term.description,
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
    distance_records: list[dict[str, Any]],
    *,
    threshold: float = DEFAULT_THRESHOLD,
    top_k: int = DEFAULT_TOP_K,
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
        "distances": [
            {
                "source": str(record["source_index"]),
                "target": str(record["target_index"]),
                "similarity": record["similarity"],
                "distance": record["distance"],
            }
            for record in distance_records
        ],
        "meta": {
            "node_count": len(node_records),
            "edge_count": len(edge_records),
            "distance_count": len(distance_records),
            "layout_model": ALL_PAIR_DISTANCE_LAYOUT,
            "threshold": threshold,
            "top_k": top_k,
        },
    }


def graph_json_with_distances(
    graph_json: dict[str, Any] | None,
    node_records: list[dict[str, Any]] | None = None,
    *,
    include_descriptions: bool = False,
) -> dict[str, Any]:
    payload = dict(graph_json or {})
    payload["nodes"] = _graph_nodes_for_payload(
        list(payload.get("nodes") or []),
        node_records or [],
        include_descriptions=include_descriptions,
    )
    payload["edges"] = list(payload.get("edges") or [])
    payload["meta"] = dict(payload.get("meta") or {})

    if isinstance(payload.get("distances"), list) and payload["distances"]:
        payload["meta"].setdefault("distance_count", len(payload["distances"]))
        payload["meta"].setdefault("layout_model", ALL_PAIR_DISTANCE_LAYOUT)
        return payload

    embeddings = [
        record.get("embedding_vector")
        for record in (node_records or [])
        if isinstance(record.get("embedding_vector"), list)
    ]
    if payload["nodes"] and len(embeddings) == len(payload["nodes"]):
        distance_records = build_distance_records(embeddings)
        payload["distances"] = [
            {
                "source": str(record["source_index"]),
                "target": str(record["target_index"]),
                "similarity": record["similarity"],
                "distance": record["distance"],
            }
            for record in distance_records
        ]
        payload["meta"]["distance_count"] = len(distance_records)
        payload["meta"]["layout_model"] = ALL_PAIR_DISTANCE_LAYOUT
        return payload

    payload.setdefault("distances", [])
    payload["meta"].setdefault("distance_count", len(payload["distances"]))
    payload["meta"].setdefault("layout_model", SPARSE_EDGE_FALLBACK_LAYOUT)
    return payload


def _graph_nodes_for_payload(
    graph_nodes: list[Any],
    node_records: list[dict[str, Any]],
    *,
    include_descriptions: bool = False,
) -> list[dict[str, Any]]:
    nodes = [_public_graph_node(node) for node in graph_nodes]
    if not include_descriptions:
        return nodes

    records_by_index = {
        str(record.get("index", index)): record
        for index, record in enumerate(node_records)
        if isinstance(record, dict)
    }
    for index, node in enumerate(nodes):
        record = records_by_index.get(str(node.get("id"))) or records_by_index.get(str(index))
        description = (record or {}).get("description", "")
        if description:
            node["description"] = str(description)
    return nodes


def _public_graph_node(node: Any) -> dict[str, Any]:
    if not isinstance(node, dict):
        return {}
    payload = dict(node)
    payload.pop("description", None)
    return payload


def graph_json_for_version(version: ConceptMapVersion) -> dict[str, Any]:
    node_records = [
        {
            "index": index,
            "embedding_vector": node.embedding_vector,
            "description": node.projection_metadata.get("description", ""),
        }
        for index, node in enumerate(version.nodes.all().order_by("id"))
    ]
    return graph_json_with_distances(version.graph_json, node_records, include_descriptions=True)


def normalize_title(title: str) -> str:
    title = display_label(title)
    return title[:180] if title else DEFAULT_TITLE


@transaction.atomic
def create_map_draft_from_seed(owner, *, seed: str) -> ConceptMap:
    draft = generate_seed_draft(seed)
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


def generate_seed_draft(seed: str, client: Any | None = None) -> dict[str, Any]:
    openai_client = client or _openai_client()
    interpretation = interpret_seed(seed, client=openai_client)
    source_input_count = len(
        [term for term in interpretation.terms if term.source_type == ConceptNode.SOURCE_USER]
    )
    expanded_count = max(0, len(interpretation.terms) - source_input_count)
    return generate_graph_payload_from_terms(
        interpretation.terms,
        title=interpretation.title,
        raw_input=seed,
        relationship_mode=interpretation.relationship_mode,
        input_count=source_input_count,
        expanded_count=expanded_count,
        expansion_model_used=expanded_count > 0,
        input_type=interpretation.input_type,
        generation_source="ai_seed",
        client=openai_client,
    )


@transaction.atomic
def create_map_draft(
    owner,
    *,
    title: str,
    raw_input: str,
    expand: bool = False,
    relationship_mode: str = DEFAULT_RELATIONSHIP_MODE,
) -> ConceptMap:
    draft = generate_graph_payload(
        raw_input,
        title=title,
        expand=expand,
        relationship_mode=relationship_mode,
    )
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
def update_map_draft_from_seed(concept_map: ConceptMap, *, seed: str) -> ConceptMap:
    draft = generate_seed_draft(seed)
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
def update_map_draft_from_terms(
    concept_map: ConceptMap,
    *,
    terms: list[ConceptTerm],
    relationship_mode: str = DEFAULT_RELATIONSHIP_MODE,
    expand_with_ai: bool = False,
) -> ConceptMap:
    openai_client = _openai_client()
    terms = dedupe_terms(terms)
    validate_term_count(terms)
    expanded_count = 0

    if expand_with_ai and len(terms) < MAX_FINAL_CONCEPTS:
        expansion = expand_concept_context(terms, client=openai_client)
        terms = apply_descriptions(terms, expansion.descriptions_by_normalized_label)
        before_count = len(terms)
        terms = dedupe_terms(terms + expansion.expanded_terms)
        if len(terms) > MAX_FINAL_CONCEPTS:
            terms = terms[:MAX_FINAL_CONCEPTS]
        expanded_count = max(0, len(terms) - before_count)

    mode = normalize_relationship_mode(relationship_mode)
    title, described_terms = describe_terms_context(terms, relationship_mode=mode, client=openai_client)
    draft = generate_graph_payload_from_terms(
        described_terms,
        title=title,
        raw_input=raw_input_from_terms(described_terms),
        relationship_mode=mode,
        input_count=max(0, len(described_terms) - expanded_count),
        expanded_count=expanded_count,
        expansion_model_used=expand_with_ai,
        input_type="list",
        generation_source="draft_sidebar",
        client=openai_client,
    )
    concept_map.draft_title = draft["title"]
    concept_map.draft_raw_input = draft["raw_input"]
    concept_map.draft_expand = expand_with_ai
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
def remove_map_draft_element(concept_map: ConceptMap, *, element_index: int) -> ConceptMap:
    node_records = [dict(record) for record in (concept_map.draft_node_records or [])]
    if element_index < 0 or element_index >= len(node_records):
        raise GraphInputError("Item not found.")
    if len(node_records) <= MIN_CONCEPTS:
        raise GraphInputError("A map needs at least two items.")

    index_map: dict[int, int] = {}
    remaining_records: list[dict[str, Any]] = []
    for old_index, record in enumerate(node_records):
        if old_index == element_index:
            continue
        new_index = len(remaining_records)
        index_map[old_index] = new_index
        record["index"] = new_index
        remaining_records.append(record)

    remaining_edges: list[dict[str, Any]] = []
    for edge in concept_map.draft_edge_records or []:
        source_index = int(edge.get("source_index", -1))
        target_index = int(edge.get("target_index", -1))
        if source_index not in index_map or target_index not in index_map:
            continue
        edge_record = dict(edge)
        edge_record["source_index"] = index_map[source_index]
        edge_record["target_index"] = index_map[target_index]
        remaining_edges.append(edge_record)

    _refresh_node_degrees(remaining_records, remaining_edges)
    embeddings = _embeddings_from_node_records(remaining_records)
    distance_records = build_distance_records(embeddings) if len(embeddings) == len(remaining_records) else []
    model_metadata = _draft_metadata_after_local_item_change(concept_map, remaining_records)
    graph_json = build_graph_json(
        remaining_records,
        remaining_edges,
        distance_records,
        threshold=float(model_metadata.get("threshold") or DEFAULT_THRESHOLD),
        top_k=int(model_metadata.get("top_k") or DEFAULT_TOP_K),
    )
    graph_json["meta"].update(model_metadata)

    concept_map.draft_raw_input = raw_input_from_node_records(remaining_records)
    concept_map.draft_model_metadata = model_metadata
    concept_map.draft_graph_json = graph_json
    concept_map.draft_node_records = remaining_records
    concept_map.draft_edge_records = remaining_edges
    concept_map.draft_updated_at = timezone.now()
    concept_map.save(
        update_fields=[
            "draft_raw_input",
            "draft_model_metadata",
            "draft_graph_json",
            "draft_node_records",
            "draft_edge_records",
            "draft_updated_at",
            "updated_at",
        ]
    )
    return concept_map


def _refresh_node_degrees(
    node_records: list[dict[str, Any]],
    edge_records: list[dict[str, Any]],
) -> None:
    degree = {index: 0 for index in range(len(node_records))}
    for edge in edge_records:
        degree[edge["source_index"]] += 1
        degree[edge["target_index"]] += 1
    for index, record in enumerate(node_records):
        record["degree"] = degree[index]


def _embeddings_from_node_records(node_records: list[dict[str, Any]]) -> list[list[float]]:
    embeddings = []
    for record in node_records:
        embedding = record.get("embedding_vector")
        if not isinstance(embedding, list):
            return []
        embeddings.append(embedding)
    return embeddings


def _draft_metadata_after_local_item_change(
    concept_map: ConceptMap,
    node_records: list[dict[str, Any]],
) -> dict[str, Any]:
    metadata = dict(concept_map.draft_model_metadata or {})
    mode = normalize_relationship_mode(metadata.get("relationship_mode"))
    mode_settings = relationship_mode_settings(mode)
    input_count = len(
        [record for record in node_records if record.get("source_type") == ConceptNode.SOURCE_USER]
    )
    metadata.update(
        {
            "relationship_mode": mode,
            "relationship_mode_label": mode_settings["label"],
            "threshold": metadata.get("threshold", mode_settings["threshold"]),
            "top_k": metadata.get("top_k", mode_settings["top_k"]),
            "weight_curve": metadata.get("weight_curve", mode_settings["weight_curve"]),
            "input_count": input_count,
            "expanded_count": max(0, len(node_records) - input_count),
            "final_count": len(node_records),
            "described_count": len([record for record in node_records if record.get("description")]),
        }
    )
    return metadata


@transaction.atomic
def update_map_draft_title(concept_map: ConceptMap, *, title: str) -> ConceptMap:
    concept_map.draft_title = normalize_title(title)
    concept_map.draft_updated_at = timezone.now()
    concept_map.save(
        update_fields=[
            "draft_title",
            "draft_updated_at",
            "updated_at",
        ]
    )
    return concept_map


@transaction.atomic
def update_map_draft(
    concept_map: ConceptMap,
    *,
    title: str,
    raw_input: str,
    expand: bool = False,
    relationship_mode: str = DEFAULT_RELATIONSHIP_MODE,
) -> ConceptMap:
    draft = generate_graph_payload(
        raw_input,
        title=title,
        expand=expand,
        relationship_mode=relationship_mode,
    )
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
            projection_metadata=_node_projection_metadata(record),
            cluster=record["cluster"],
        )
        for record in node_records
    ]
    return {record["index"]: node for record, node in zip(node_records, nodes, strict=True)}


def _node_projection_metadata(record: dict[str, Any]) -> dict[str, Any]:
    projection_metadata = dict(record["projection_metadata"])
    if record.get("description"):
        projection_metadata.setdefault("description", record["description"])
    return projection_metadata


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
    version_nodes = list(version.nodes.all().order_by("id"))
    node_records = [
        {
            "index": index,
            "label": node.label,
            "normalized_label": node.normalized_label,
            "source_type": node.source_type,
            "embedding_vector": node.embedding_vector,
            "projection_metadata": node.projection_metadata,
            "description": node.projection_metadata.get("description", ""),
            "cluster": node.cluster,
            "degree": _node_degree(node),
        }
        for index, node in enumerate(version_nodes)
    ]
    node_index_by_id = {node.id: index for index, node in enumerate(version_nodes)}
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
        draft_graph_json=graph_json_with_distances(version.graph_json, node_records),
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
        "graph": graph_json_for_version(version),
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
        "graph": graph_json_with_distances(
            concept_map.draft_graph_json,
            concept_map.draft_node_records,
            include_descriptions=is_owner,
        ),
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
