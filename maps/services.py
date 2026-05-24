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
DEFAULT_SET_ELEMENT_COUNT = 16
MAX_FINAL_CONCEPTS = 80
MIN_CONCEPTS = 2
ALL_PAIR_DISTANCE_LAYOUT = "all_pair_cosine_distance"
ANCHOR_RELATIVE_LAYOUT = "anchor_relative_similarity"
ANCHOR_RELATIVE_TEMPERATURE = 0.16
ANCHOR_PRESET_SCALE_HORIZONTAL = "scale_horizontal"
ANCHOR_PRESET_SCALE_VERTICAL = "scale_vertical"
ANCHOR_PRESET_ORTHOGONAL_SCALES = "orthogonal_scales"
ANCHOR_PRESET_SEMANTIC_2D = "semantic_2d"
ANCHOR_PRESET_CIRCLE = "circle"
ANCHOR_LAYOUT_PRESETS = {
    ANCHOR_PRESET_SCALE_HORIZONTAL,
    ANCHOR_PRESET_SCALE_VERTICAL,
    ANCHOR_PRESET_ORTHOGONAL_SCALES,
    ANCHOR_PRESET_SEMANTIC_2D,
    ANCHOR_PRESET_CIRCLE,
}
SPARSE_EDGE_FALLBACK_LAYOUT = "sparse_edge_fallback"
MAP_MODE_MULTI_SET = "multi_set"
INPUT_MODE_SINGLE_CONCEPT = "single_concept"
INPUT_MODE_CONCEPT_LIST = "concept_list"
EXPANSION_MODE_CONTEXTUAL_HYBRID = "contextual_hybrid"
RELATION_TYPES = {
    "etymological",
    "semantic_neighbor",
    "contrast",
    "cultural_historical",
    "symbolic",
}
SET_COLOR_PALETTE = [
    "#818CF8",
    "#2DD4BF",
    "#FB7185",
    "#FCD34D",
    "#A78BFA",
    "#38BDF8",
    "#F97316",
    "#84CC16",
]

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
    relation_type: str = ""
    set_id: str = ""
    set_label: str = ""
    set_color: str = ""


@dataclass(frozen=True)
class ExpansionResult:
    expanded_terms: list[ConceptTerm]
    descriptions_by_normalized_label: dict[str, str]


@dataclass(frozen=True)
class SeedInterpretation:
    input_mode: str
    title: str
    relationship_mode: str
    terms: list[ConceptTerm]


@dataclass(frozen=True)
class AnchorSuggestion:
    label: str
    rationale: str = ""


@dataclass(frozen=True)
class AnchorLayoutPlan:
    preset: str
    ordered_anchor_ids: list[str]
    confidence: float
    rationale: str
    selection_source: str


def normalize_label(value: str) -> str:
    return " ".join(value.strip().split()).casefold()


def display_label(value: str) -> str:
    return " ".join(value.strip().split())


def clean_label(value: str) -> str:
    return display_label(value)[:180]


def clean_description(value: str) -> str:
    return display_label(value)[:240]


def parse_concepts(raw_input: str) -> list[ConceptTerm]:
    concepts = _parse_concept_parts(raw_input, source_type=ConceptNode.SOURCE_USER)

    if len(concepts) < MIN_CONCEPTS:
        raise GraphInputError("Enter at least two unique concepts.")
    if len(concepts) > MAX_FINAL_CONCEPTS:
        raise GraphInputError(f"Use {MAX_FINAL_CONCEPTS} or fewer unique concepts.")
    return concepts


def _parse_concept_parts(
    raw_input: str,
    *,
    source_type: str,
    set_id: str = "",
    set_label: str = "",
    set_color: str = "",
) -> list[ConceptTerm]:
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
                source_type=normalize_source_type(source_type),
                set_id=set_id,
                set_label=set_label,
                set_color=set_color,
            )
        )
    return concepts


def terms_from_set_payload(set_labels: list[str], set_items: list[str]) -> list[ConceptTerm]:
    max_count = max(len(set_labels), len(set_items))
    entries = [
        {
            "label": set_labels[index] if index < len(set_labels) else "",
            "items": set_items[index] if index < len(set_items) else "",
        }
        for index in range(max_count)
    ]
    return terms_from_set_entries(entries)


def terms_from_set_entries(entries: list[Any]) -> list[ConceptTerm]:
    terms: list[ConceptTerm] = []
    non_empty_sets = 0
    seen: set[str] = set()

    for set_index, entry in enumerate(entries):
        if isinstance(entry, dict):
            raw_label = entry.get("label") or entry.get("name") or ""
            raw_items = entry.get("items") or entry.get("concepts") or ""
        else:
            raw_label = getattr(entry, "label", "")
            raw_items = getattr(entry, "items", "")
        if isinstance(raw_items, list):
            raw_items = "\n".join(str(item) for item in raw_items)
        set_label = clean_set_label(str(raw_label), set_index)
        set_id = f"set-{set_index + 1}"
        set_color = set_color_for_index(set_index)
        set_terms = _parse_concept_parts(
            str(raw_items or ""),
            source_type=ConceptNode.SOURCE_USER,
            set_id=set_id,
            set_label=set_label,
            set_color=set_color,
        )
        added_count = 0
        for term in set_terms:
            if term.normalized_label in seen:
                continue
            seen.add(term.normalized_label)
            terms.append(term)
            added_count += 1
        if added_count:
            non_empty_sets += 1

    if non_empty_sets < 2:
        raise GraphInputError("Use at least two sets with unique items.")
    validate_term_count(terms)
    return terms


def clean_set_label(value: str, index: int) -> str:
    return clean_label(value) or f"Set {index + 1}"


def set_color_for_index(index: int) -> str:
    return SET_COLOR_PALETTE[index % len(SET_COLOR_PALETTE)]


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

    inferred_input_mode = INPUT_MODE_CONCEPT_LIST if _seed_looks_like_list(seed) else INPUT_MODE_SINGLE_CONCEPT
    client = client or _openai_client()
    response = client.responses.create(
        model=getattr(settings, "OPENAI_EXPANSION_MODEL", "gpt-5-mini"),
        instructions=(
            "Interpret a user's map creation input for a contextual semantic network draft. "
            "If the input is an explicit list, preserve the user's concept labels exactly and provide private "
            "embedding-helper descriptions. If the input is a single word or phrase, expand it into a contextual "
            "hybrid field that combines etymological, semantic, contrastive, cultural-historical, and symbolic "
            f"associations. Generate about {DEFAULT_SET_ELEMENT_COUNT} concrete elements for a single concept. "
            "Choose the best relationship_mode from clustered, balanced, or broad. "
            "Infer each label's intended meaning from the seed and neighboring elements; for ambiguous labels, "
            "choose the sense that best fits the map context, such as spider as an arthropod animal in an "
            "animal context or web crawler in a web technology context. Return only concise, concrete map elements. "
            "For single-concept expansion, assign each element exactly one relation_type."
        ),
        input=json.dumps(
            {
                "seed": seed,
                "input_mode": inferred_input_mode,
                "target_set_element_count": DEFAULT_SET_ELEMENT_COUNT,
                "min_elements": MIN_CONCEPTS,
                "max_elements": MAX_FINAL_CONCEPTS,
                "relationship_modes": list(RELATIONSHIP_MODES.keys()),
                "relation_types": sorted(RELATION_TYPES),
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
                    "required": ["input_mode", "title", "relationship_mode", "elements"],
                    "properties": {
                        "input_mode": {
                            "type": "string",
                            "enum": [INPUT_MODE_CONCEPT_LIST, INPUT_MODE_SINGLE_CONCEPT],
                        },
                        "title": {"type": "string"},
                        "relationship_mode": {
                            "type": "string",
                            "enum": list(RELATIONSHIP_MODES.keys()),
                        },
                        "elements": {
                            "type": "array",
                            "items": _concept_schema(include_relation_type=True),
                        },
                    },
                },
            },
        },
    )
    payload = _load_expansion_json(getattr(response, "output_text", "") or "")
    if not isinstance(payload, dict):
        payload = {}

    input_mode = str(payload.get("input_mode") or inferred_input_mode)
    input_mode = INPUT_MODE_CONCEPT_LIST if input_mode == INPUT_MODE_CONCEPT_LIST else inferred_input_mode
    entries = _coerce_entry_list(payload.get("elements") or payload.get("concepts") or [])
    if inferred_input_mode == INPUT_MODE_CONCEPT_LIST:
        input_mode = INPUT_MODE_CONCEPT_LIST
        terms = _terms_from_seed_list(seed, entries)
    else:
        input_mode = INPUT_MODE_SINGLE_CONCEPT
        terms = _terms_from_entries(entries, source_type=ConceptNode.SOURCE_AI_EXPANDED)
        if len(terms) < MIN_CONCEPTS:
            try:
                terms = _terms_from_seed_list(seed, entries)
                input_mode = INPUT_MODE_CONCEPT_LIST
            except GraphInputError:
                pass

    validate_term_count(terms)
    title = normalize_title(str(payload.get("title") or ""))
    if title == DEFAULT_TITLE:
        title = fallback_title_from_terms(terms)
    return SeedInterpretation(
        input_mode=input_mode,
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
                relation_type=normalize_relation_type(_entry_relation_type(entry)),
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
            "Generate contextual hybrid semantic context for a network map. "
            "For each input concept, provide a private embedding-helper definition that disambiguates the intended meaning. "
            f"Then generate exactly {target_count} related concepts that fit the same semantic field but are not already present. "
            "For each generated concept, choose one relation_type from etymological, semantic_neighbor, contrast, "
            "cultural_historical, or symbolic. "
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
                            "items": _concept_schema(include_relation_type=True),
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
                relation_type=normalize_relation_type(_entry_relation_type(entry)),
            )
        )
        if len(expanded) >= target_count:
            break
    return ExpansionResult(expanded, descriptions_by_normalized_label)


def _concept_schema(*, include_relation_type: bool = False) -> dict[str, Any]:
    required = ["label", "description"]
    properties: dict[str, Any] = {
        "label": {"type": "string"},
        "description": {"type": "string"},
    }
    if include_relation_type:
        required.append("relation_type")
        properties["relation_type"] = {
            "type": "string",
            "enum": sorted(RELATION_TYPES),
        }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": required,
        "properties": properties,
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


def _entry_relation_type(entry: Any) -> str:
    if not isinstance(entry, dict):
        return ""
    return str(entry.get("relation_type") or entry.get("relation") or "").strip()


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


def normalize_relation_type(value: str | None) -> str:
    relation_type = normalize_label(value or "").replace(" ", "_").replace("-", "_")
    return relation_type if relation_type in RELATION_TYPES else ""


def normalize_input_mode(value: str | None) -> str:
    return INPUT_MODE_CONCEPT_LIST if value == INPUT_MODE_CONCEPT_LIST else INPUT_MODE_SINGLE_CONCEPT


def normalize_anchor_label(value: str | None) -> str:
    return clean_label(value or "")


def clean_anchor_suggestions(values: Any, terms: list[ConceptTerm]) -> list[AnchorSuggestion]:
    if not isinstance(values, list):
        return []
    term_labels = {term.normalized_label for term in terms}
    seen: set[str] = set()
    suggestions: list[AnchorSuggestion] = []
    for value in values:
        label = clean_label(_entry_label(value))
        normalized = normalize_label(label)
        if not label or normalized in seen or normalized in term_labels:
            continue
        seen.add(normalized)
        suggestions.append(
            AnchorSuggestion(
                label=label,
                rationale=clean_description(_entry_description(value)),
            )
        )
        if len(suggestions) >= 5:
            break
    return suggestions


def anchor_suggestion_payload(suggestions: list[AnchorSuggestion]) -> list[dict[str, str]]:
    return [
        {
            "label": suggestion.label,
            "rationale": suggestion.rationale,
        }
        for suggestion in suggestions
    ]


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
    if is_multi_set_terms(terms):
        return raw_input_from_multi_set_terms(terms)
    return "\n".join(term.label for term in terms)


def raw_input_from_node_records(node_records: list[dict[str, Any]]) -> str:
    if concept_sets_from_records(node_records):
        blocks = []
        for concept_set in concept_sets_from_records(node_records):
            labels = [
                str(record.get("label", "")).strip()
                for record in node_records
                if record_set_id(record) == concept_set["id"] and record.get("label")
            ]
            if labels:
                blocks.append(f"{concept_set['label']}:\n" + "\n".join(labels))
        return "\n\n".join(blocks)
    return "\n".join(str(record.get("label", "")).strip() for record in node_records if record.get("label"))


def fallback_title_from_terms(terms: list[ConceptTerm]) -> str:
    concept_sets = concept_sets_from_terms(terms)
    if concept_sets:
        labels = [concept_set["label"] for concept_set in concept_sets[:3]]
        return normalize_title(f"{' + '.join(labels)} Map")
    labels = [term.label for term in terms[:3]]
    if not labels:
        return DEFAULT_TITLE
    if len(labels) == 1:
        return normalize_title(f"{labels[0]} Map")
    return normalize_title(f"{', '.join(labels)} Map")


def raw_input_from_multi_set_terms(terms: list[ConceptTerm]) -> str:
    blocks = []
    for concept_set in concept_sets_from_terms(terms):
        labels = [term.label for term in terms if term.set_id == concept_set["id"]]
        if labels:
            blocks.append(f"{concept_set['label']}:\n" + "\n".join(labels))
    return "\n\n".join(blocks)


def is_multi_set_terms(terms: list[ConceptTerm]) -> bool:
    return bool(concept_sets_from_terms(terms))


def concept_sets_from_terms(terms: list[ConceptTerm]) -> list[dict[str, str]]:
    sets: list[dict[str, str]] = []
    seen: set[str] = set()
    for term in terms:
        if not term.set_id or term.set_id in seen:
            continue
        seen.add(term.set_id)
        sets.append(
            {
                "id": term.set_id,
                "label": term.set_label or term.set_id,
                "color": term.set_color or set_color_for_index(len(sets)),
            }
        )
    return sets


def concept_sets_from_records(records: list[dict[str, Any]]) -> list[dict[str, str]]:
    sets: list[dict[str, str]] = []
    seen: set[str] = set()
    for record in records:
        set_id = record_set_id(record)
        if not set_id or set_id in seen:
            continue
        seen.add(set_id)
        sets.append(
            {
                "id": set_id,
                "label": record_set_label(record) or set_id,
                "color": record_set_color(record) or set_color_for_index(len(sets)),
            }
        )
    return sets


def record_set_id(record: dict[str, Any]) -> str:
    projection = record.get("projection_metadata") if isinstance(record.get("projection_metadata"), dict) else {}
    return str(record.get("set_id") or projection.get("set_id") or "")


def record_set_label(record: dict[str, Any]) -> str:
    projection = record.get("projection_metadata") if isinstance(record.get("projection_metadata"), dict) else {}
    return str(record.get("set_label") or projection.get("set_label") or "")


def record_set_color(record: dict[str, Any]) -> str:
    projection = record.get("projection_metadata") if isinstance(record.get("projection_metadata"), dict) else {}
    return str(record.get("set_color") or projection.get("set_color") or "")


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
    anchor: str = "",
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
        input_mode=INPUT_MODE_CONCEPT_LIST,
        anchor=anchor,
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
    input_mode: str = INPUT_MODE_CONCEPT_LIST,
    generation_source: str = "",
    anchor: str = "",
    client: Any | None = None,
) -> dict[str, Any]:
    terms = dedupe_terms(terms)
    validate_term_count(terms)
    concept_sets = concept_sets_from_terms(terms)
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
    anchor_metadata = apply_anchor_overlay(
        node_records,
        anchor=anchor,
        terms=terms,
        client=openai_client,
    )
    anchor_suggestions = suggest_anchor_concepts(
        terms,
        raw_input=raw_input,
        title=title,
        client=openai_client,
    )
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
        "layout_model": ALL_PAIR_DISTANCE_LAYOUT,
        "input_mode": normalize_input_mode(input_mode),
        "expansion_mode": EXPANSION_MODE_CONTEXTUAL_HYBRID,
        "anchor_suggestions": anchor_suggestion_payload(anchor_suggestions),
    }
    if anchor_metadata:
        model_metadata["anchor"] = anchor_metadata
    if concept_sets:
        model_metadata["map_mode"] = MAP_MODE_MULTI_SET
        model_metadata["sets"] = concept_sets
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


def suggest_anchor_concepts(
    terms: list[ConceptTerm],
    *,
    raw_input: str = "",
    title: str = "",
    client: Any,
) -> list[AnchorSuggestion]:
    if not terms or not hasattr(client, "responses"):
        return []
    try:
        response = client.responses.create(
            model=getattr(settings, "OPENAI_EXPANSION_MODEL", "gpt-5-mini"),
            instructions=(
                "Suggest optional anchor concepts for a semantic network map. "
                "An anchor is a single reference concept used only as a similarity overlay; it is not a node, "
                "not a category set, and must not imply final coordinates. "
                "Return anchors that would make the map more revealing as a cultural or symbolic lens: broad enough "
                "to compare every node, but concrete enough for embeddings. Prefer tensions, ideals, values, affects, "
                "or social concepts over near-duplicates of the map elements."
            ),
            input=json.dumps(
                {
                    "title": title,
                    "raw_input": raw_input,
                    "elements": [
                        {
                            "label": term.label,
                            "description": term.description,
                            "relation_type": term.relation_type,
                        }
                        for term in terms
                    ],
                    "target_suggestion_count": 4,
                },
                ensure_ascii=False,
            ),
            max_output_tokens=900,
            reasoning={"effort": "minimal"},
            store=False,
            text={
                "verbosity": "low",
                "format": {
                    "type": "json_schema",
                    "name": "anchor_suggestions",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["suggestions"],
                        "properties": {
                            "suggestions": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "required": ["label", "description"],
                                    "properties": {
                                        "label": {"type": "string"},
                                        "description": {"type": "string"},
                                    },
                                },
                            },
                        },
                    },
                },
            },
        )
        payload = _load_expansion_json(getattr(response, "output_text", "") or "")
    except Exception:
        return []

    if not isinstance(payload, dict):
        return []
    return clean_anchor_suggestions(payload.get("suggestions"), terms)


def apply_anchor_overlay(
    node_records: list[dict[str, Any]],
    *,
    anchor: str,
    terms: list[ConceptTerm],
    client: Any,
) -> dict[str, Any]:
    anchor_label = normalize_anchor_label(anchor)
    if not anchor_label:
        clear_anchor_overlay(node_records)
        return {}

    anchor_term = describe_anchor_context(anchor_label, terms, client=client)
    anchor_embeddings = embed_terms([anchor_term], client=client)
    if not anchor_embeddings:
        return {}
    anchor_embedding = anchor_embeddings[0]
    similarities = []
    for record in node_records:
        embedding = record.get("embedding_vector")
        if not isinstance(embedding, list):
            continue
        similarities.append((record, cosine_similarity(embedding, anchor_embedding)))

    if not similarities:
        return {}

    similarity_values = [similarity for _, similarity in similarities]
    similarity_min = min(similarity_values)
    similarity_max = max(similarity_values)
    range_size = similarity_max - similarity_min
    ranked = sorted(
        similarities,
        key=lambda item: (-item[1], str(item[0].get("label") or "")),
    )
    rank_by_index = {int(record["index"]): rank for rank, (record, _) in enumerate(ranked, start=1)}

    for record, similarity in similarities:
        score = 0.5 if range_size <= 1e-9 else (similarity - similarity_min) / range_size
        projection = dict(record.get("projection_metadata") or {})
        projection.update(
            {
                "anchor_similarity": round(similarity, 6),
                "anchor_score": round(max(0.0, min(1.0, score)), 6),
                "anchor_rank": rank_by_index[int(record["index"])],
            }
        )
        record["projection_metadata"] = projection

    return {
        "label": anchor_term.label,
        "embedding_text": embedding_input(anchor_term),
        "model": getattr(settings, "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        "similarity_min": round(similarity_min, 6),
        "similarity_max": round(similarity_max, 6),
    }


def describe_anchor_context(anchor_label: str, terms: list[ConceptTerm], *, client: Any) -> ConceptTerm:
    label = normalize_anchor_label(anchor_label)
    if not label:
        raise GraphInputError("Anchor concept is empty.")
    try:
        response = client.responses.create(
            model=getattr(settings, "OPENAI_EXPANSION_MODEL", "gpt-5-mini"),
            instructions=(
                "Disambiguate one optional anchor concept for a semantic network. "
                "The anchor is not a graph node and must not change layout coordinates. "
                "Return a concise label and a private embedding-helper description that interprets the anchor "
                "relative to the full map context."
            ),
            input=json.dumps(
                {
                    "anchor": label,
                    "map_elements": [
                        {
                            "label": term.label,
                            "description": term.description,
                            "relation_type": term.relation_type,
                        }
                        for term in terms
                    ],
                },
                ensure_ascii=False,
            ),
            max_output_tokens=500,
            reasoning={"effort": "minimal"},
            store=False,
            text={
                "verbosity": "low",
                "format": {
                    "type": "json_schema",
                    "name": "anchor_context",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["label", "description"],
                        "properties": {
                            "label": {"type": "string"},
                            "description": {"type": "string"},
                        },
                    },
                },
            },
        )
        payload = _load_expansion_json(getattr(response, "output_text", "") or "")
    except Exception:
        payload = {}

    if not isinstance(payload, dict):
        payload = {}
    described_label = clean_label(_entry_label(payload)) or label
    return ConceptTerm(
        label=described_label,
        normalized_label=normalize_label(described_label),
        source_type=ConceptNode.SOURCE_USER,
        description=clean_description(_entry_description(payload)),
    )


def clear_anchor_overlay(node_records: list[dict[str, Any]]) -> None:
    for record in node_records:
        projection = dict(record.get("projection_metadata") or {})
        for key in ("anchor_similarity", "anchor_score", "anchor_rank"):
            projection.pop(key, None)
        record["projection_metadata"] = projection


def refresh_anchor_overlay_from_records(
    node_records: list[dict[str, Any]],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    anchor_metadata = metadata.get("anchor")
    if not isinstance(anchor_metadata, dict):
        clear_anchor_overlay(node_records)
        metadata.pop("anchor", None)
        return {}

    similarities = []
    for record in node_records:
        projection = record.get("projection_metadata") if isinstance(record.get("projection_metadata"), dict) else {}
        similarity = projection.get("anchor_similarity")
        try:
            similarity = float(similarity)
        except (TypeError, ValueError):
            continue
        similarities.append((record, similarity))

    if not similarities:
        metadata.pop("anchor", None)
        return {}

    similarity_values = [similarity for _, similarity in similarities]
    similarity_min = min(similarity_values)
    similarity_max = max(similarity_values)
    range_size = similarity_max - similarity_min
    ranked = sorted(
        similarities,
        key=lambda item: (-item[1], str(item[0].get("label") or "")),
    )
    rank_by_index = {int(record["index"]): rank for rank, (record, _) in enumerate(ranked, start=1)}
    for record, similarity in similarities:
        score = 0.5 if range_size <= 1e-9 else (similarity - similarity_min) / range_size
        projection = dict(record.get("projection_metadata") or {})
        projection.update(
            {
                "anchor_similarity": round(similarity, 6),
                "anchor_score": round(max(0.0, min(1.0, score)), 6),
                "anchor_rank": rank_by_index[int(record["index"])],
            }
        )
        record["projection_metadata"] = projection

    refreshed = {
        **anchor_metadata,
        "similarity_min": round(similarity_min, 6),
        "similarity_max": round(similarity_max, 6),
    }
    metadata["anchor"] = refreshed
    return refreshed


def plan_anchor_layout(
    node_records: list[dict[str, Any]],
    distance_records: list[dict[str, Any]],
    *,
    client: Any | None = None,
) -> AnchorLayoutPlan | None:
    concept_sets = concept_sets_from_records(node_records)
    if len(concept_sets) < 2:
        return None

    primary_set = concept_sets[0]
    anchor_set_ids = {concept_set["id"] for concept_set in concept_sets[1:]}
    primary_records = [
        record for record in node_records if record_set_id(record) == primary_set["id"]
    ]
    anchor_records = [
        record for record in node_records if record_set_id(record) in anchor_set_ids
    ]
    if not primary_records or not anchor_records:
        return None

    fallback_plan = fallback_anchor_layout_plan(anchor_records)
    orthogonal_scalar_plan = orthogonal_scalar_anchor_layout_plan(anchor_records)
    if not client or not hasattr(client, "responses"):
        return fallback_plan

    try:
        response = client.responses.create(
            model=getattr(settings, "OPENAI_EXPANSION_MODEL", "gpt-5-mini"),
            instructions=(
                "Choose a deterministic anchor layout preset for a semantic map. "
                "The first set is the primary set; every later set is an anchor reference set. "
                "Return scale_horizontal or scale_vertical when anchor labels are ordered, ordinal, or evenly spaced "
                "along one conceptual continuum. Return semantic_2d when anchors form a meaningful two-dimensional "
                "semantic field but are not ordinal. Return circle for unordered peer categories. "
                "Return orthogonal_scales when there are exactly two anchor sets and each set is its own ordered "
                "scalar continuum; the first anchor set will be horizontal and the second vertical. "
                "Do not invent anchor ids; ordered_anchor_ids must contain only provided anchor ids and is required "
                "for scale and orthogonal_scales presets. Do not return coordinates."
            ),
            input=json.dumps(
                _anchor_layout_planner_input(
                    primary_records,
                    anchor_records,
                    distance_records,
                    primary_set,
                ),
                ensure_ascii=False,
            ),
            max_output_tokens=700,
            reasoning={"effort": "minimal"},
            store=False,
            text={
                "verbosity": "low",
                "format": {
                    "type": "json_schema",
                    "name": "anchor_layout_planner",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["preset", "ordered_anchor_ids", "confidence", "rationale"],
                        "properties": {
                            "preset": {
                                "type": "string",
                                "enum": sorted(ANCHOR_LAYOUT_PRESETS),
                            },
                            "ordered_anchor_ids": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "confidence": {
                                "type": "number",
                                "minimum": 0,
                                "maximum": 1,
                            },
                            "rationale": {"type": "string"},
                        },
                    },
                },
            },
        )
    except Exception:
        return replace(fallback_plan, selection_source="fallback_error")

    payload = _load_expansion_json(getattr(response, "output_text", "") or "")
    ai_plan = anchor_layout_plan_from_payload(payload, anchor_records, selection_source="ai")
    if orthogonal_scalar_plan and (not ai_plan or ai_plan.preset != ANCHOR_PRESET_ORTHOGONAL_SCALES):
        return replace(orthogonal_scalar_plan, selection_source="heuristic_orthogonal_scalar_sets")
    return ai_plan or fallback_plan


def _anchor_layout_planner_input(
    primary_records: list[dict[str, Any]],
    anchor_records: list[dict[str, Any]],
    distance_records: list[dict[str, Any]],
    primary_set: dict[str, str],
) -> dict[str, Any]:
    anchor_ids = {int(record["index"]) for record in anchor_records}
    similarity_by_pair = _similarity_by_pair(distance_records)
    anchor_distances = []
    for source_position, source_record in enumerate(anchor_records):
        for target_record in anchor_records[source_position + 1:]:
            pair = tuple(sorted((int(source_record["index"]), int(target_record["index"]))))
            similarity = similarity_by_pair.get(pair, 0.0)
            anchor_distances.append(
                {
                    "source_id": str(source_record["index"]),
                    "target_id": str(target_record["index"]),
                    "similarity": round(similarity, 6),
                    "distance": round(1 - similarity, 6),
                }
            )

    return {
        "primary_set": {
            "id": primary_set["id"],
            "label": primary_set["label"],
            "elements": [
                {"id": str(record["index"]), "label": record["label"]}
                for record in primary_records
            ],
        },
        "anchors": [
            {
                "id": str(record["index"]),
                "label": record["label"],
                "set_id": record_set_id(record),
                "set_label": record_set_label(record),
            }
            for record in anchor_records
            if int(record["index"]) in anchor_ids
        ],
        "anchor_distances": anchor_distances,
        "available_presets": sorted(ANCHOR_LAYOUT_PRESETS),
    }


def anchor_layout_plan_from_metadata(
    metadata: dict[str, Any],
    node_records: list[dict[str, Any]],
) -> AnchorLayoutPlan | None:
    anchor_layout = metadata.get("anchor_layout") if isinstance(metadata, dict) else {}
    if not isinstance(anchor_layout, dict):
        anchor_layout = {}
    anchor_set_ids = set(anchor_layout.get("anchor_set_ids") or [])
    if not anchor_set_ids:
        concept_sets = concept_sets_from_records(node_records)
        anchor_set_ids = {concept_set["id"] for concept_set in concept_sets[1:]}
    anchor_records = [
        record for record in node_records if record_set_id(record) in anchor_set_ids
    ]
    if not anchor_records:
        return None

    payload = {
        "preset": anchor_layout.get("preset"),
        "ordered_anchor_ids": anchor_layout.get("ordered_anchor_ids") or [],
        "confidence": anchor_layout.get("confidence", 0),
        "rationale": anchor_layout.get("rationale", ""),
    }
    return (
        anchor_layout_plan_from_payload(
            payload,
            anchor_records,
            selection_source=str(anchor_layout.get("selection_source") or "metadata"),
        )
        or fallback_anchor_layout_plan(anchor_records)
    )


def anchor_layout_plan_from_payload(
    payload: Any,
    anchor_records: list[dict[str, Any]],
    *,
    selection_source: str,
) -> AnchorLayoutPlan | None:
    if not isinstance(payload, dict):
        return None
    preset = str(payload.get("preset") or "")
    if preset not in ANCHOR_LAYOUT_PRESETS:
        return None

    ordered_anchor_ids = _valid_ordered_anchor_ids(payload.get("ordered_anchor_ids"), anchor_records)
    if preset in {
        ANCHOR_PRESET_SCALE_HORIZONTAL,
        ANCHOR_PRESET_SCALE_VERTICAL,
        ANCHOR_PRESET_ORTHOGONAL_SCALES,
    }:
        if not ordered_anchor_ids:
            return None
        ordered_anchor_ids = _complete_ordered_anchor_ids(ordered_anchor_ids, anchor_records)
    else:
        ordered_anchor_ids = []

    confidence = _clamped_float(payload.get("confidence"), 0.0, 1.0)
    rationale = clean_description(str(payload.get("rationale") or ""))
    return AnchorLayoutPlan(
        preset=preset,
        ordered_anchor_ids=ordered_anchor_ids,
        confidence=confidence,
        rationale=rationale,
        selection_source=selection_source,
    )


def fallback_anchor_layout_plan(anchor_records: list[dict[str, Any]]) -> AnchorLayoutPlan:
    orthogonal_plan = orthogonal_scalar_anchor_layout_plan(anchor_records)
    if orthogonal_plan:
        return orthogonal_plan

    ordered_anchor_ids = infer_ordered_anchor_ids(anchor_records)
    if ordered_anchor_ids:
        return AnchorLayoutPlan(
            preset=ANCHOR_PRESET_SCALE_HORIZONTAL,
            ordered_anchor_ids=ordered_anchor_ids,
            confidence=0.68,
            rationale="Anchor labels appear to form an ordered scale.",
            selection_source="fallback_heuristic",
        )
    return AnchorLayoutPlan(
        preset=ANCHOR_PRESET_CIRCLE,
        ordered_anchor_ids=[],
        confidence=0.55,
        rationale="Anchor labels do not expose a clear ordinal scale.",
        selection_source="fallback_heuristic",
    )


def orthogonal_scalar_anchor_layout_plan(anchor_records: list[dict[str, Any]]) -> AnchorLayoutPlan | None:
    grouped_records = grouped_anchor_records(anchor_records)
    if len(grouped_records) != 2:
        return None

    ordered_groups = []
    for records in grouped_records:
        ordered_anchor_ids = infer_ordered_anchor_ids(records)
        if not ordered_anchor_ids:
            return None
        ordered_groups.append(ordered_anchor_ids)

    return AnchorLayoutPlan(
        preset=ANCHOR_PRESET_ORTHOGONAL_SCALES,
        ordered_anchor_ids=ordered_groups[0] + ordered_groups[1],
        confidence=0.74,
        rationale="Two anchor sets each form an ordered scalar continuum, so they are placed on orthogonal axes.",
        selection_source="fallback_heuristic",
    )


def grouped_anchor_records(anchor_records: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    groups: list[list[dict[str, Any]]] = []
    index_by_set_id: dict[str, int] = {}
    for record in anchor_records:
        set_id = record_set_id(record)
        if not set_id:
            continue
        if set_id not in index_by_set_id:
            index_by_set_id[set_id] = len(groups)
            groups.append([])
        groups[index_by_set_id[set_id]].append(record)
    return groups


def infer_ordered_anchor_ids(anchor_records: list[dict[str, Any]]) -> list[str]:
    if len(anchor_records) < 2:
        return []

    numeric_order = _ranked_anchor_ids(anchor_records, _numeric_anchor_rank)
    if numeric_order:
        return numeric_order

    socioeconomic_order = _ranked_anchor_ids(anchor_records, _socioeconomic_anchor_rank)
    if socioeconomic_order:
        return socioeconomic_order

    tempo_order = _ranked_anchor_ids(anchor_records, _tempo_anchor_rank)
    if tempo_order:
        return tempo_order

    generic_order = _ranked_anchor_ids(anchor_records, _generic_anchor_rank)
    if generic_order:
        return generic_order

    return []


def _ranked_anchor_ids(anchor_records: list[dict[str, Any]], ranker) -> list[str]:
    ranked = []
    for position, record in enumerate(anchor_records):
        rank = ranker(str(record.get("label") or ""))
        if rank is None:
            return []
        ranked.append((rank, position, str(record["index"])))
    ranks = [rank for rank, _, _ in ranked]
    if len(set(ranks)) != len(ranks):
        return []
    ranked.sort()
    return [anchor_id for _, _, anchor_id in ranked]


def _numeric_anchor_rank(label: str) -> float | None:
    match = re.search(r"[-+]?\d+(?:\.\d+)?", label)
    return float(match.group(0)) if match else None


def _socioeconomic_anchor_rank(label: str) -> float | None:
    normalized = normalize_label(label).replace("-", " ")
    if "socio" not in normalized and "class" not in normalized:
        return None
    patterns = [
        (r"\blower\s+middle\b", 1),
        (r"\bmiddle\s+lower\b", 1),
        (r"\bupper\s+middle\b", 3),
        (r"\bmiddle\s+upper\b", 3),
        (r"\blower\s+upper\b", 4),
        (r"\bupper\s+lower\b", 4),
        (r"\blower\b", 0),
        (r"\bmiddle\b", 2),
        (r"\bupper\b", 5),
    ]
    for pattern, rank in patterns:
        if re.search(pattern, normalized):
            return float(rank)
    return None


def _tempo_anchor_rank(label: str) -> float | None:
    normalized = normalize_label(label).replace("-", " ")
    tempo_terms = [
        ("larghissimo", 0),
        ("grave", 1),
        ("largo", 2),
        ("lento", 3),
        ("adagio", 4),
        ("andante", 5),
        ("moderato", 6),
        ("allegretto", 7),
        ("allegro", 8),
        ("vivace", 9),
        ("presto", 10),
        ("prestissimo", 11),
    ]
    for term, rank in tempo_terms:
        if re.search(rf"\b{term}\b", normalized):
            return float(rank)
    return None


def _generic_anchor_rank(label: str) -> float | None:
    normalized = normalize_label(label).replace("-", " ")
    patterns = [
        (r"\bnone\b|\bzero\b|\bleast\b", 0),
        (r"\bvery\s+low\b|\bminimum\b", 1),
        (r"\blow\b|\blower\b|\bsmall\b|\bbeginner\b", 2),
        (r"\bmedium\b|\bmiddle\b|\bmoderate\b|\bintermediate\b", 3),
        (r"\bhigh\b|\bhigher\b|\blarge\b|\badvanced\b", 4),
        (r"\bvery\s+high\b|\bmaximum\b|\bmost\b", 5),
    ]
    for pattern, rank in patterns:
        if re.search(pattern, normalized):
            return float(rank)
    return None


def _valid_ordered_anchor_ids(values: Any, anchor_records: list[dict[str, Any]]) -> list[str]:
    if not isinstance(values, list):
        return []
    valid_ids = {str(record["index"]) for record in anchor_records}
    ordered_anchor_ids = []
    seen = set()
    for value in values:
        anchor_id = str(value)
        if anchor_id not in valid_ids or anchor_id in seen:
            continue
        seen.add(anchor_id)
        ordered_anchor_ids.append(anchor_id)
    return ordered_anchor_ids


def _complete_ordered_anchor_ids(
    ordered_anchor_ids: list[str],
    anchor_records: list[dict[str, Any]],
) -> list[str]:
    seen = set(ordered_anchor_ids)
    return ordered_anchor_ids + [
        str(record["index"])
        for record in anchor_records
        if str(record["index"]) not in seen
    ]


def _clamped_float(value: Any, minimum: float, maximum: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return minimum
    if not math.isfinite(number):
        return minimum
    return max(minimum, min(maximum, number))


def apply_anchor_relative_projection(
    node_records: list[dict[str, Any]],
    distance_records: list[dict[str, Any]],
    *,
    layout_plan: AnchorLayoutPlan | None = None,
) -> dict[str, Any]:
    concept_sets = concept_sets_from_records(node_records)
    if len(concept_sets) < 2:
        return {}

    primary_set = concept_sets[0]
    anchor_sets = concept_sets[1:]
    primary_records = [
        record for record in node_records if record_set_id(record) == primary_set["id"]
    ]
    anchor_set_ids = {concept_set["id"] for concept_set in anchor_sets}
    anchor_records = [
        record for record in node_records if record_set_id(record) in anchor_set_ids
    ]
    if not primary_records or not anchor_records:
        return {}

    similarity_by_pair = _similarity_by_pair(distance_records)
    layout_plan = layout_plan or fallback_anchor_layout_plan(anchor_records)
    anchor_records, anchor_positions = _anchor_positions_for_layout_plan(
        anchor_records,
        distance_records,
        layout_plan,
    )
    anchor_layout_records = []
    for anchor_record, position in zip(anchor_records, anchor_positions, strict=True):
        projection = dict(anchor_record.get("projection_metadata") or {})
        projection.update(
            {
                "x": round(position[0], 6),
                "y": round(position[1], 6),
                "layout_role": "anchor",
            }
        )
        anchor_record["projection_metadata"] = projection
        anchor_layout_records.append(
            {
                "index": anchor_record["index"],
                "label": anchor_record["label"],
                "set_id": record_set_id(anchor_record),
                "set_label": record_set_label(anchor_record),
                "x": projection["x"],
                "y": projection["y"],
            }
        )

    for primary_index, primary_record in enumerate(primary_records):
        similarities = [
            similarity_by_pair.get(
                tuple(sorted((int(primary_record["index"]), int(anchor_record["index"])))),
                0.0,
            )
            for anchor_record in anchor_records
        ]
        weights = _softmax_weights(similarities, ANCHOR_RELATIVE_TEMPERATURE)
        if len(anchor_records) == 1:
            x, y = _single_anchor_position(primary_index, similarities[0])
        else:
            x = sum(weight * position[0] for weight, position in zip(weights, anchor_positions, strict=True))
            y = sum(weight * position[1] for weight, position in zip(weights, anchor_positions, strict=True))

        projection = dict(primary_record.get("projection_metadata") or {})
        projection.update(
            {
                "x": round(x, 6),
                "y": round(y, 6),
                "layout_role": "primary",
                "anchor_affinities": [
                    {
                        "anchor_index": int(anchor_record["index"]),
                        "anchor_label": anchor_record["label"],
                        "anchor_set_id": record_set_id(anchor_record),
                        "anchor_set_label": record_set_label(anchor_record),
                        "similarity": round(similarity, 6),
                        "weight": round(weight, 6),
                    }
                    for anchor_record, similarity, weight in zip(
                        anchor_records,
                        similarities,
                        weights,
                        strict=True,
                    )
                ],
            }
        )
        primary_record["projection_metadata"] = projection

    return {
        "layout_model": ANCHOR_RELATIVE_LAYOUT,
        "anchor_layout": {
            "primary_set_id": primary_set["id"],
            "primary_set_label": primary_set["label"],
            "anchor_set_ids": [concept_set["id"] for concept_set in anchor_sets],
            "anchor_set_labels": [concept_set["label"] for concept_set in anchor_sets],
            "anchor_count": len(anchor_records),
            "relationship_count": len(primary_records) * len(anchor_records),
            "coordinate_model": _anchor_coordinate_model(layout_plan.preset),
            "relation_model": "cosine_similarity_softmax",
            "temperature": ANCHOR_RELATIVE_TEMPERATURE,
            "preset": layout_plan.preset,
            "selection_source": layout_plan.selection_source,
            "confidence": round(layout_plan.confidence, 4),
            "rationale": layout_plan.rationale,
            "ordered_anchor_ids": layout_plan.ordered_anchor_ids,
            "anchors": anchor_layout_records,
        },
    }


def apply_layout_metadata(metadata: dict[str, Any], layout_metadata: dict[str, Any]) -> None:
    if layout_metadata:
        metadata.update(layout_metadata)
        return
    metadata["layout_model"] = ALL_PAIR_DISTANCE_LAYOUT
    metadata.pop("anchor_layout", None)


def _similarity_by_pair(distance_records: list[dict[str, Any]]) -> dict[tuple[int, int], float]:
    similarities = {}
    for record in distance_records:
        source_index = int(record.get("source_index", -1))
        target_index = int(record.get("target_index", -1))
        if source_index < 0 or target_index < 0:
            continue
        similarity = float(record.get("similarity", 0.0))
        similarities[tuple(sorted((source_index, target_index)))] = similarity
    return similarities


def _anchor_positions_for_layout_plan(
    anchor_records: list[dict[str, Any]],
    distance_records: list[dict[str, Any]],
    layout_plan: AnchorLayoutPlan,
) -> tuple[list[dict[str, Any]], list[tuple[float, float]]]:
    if layout_plan.preset == ANCHOR_PRESET_ORTHOGONAL_SCALES:
        return _orthogonal_scale_anchor_records_and_positions(anchor_records, layout_plan)

    ordered_records = _anchor_records_for_plan(anchor_records, layout_plan)
    if layout_plan.preset == ANCHOR_PRESET_SCALE_HORIZONTAL:
        return ordered_records, _scale_anchor_positions(len(ordered_records), vertical=False)
    if layout_plan.preset == ANCHOR_PRESET_SCALE_VERTICAL:
        return ordered_records, _scale_anchor_positions(len(ordered_records), vertical=True)
    if layout_plan.preset == ANCHOR_PRESET_SEMANTIC_2D:
        return ordered_records, _semantic_anchor_positions(ordered_records, distance_records)
    return ordered_records, _anchor_unit_positions(len(ordered_records))


def _anchor_records_for_plan(
    anchor_records: list[dict[str, Any]],
    layout_plan: AnchorLayoutPlan,
) -> list[dict[str, Any]]:
    if layout_plan.preset not in {
        ANCHOR_PRESET_SCALE_HORIZONTAL,
        ANCHOR_PRESET_SCALE_VERTICAL,
        ANCHOR_PRESET_ORTHOGONAL_SCALES,
    }:
        return anchor_records
    record_by_id = {str(record["index"]): record for record in anchor_records}
    ordered_records = [
        record_by_id[anchor_id]
        for anchor_id in layout_plan.ordered_anchor_ids
        if anchor_id in record_by_id
    ]
    ordered_ids = {str(record["index"]) for record in ordered_records}
    ordered_records.extend(
        record for record in anchor_records if str(record["index"]) not in ordered_ids
    )
    return ordered_records


def _orthogonal_scale_anchor_records_and_positions(
    anchor_records: list[dict[str, Any]],
    layout_plan: AnchorLayoutPlan,
) -> tuple[list[dict[str, Any]], list[tuple[float, float]]]:
    groups = grouped_anchor_records(anchor_records)
    if len(groups) != 2:
        ordered_records = _anchor_records_for_plan(anchor_records, layout_plan)
        return ordered_records, _anchor_unit_positions(len(ordered_records))

    ordered_ids = layout_plan.ordered_anchor_ids
    first_ids = [anchor_id for anchor_id in ordered_ids if any(str(record["index"]) == anchor_id for record in groups[0])]
    second_ids = [anchor_id for anchor_id in ordered_ids if any(str(record["index"]) == anchor_id for record in groups[1])]
    first_records = _records_in_order(groups[0], first_ids)
    second_records = _records_in_order(groups[1], second_ids)
    first_positions = _scale_anchor_positions(len(first_records), vertical=False)
    second_positions = _scale_anchor_positions(len(second_records), vertical=True)
    return first_records + second_records, first_positions + second_positions


def _records_in_order(records: list[dict[str, Any]], ordered_ids: list[str]) -> list[dict[str, Any]]:
    record_by_id = {str(record["index"]): record for record in records}
    ordered_records = [record_by_id[anchor_id] for anchor_id in ordered_ids if anchor_id in record_by_id]
    seen = {str(record["index"]) for record in ordered_records}
    ordered_records.extend(record for record in records if str(record["index"]) not in seen)
    return ordered_records


def _scale_anchor_positions(anchor_count: int, *, vertical: bool) -> list[tuple[float, float]]:
    if anchor_count <= 0:
        return []
    if anchor_count == 1:
        return [(0.0, 0.0)]
    span = 1.12
    start = -span / 2
    step = span / (anchor_count - 1)
    positions = [start + step * index for index in range(anchor_count)]
    if vertical:
        return [(0.0, -position) for position in positions]
    return [(position, 0.0) for position in positions]


def _semantic_anchor_positions(
    anchor_records: list[dict[str, Any]],
    distance_records: list[dict[str, Any]],
) -> list[tuple[float, float]]:
    anchor_count = len(anchor_records)
    if anchor_count <= 2:
        return _anchor_unit_positions(anchor_count)

    index_by_node_index = {
        int(record["index"]): position
        for position, record in enumerate(anchor_records)
    }
    distances = [[0.0 for _ in range(anchor_count)] for _ in range(anchor_count)]
    for record in distance_records:
        source_index = int(record.get("source_index", -1))
        target_index = int(record.get("target_index", -1))
        if source_index not in index_by_node_index or target_index not in index_by_node_index:
            continue
        source_position = index_by_node_index[source_index]
        target_position = index_by_node_index[target_index]
        distance = _clamped_float(record.get("distance"), 0.0, 2.0)
        distances[source_position][target_position] = distance
        distances[target_position][source_position] = distance

    coordinates = _classical_mds_coordinates(distances)
    return coordinates or _anchor_unit_positions(anchor_count)


def _classical_mds_coordinates(distances: list[list[float]]) -> list[tuple[float, float]]:
    count = len(distances)
    if count <= 0:
        return []

    squared = [[distances[row][column] ** 2 for column in range(count)] for row in range(count)]
    row_means = [sum(row) / count for row in squared]
    column_means = [
        sum(squared[row][column] for row in range(count)) / count
        for column in range(count)
    ]
    total_mean = sum(row_means) / count
    centered = [
        [
            -0.5 * (squared[row][column] - row_means[row] - column_means[column] + total_mean)
            for column in range(count)
        ]
        for row in range(count)
    ]

    eigenpairs = [
        (value, vector)
        for value, vector in _jacobi_eigenpairs(centered)
        if value > 1e-9
    ][:2]
    if not eigenpairs:
        return []

    coordinates = []
    for index in range(count):
        x = eigenpairs[0][1][index] * math.sqrt(eigenpairs[0][0])
        y = eigenpairs[1][1][index] * math.sqrt(eigenpairs[1][0]) if len(eigenpairs) > 1 else 0.0
        coordinates.append((x, y))
    return _normalized_coordinates(coordinates)


def _jacobi_eigenpairs(matrix: list[list[float]]) -> list[tuple[float, list[float]]]:
    size = len(matrix)
    values = [row[:] for row in matrix]
    vectors = [[1.0 if row == column else 0.0 for column in range(size)] for row in range(size)]
    max_iterations = max(12, min(600, size * size * 12))

    for _ in range(max_iterations):
        pivot_row = 0
        pivot_column = 1 if size > 1 else 0
        pivot_value = 0.0
        for row in range(size):
            for column in range(row + 1, size):
                value = abs(values[row][column])
                if value > pivot_value:
                    pivot_value = value
                    pivot_row = row
                    pivot_column = column
        if pivot_value < 1e-10:
            break

        app = values[pivot_row][pivot_row]
        aqq = values[pivot_column][pivot_column]
        apq = values[pivot_row][pivot_column]
        angle = 0.5 * math.atan2(2 * apq, aqq - app)
        cosine = math.cos(angle)
        sine = math.sin(angle)

        for row in range(size):
            if row in {pivot_row, pivot_column}:
                continue
            arp = values[row][pivot_row]
            arq = values[row][pivot_column]
            values[row][pivot_row] = values[pivot_row][row] = cosine * arp - sine * arq
            values[row][pivot_column] = values[pivot_column][row] = sine * arp + cosine * arq

        values[pivot_row][pivot_row] = (
            cosine * cosine * app - 2 * sine * cosine * apq + sine * sine * aqq
        )
        values[pivot_column][pivot_column] = (
            sine * sine * app + 2 * sine * cosine * apq + cosine * cosine * aqq
        )
        values[pivot_row][pivot_column] = 0.0
        values[pivot_column][pivot_row] = 0.0

        for row in range(size):
            vip = vectors[row][pivot_row]
            viq = vectors[row][pivot_column]
            vectors[row][pivot_row] = cosine * vip - sine * viq
            vectors[row][pivot_column] = sine * vip + cosine * viq

    eigenpairs = [
        (values[column][column], [vectors[row][column] for row in range(size)])
        for column in range(size)
    ]
    eigenpairs.sort(key=lambda item: item[0], reverse=True)
    return eigenpairs


def _normalized_coordinates(coordinates: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not coordinates:
        return []
    mean_x = sum(x for x, _ in coordinates) / len(coordinates)
    mean_y = sum(y for _, y in coordinates) / len(coordinates)
    centered = [(x - mean_x, y - mean_y) for x, y in coordinates]
    max_radius = max(math.sqrt(x * x + y * y) for x, y in centered)
    if max_radius <= 1e-9:
        return []
    scale = 0.52 / max_radius
    return [(x * scale, y * scale) for x, y in centered]


def _anchor_coordinate_model(preset: str) -> str:
    if preset == ANCHOR_PRESET_ORTHOGONAL_SCALES:
        return "fixed_orthogonal_anchor_scales"
    if preset in {ANCHOR_PRESET_SCALE_HORIZONTAL, ANCHOR_PRESET_SCALE_VERTICAL}:
        return "fixed_anchor_scale"
    if preset == ANCHOR_PRESET_SEMANTIC_2D:
        return "anchor_distance_mds"
    return "fixed_anchor_circle"


def _anchor_unit_positions(anchor_count: int) -> list[tuple[float, float]]:
    if anchor_count <= 0:
        return []
    if anchor_count == 1:
        return [(0.0, 0.0)]
    if anchor_count == 2:
        return [(-0.46, 0.0), (0.46, 0.0)]

    radius = 0.52
    return [
        (
            math.cos((-math.pi / 2) + (2 * math.pi * index / anchor_count)) * radius,
            math.sin((-math.pi / 2) + (2 * math.pi * index / anchor_count)) * radius,
        )
        for index in range(anchor_count)
    ]


def _single_anchor_position(index: int, similarity: float) -> tuple[float, float]:
    closeness = max(0.0, min(1.0, (similarity + 1) / 2))
    radius = 0.16 + (1 - closeness) * 0.48
    angle = -math.pi / 2 + (index * math.pi * (3 - math.sqrt(5)))
    return math.cos(angle) * radius, math.sin(angle) * radius


def _softmax_weights(values: list[float], temperature: float) -> list[float]:
    if not values:
        return []
    safe_temperature = max(0.001, temperature)
    offset = max(values)
    exponentials = [math.exp((value - offset) / safe_temperature) for value in values]
    total = sum(exponentials)
    if total <= 0:
        return [1 / len(values) for _ in values]
    return [value / total for value in exponentials]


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
        if term.relation_type:
            projection["relation_type"] = term.relation_type
        if term.set_id:
            projection.update(
                {
                    "set_id": term.set_id,
                    "set_label": term.set_label,
                    "set_color": term.set_color,
                }
            )
        records.append(
            {
                "index": index,
                "label": term.label,
                "normalized_label": term.normalized_label,
                "source_type": term.source_type,
                "description": term.description,
                "relation_type": term.relation_type,
                "set_id": term.set_id,
                "set_label": term.set_label,
                "set_color": term.set_color,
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
    concept_sets = concept_sets_from_records(node_records)
    meta = {
        "node_count": len(node_records),
        "edge_count": len(edge_records),
        "distance_count": len(distance_records),
        "layout_model": ALL_PAIR_DISTANCE_LAYOUT,
        "threshold": threshold,
        "top_k": top_k,
    }
    if concept_sets:
        meta["map_mode"] = MAP_MODE_MULTI_SET
        meta["sets"] = concept_sets
    return {
        "nodes": [_graph_node_payload(record) for record in node_records],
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
        "meta": meta,
    }


def _graph_node_payload(record: dict[str, Any]) -> dict[str, Any]:
    projection = record["projection_metadata"]
    payload = {
        "id": str(record["index"]),
        "label": record["label"],
        "source": record["source_type"],
        "cluster": record["cluster"],
        "degree": record["degree"],
        "x": projection["x"],
        "y": projection["y"],
    }
    if projection.get("layout_role"):
        payload["layout_role"] = projection["layout_role"]
    if projection.get("relation_type"):
        payload["relation_type"] = projection["relation_type"]
    for key in ("anchor_similarity", "anchor_score", "anchor_rank"):
        if key in projection:
            payload[key] = projection[key]
    set_id = record_set_id(record)
    if set_id:
        payload.update(
            {
                "set_id": set_id,
                "set_label": record_set_label(record),
                "set_color": record_set_color(record),
            }
        )
    return payload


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
    records_by_index = {
        str(record.get("index", index)): record
        for index, record in enumerate(node_records)
        if isinstance(record, dict)
    }
    for index, node in enumerate(nodes):
        record = records_by_index.get(str(node.get("id"))) or records_by_index.get(str(index))
        if not record:
            continue
        projection = record.get("projection_metadata") if isinstance(record.get("projection_metadata"), dict) else {}
        for key in ("x", "y", "layout_role", "relation_type", "anchor_similarity", "anchor_score", "anchor_rank"):
            if key in projection:
                node[key] = projection[key]
        set_id = record_set_id(record)
        if set_id:
            node.setdefault("set_id", set_id)
            node.setdefault("set_label", record_set_label(record))
            node.setdefault("set_color", record_set_color(record))
        if include_descriptions:
            description = record.get("description", "")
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
            "projection_metadata": node.projection_metadata,
            "description": node.projection_metadata.get("description", ""),
            "relation_type": node.projection_metadata.get("relation_type", ""),
            "set_id": node.projection_metadata.get("set_id", ""),
            "set_label": node.projection_metadata.get("set_label", ""),
            "set_color": node.projection_metadata.get("set_color", ""),
        }
        for index, node in enumerate(version.nodes.all().order_by("id"))
    ]
    return graph_json_with_distances(version.graph_json, node_records, include_descriptions=True)


def normalize_title(title: str) -> str:
    title = display_label(title)
    return title[:180] if title else DEFAULT_TITLE


@transaction.atomic
def create_map_draft_from_seed(owner, *, seed: str, anchor: str = "") -> ConceptMap:
    draft = generate_seed_draft(seed, anchor=anchor)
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


def generate_seed_draft(seed: str, anchor: str = "", client: Any | None = None) -> dict[str, Any]:
    openai_client = client or _openai_client()
    interpretation = interpret_seed(seed, client=openai_client)
    source_input_count = (
        1
        if interpretation.input_mode == INPUT_MODE_SINGLE_CONCEPT
        else len([term for term in interpretation.terms if term.source_type == ConceptNode.SOURCE_USER])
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
        input_mode=interpretation.input_mode,
        generation_source="ai_seed",
        anchor=anchor,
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
    anchor: str = "",
) -> ConceptMap:
    draft = generate_graph_payload(
        raw_input,
        title=title,
        expand=expand,
        relationship_mode=relationship_mode,
        anchor=anchor,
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
def create_map_draft_from_sets(
    owner,
    *,
    sets: list[Any],
    title: str = "",
    relationship_mode: str = DEFAULT_RELATIONSHIP_MODE,
) -> ConceptMap:
    terms = terms_from_set_entries(sets)
    draft = generate_graph_payload_from_terms(
        terms,
        title=normalize_title(title) if title else fallback_title_from_terms(terms),
        raw_input=raw_input_from_terms(terms),
        relationship_mode=relationship_mode,
        input_count=len(terms),
        expanded_count=0,
        expansion_model_used=False,
        input_mode=INPUT_MODE_CONCEPT_LIST,
    )
    return ConceptMap.objects.create(
        owner=owner,
        draft_title=draft["title"],
        draft_raw_input=draft["raw_input"],
        draft_expand=False,
        draft_model_metadata=draft["model_metadata"],
        draft_graph_json=draft["graph_json"],
        draft_node_records=draft["node_records"],
        draft_edge_records=draft["edge_records"],
        draft_updated_at=timezone.now(),
    )


@transaction.atomic
def update_map_draft_from_seed(concept_map: ConceptMap, *, seed: str, anchor: str | None = None) -> ConceptMap:
    draft = generate_seed_draft(seed, anchor=_anchor_label_for_update(concept_map, anchor))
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
    anchor: str | None = None,
) -> ConceptMap:
    terms = dedupe_terms(terms)
    validate_term_count(terms)
    expanded_count = 0
    if expand_with_ai and is_multi_set_terms(terms):
        raise GraphInputError("AI expansion is not available for multi-set maps yet.")
    openai_client = _openai_client()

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
        input_mode=INPUT_MODE_CONCEPT_LIST,
        generation_source="draft_sidebar",
        anchor=_anchor_label_for_update(concept_map, anchor),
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
def update_map_draft_from_sets(
    concept_map: ConceptMap,
    *,
    sets: list[Any],
    relationship_mode: str = DEFAULT_RELATIONSHIP_MODE,
    title: str | None = None,
) -> ConceptMap:
    terms = terms_from_set_entries(sets)
    draft_title = title if title is not None else concept_map.draft_title
    draft = generate_graph_payload_from_terms(
        terms,
        title=normalize_title(draft_title) if draft_title else fallback_title_from_terms(terms),
        raw_input=raw_input_from_terms(terms),
        relationship_mode=relationship_mode,
        input_count=len(terms),
        expanded_count=0,
        expansion_model_used=False,
        input_mode=INPUT_MODE_CONCEPT_LIST,
    )
    concept_map.draft_title = draft["title"]
    concept_map.draft_raw_input = draft["raw_input"]
    concept_map.draft_expand = False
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
    if model_metadata.get("anchor"):
        refresh_anchor_overlay_from_records(remaining_records, model_metadata)
        model_metadata["layout_model"] = ALL_PAIR_DISTANCE_LAYOUT
        model_metadata.pop("anchor_layout", None)
    elif model_metadata.get("anchor_layout"):
        layout_metadata = apply_anchor_relative_projection(
            remaining_records,
            distance_records,
            layout_plan=anchor_layout_plan_from_metadata(model_metadata, remaining_records),
        )
        apply_layout_metadata(model_metadata, layout_metadata)
    else:
        apply_layout_metadata(model_metadata, {})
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


def _anchor_label_for_update(concept_map: ConceptMap, anchor: str | None) -> str:
    if anchor is not None:
        return normalize_anchor_label(anchor)
    anchor_metadata = concept_map.draft_model_metadata.get("anchor")
    if isinstance(anchor_metadata, dict):
        return normalize_anchor_label(str(anchor_metadata.get("label") or ""))
    return ""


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
    concept_sets = concept_sets_from_records(node_records)
    if concept_sets:
        metadata["map_mode"] = MAP_MODE_MULTI_SET
        metadata["sets"] = concept_sets
    else:
        metadata.pop("map_mode", None)
        metadata.pop("sets", None)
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
    anchor: str | None = None,
) -> ConceptMap:
    draft = generate_graph_payload(
        raw_input,
        title=title,
        expand=expand,
        relationship_mode=relationship_mode,
        anchor=_anchor_label_for_update(concept_map, anchor),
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
    if record.get("relation_type"):
        projection_metadata.setdefault("relation_type", record["relation_type"])
    set_id = record_set_id(record)
    if set_id:
        projection_metadata.setdefault("set_id", set_id)
        projection_metadata.setdefault("set_label", record_set_label(record))
        projection_metadata.setdefault("set_color", record_set_color(record))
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
            "relation_type": node.projection_metadata.get("relation_type", ""),
            "set_id": node.projection_metadata.get("set_id", ""),
            "set_label": node.projection_metadata.get("set_label", ""),
            "set_color": node.projection_metadata.get("set_color", ""),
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
