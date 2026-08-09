import json
import math
import re
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any, Callable

from django.conf import settings
from django.db import transaction
from django.db.models import F
from django.utils import timezone

from .geometry import (
    GeometryInputError,
    SemanticGeometryResult,
    build_semantic_geometry,
    build_semantic_geometry_variants,
)
from .models import (
    ConceptEdge,
    ConceptMap,
    ConceptMapVersion,
    ConceptNode,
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
SEMANTIC_MDS_LAYOUT = "raw_cosine_weighted_smacof_v1"
EMBEDDING_INPUT_VERSION = "label_description_v1"
DESCRIPTION_CONTEXT_VERSION = "semantic_neighborhood_single_sense_v2"
CLUSTER_LABEL_VERSION = "ai_discriminative_cluster_labels_v1"
CLUSTER_VARIANT_COUNTS = (2, 3, 4)
DEFAULT_OPENAI_EMBEDDING_MODEL = "text-embedding-3-large"
DEFAULT_OPENAI_EMBEDDING_DIMENSIONS = 1024
DEFAULT_COHERE_EMBEDDING_MODEL = "embed-multilingual-v3.0"
EMBEDDING_FALLBACK_MISSING_COHERE_KEY = "missing_cohere_api_key"
UNKNOWN_EMBEDDING_DESCRIPTION = "unknown or coined term; meaning not established by this list"
EMBEDDING_DESCRIPTION_GUIDANCE = (
    "Write embedding-helper descriptions for semantic geometry, not prose. Silently inspect the full element "
    "list and infer only well-supported broad semantic neighborhoods. Use one consistent taxonomy across the "
    "whole list. Begin each description with the most specific broad type or domain phrase that both applies "
    "to several elements and distinguishes them from other elements in this list; use that phrase verbatim for "
    "nearby elements, then add at most one distinguishing attribute. Avoid a universal parent class shared by "
    "nearly the entire list: a role or field is more informative than 'person', and a taxonomic or habitat "
    "subgroup is more informative than 'organism'. Use concise English for all helper descriptions, even when "
    "labels use other languages, so mixed-language labels share one vocabulary. Every element must receive a "
    "non-empty description. Select one contextually intended sense. Do not list alternate meanings, symbolism, "
    "trivia, dates, or unrelated facts. Do not force a fixed number of groups or output group names separately. "
    "Never infer a meaning from the sound, "
    "spelling, or morphology of an unknown token. If a label is unknown or coined and the list does not "
    "establish its meaning, give every such label exactly the same neutral description: '"
    + UNKNOWN_EMBEDDING_DESCRIPTION
    + "'. Do not invent a definition."
)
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

ProgressCallback = Callable[[int, str], None]


def _report_progress(callback: ProgressCallback | None, progress: int, message: str) -> None:
    if callback:
        callback(progress, message)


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
class ClusterInterpretation:
    cluster_id: int
    label: str
    rationale: str


@dataclass(frozen=True)
class EmbeddingRuntimeConfig:
    requested_provider: str
    provider: str
    model: str
    dimensions: int | None
    input_type: str
    fallback_reason: str = ""


def normalize_label(value: str) -> str:
    return " ".join(value.strip().split()).casefold()


def display_label(value: str) -> str:
    return " ".join(value.strip().split())


def clean_label(value: str) -> str:
    return display_label(value)[:180]


def clean_description(value: str) -> str:
    return display_label(value)[:240]


MAP_BRIEF_LAYOUT_PATTERNS = (
    r"\b(?:move|bring|put|place|position)\b.{0,80}\b(?:closer|nearer|farther|further|apart|left|right|up|down|above|below)\b",
    r"\b(?:make|keep)\b.{0,80}\b(?:closer|nearer|farther|further|apart)\b",
    r"\b(?:should|must|need(?:s)?\s+to)\s+be\s+(?:closer|nearer|farther|further|apart)\b",
    r"\b(?:too\s+far|too\s+close|reposition|rearrange)\b",
    r"\b(?:yakınlaştır|uzaklaştır|yaklaştır|konumlandır|yeniden\s+konumlandır)\w*\b",
    r"\bdaha\s+(?:yakın|uzak)\s+(?:olsun|olmalı|yap|yapalım|getir)\w*\b",
    r"\b(?:uzak|yakın)\s+olmuş\b",
    r"\b(?:yan\s+yana|birbirine\s+yakın)\s+(?:olsun|olmalı|yap|yapalım|getir)\w*\b",
)


def validate_map_brief(brief: str) -> str:
    brief = (brief or "").strip()
    if not brief:
        raise GraphInputError("Describe what this map should cover.")
    normalized = " ".join(brief.casefold().split())
    if any(re.search(pattern, normalized, flags=re.IGNORECASE) for pattern in MAP_BRIEF_LAYOUT_PATTERNS):
        raise GraphInputError(
            "Map briefs define what the map covers. Positions are calculated from semantic similarity, so "
            "layout instructions such as ‘move closer’ are not supported. Edit the item list or rewrite the "
            "brief around the intended concepts."
        )
    return brief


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


def _cohere_client():
    api_key = getattr(settings, "COHERE_API_KEY", "")
    if not api_key:
        raise OpenAISetupError("COHERE_API_KEY is required when EMBEDDING_PROVIDER=cohere.")

    import cohere

    return cohere.ClientV2(api_key=api_key)


def resolve_embedding_config() -> EmbeddingRuntimeConfig:
    requested_provider = str(
        getattr(settings, "EMBEDDING_PROVIDER", "openai")
    ).strip().casefold()
    if requested_provider not in {"openai", "cohere"}:
        raise OpenAISetupError(f"Unsupported EMBEDDING_PROVIDER: {requested_provider}.")

    provider = requested_provider
    fallback_reason = ""
    cohere_api_key = getattr(settings, "COHERE_API_KEY", "") or ""
    if requested_provider == "cohere" and not str(cohere_api_key).strip():
        provider = "openai"
        fallback_reason = EMBEDDING_FALLBACK_MISSING_COHERE_KEY

    if provider == "cohere":
        return EmbeddingRuntimeConfig(
            requested_provider=requested_provider,
            provider=provider,
            model=getattr(
                settings,
                "COHERE_EMBEDDING_MODEL",
                DEFAULT_COHERE_EMBEDDING_MODEL,
            ),
            dimensions=getattr(settings, "COHERE_EMBEDDING_DIMENSIONS", None),
            input_type=getattr(settings, "COHERE_EMBEDDING_INPUT_TYPE", "clustering"),
            fallback_reason=fallback_reason,
        )

    return EmbeddingRuntimeConfig(
        requested_provider=requested_provider,
        provider=provider,
        model=getattr(
            settings,
            "OPENAI_EMBEDDING_MODEL",
            DEFAULT_OPENAI_EMBEDDING_MODEL,
        ),
        dimensions=getattr(
            settings,
            "OPENAI_EMBEDDING_DIMENSIONS",
            DEFAULT_OPENAI_EMBEDDING_DIMENSIONS,
        ),
        input_type="default",
        fallback_reason=fallback_reason,
    )


def interpret_seed(
    seed: str,
    client: Any | None = None,
    *,
    treat_as_brief: bool = False,
) -> SeedInterpretation:
    seed = (seed or "").strip()
    if not seed:
        raise GraphInputError("Describe a set or enter at least two concepts.")

    client = client or _openai_client()
    response = client.responses.create(
        model=getattr(settings, "OPENAI_EXPANSION_MODEL", "gpt-5-mini"),
        instructions=(
            "Interpret a user's map creation input for a contextual semantic network draft. "
            "The input_kind field is authoritative. When input_kind is map_brief, treat the entire seed as one "
            "set of content requirements, even if it contains commas, semicolons, or newlines. Never split brief "
            "clauses into element labels. Generate concrete named elements that satisfy the brief, and obey its "
            "specificity, inclusion, exclusion, and naming requirements. "
            "When input_kind is auto, classify the seed as either an explicit concept_list or a single_concept "
            "request. If it is an explicit list, preserve the number, order, and semantic identity of every item; "
            "do not add, remove, merge, or reinterpret items. You may normalize whitespace, punctuation, and "
            "display casing so labels are consistent, and provide private embedding-helper descriptions. If the "
            "input is a single word, phrase, or descriptive request, expand it into a contextual "
            "hybrid field that combines etymological, semantic, contrastive, cultural-historical, and symbolic "
            f"associations. Generate about {DEFAULT_SET_ELEMENT_COUNT} concrete elements for a single concept. "
            "Choose the best relationship_mode from clustered, balanced, or broad. "
            "Infer each label's intended meaning from the seed and neighboring elements; for ambiguous labels, "
            "choose the sense that best fits the map context, such as spider as an arthropod animal in an "
            "animal context or web crawler in a web technology context. Return only concise, concrete map elements. "
            "For single-concept expansion, assign each element exactly one relation_type. "
            + EMBEDDING_DESCRIPTION_GUIDANCE
        ),
        input=json.dumps(
            {
                "seed": seed,
                "input_kind": "map_brief" if treat_as_brief else "auto",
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
                            **_concept_array_schema(
                                include_relation_type=True,
                            ),
                        },
                    },
                },
            },
        },
    )
    payload = _load_expansion_json(getattr(response, "output_text", "") or "")
    if not isinstance(payload, dict):
        payload = {}

    input_mode = str(payload.get("input_mode") or INPUT_MODE_SINGLE_CONCEPT)
    input_mode = (
        INPUT_MODE_CONCEPT_LIST
        if input_mode == INPUT_MODE_CONCEPT_LIST and not treat_as_brief
        else INPUT_MODE_SINGLE_CONCEPT
    )
    entries = _coerce_entry_list(payload.get("elements") or payload.get("concepts") or [])
    source_type = (
        ConceptNode.SOURCE_USER
        if input_mode == INPUT_MODE_CONCEPT_LIST
        else ConceptNode.SOURCE_AI_EXPANDED
    )
    terms = _terms_from_entries(entries, source_type=source_type)

    validate_term_count(terms)
    if input_mode == INPUT_MODE_CONCEPT_LIST and _missing_description_labels(terms):
        _, terms = describe_terms_context(
            terms,
            relationship_mode=str(payload.get("relationship_mode") or ""),
            client=client,
        )
    title = normalize_title(str(payload.get("title") or ""))
    if title == DEFAULT_TITLE:
        title = default_title_from_terms(terms)
    return SeedInterpretation(
        input_mode=input_mode,
        title=title,
        relationship_mode=normalize_relationship_mode(str(payload.get("relationship_mode") or "")),
        terms=terms,
    )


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
    terms = dedupe_terms(terms)
    validate_term_count(terms)
    client = client or _openai_client()
    payload: dict[str, Any] = {}
    described_terms = terms
    for attempt in range(2):
        response = client.responses.create(
            model=getattr(settings, "OPENAI_EXPANSION_MODEL", "gpt-5-mini"),
            instructions=(
                "Prepare an editable semantic network draft from a fixed element list. "
                "Do not add, remove, rename, or reorder elements. Return every input label exactly once and give "
                "every element a non-empty description. Generate a concise map title and private embedding-helper "
                "descriptions for each element. Descriptions are not shown to users; they only disambiguate labels "
                "before embeddings are created. Infer each label's intended meaning from the full element list. "
                "For ambiguous labels, choose the sense that best fits the map context, such as spider as an "
                "arthropod animal in an animal context or web crawler in a web technology context. Use the selected "
                "relationship mode only as context for the title and descriptions. "
                + EMBEDDING_DESCRIPTION_GUIDANCE
            ),
            input=json.dumps(
                {
                    "relationship_mode": normalize_relationship_mode(relationship_mode),
                    "required_labels": [term.label for term in terms],
                    "retry_number": attempt,
                    "elements": [
                        {"label": term.label, "description": term.description}
                        for term in terms
                    ],
                },
                ensure_ascii=False,
            ),
            max_output_tokens=3000,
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
                            "elements": _concept_array_schema(exact_count=len(terms)),
                        },
                    },
                },
            },
        )
        loaded = _load_expansion_json(getattr(response, "output_text", "") or "")
        payload = loaded if isinstance(loaded, dict) else {}
        descriptions = _descriptions_from_entries(_coerce_entry_list(payload.get("elements") or []))
        described_terms = [
            replace(term, description=descriptions.get(term.normalized_label, ""))
            for term in terms
        ]
        if not _missing_description_labels(described_terms):
            break
    else:
        missing = ", ".join(_missing_description_labels(described_terms))
        raise GraphInputError(f"AI did not describe every map element: {missing}.")

    title = normalize_title(str(payload.get("title") or ""))
    if title == DEFAULT_TITLE:
        title = default_title_from_terms(described_terms)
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
        "description": {"type": "string", "minLength": 1},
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


def _concept_array_schema(
    *,
    include_relation_type: bool = False,
    exact_count: int | None = None,
) -> dict[str, Any]:
    schema: dict[str, Any] = {
        "type": "array",
        "items": _concept_schema(include_relation_type=include_relation_type),
        "minItems": MIN_CONCEPTS,
        "maxItems": MAX_FINAL_CONCEPTS,
    }
    if exact_count is not None:
        schema["minItems"] = exact_count
        schema["maxItems"] = exact_count
    return schema


def _missing_description_labels(terms: list[ConceptTerm]) -> list[str]:
    return [term.label for term in terms if not clean_description(term.description)]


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


def embed_terms(
    terms: list[ConceptTerm],
    client: Any | None = None,
    *,
    embedding_config: EmbeddingRuntimeConfig | None = None,
) -> list[list[float]]:
    embedding_config = embedding_config or resolve_embedding_config()
    provider = embedding_config.provider
    inputs = [embedding_input(term) for term in terms]
    if provider == "cohere":
        client = client or _cohere_client()
        request: dict[str, Any] = {
            "model": embedding_config.model,
            "texts": inputs,
            "input_type": embedding_config.input_type,
            "embedding_types": ["float"],
        }
        if embedding_config.dimensions and embedding_config.model == "embed-v4.0":
            request["output_dimension"] = embedding_config.dimensions
        response = client.embed(**request)
        return [list(vector) for vector in response.embeddings.float]

    client = client or _openai_client()
    request = {
        "model": embedding_config.model,
        "input": inputs,
    }
    if embedding_config.dimensions:
        request["dimensions"] = embedding_config.dimensions
    response = client.embeddings.create(
        **request,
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


def default_title_from_terms(terms: list[ConceptTerm]) -> str:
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


def semantic_geometry_for_embeddings(
    embeddings: list[list[float]],
    labels: list[str],
    *,
    cluster_count: int | None = None,
) -> SemanticGeometryResult:
    try:
        return build_semantic_geometry(
            embeddings,
            labels,
            ids=[str(index) for index in range(len(embeddings))],
            cluster_count=cluster_count,
        )
    except GeometryInputError as exc:
        raise GraphInputError(str(exc)) from exc


def available_cluster_variant_counts(item_count: int) -> tuple[int, ...]:
    return tuple(count for count in CLUSTER_VARIANT_COUNTS if count <= item_count)


def default_cluster_variant_count(item_count: int) -> int:
    counts = available_cluster_variant_counts(item_count)
    if not counts:
        raise GraphInputError("A map needs at least two items for cluster variants.")
    return min(3, counts[-1])


def semantic_geometry_variants_for_embeddings(
    embeddings: list[list[float]],
    labels: list[str],
) -> dict[int, SemanticGeometryResult]:
    try:
        return build_semantic_geometry_variants(
            embeddings,
            labels,
            ids=[str(index) for index in range(len(embeddings))],
            cluster_counts=available_cluster_variant_counts(len(embeddings)),
        )
    except GeometryInputError as exc:
        raise GraphInputError(str(exc)) from exc


def _geometry_distance_records(geometry: SemanticGeometryResult) -> list[dict[str, Any]]:
    return [
        {
            "source_index": pair.source_index,
            "target_index": pair.target_index,
            "similarity": round(pair.raw_similarity, 6),
            "distance": round(pair.raw_distance, 6),
            "relative_similarity": round(pair.relative_similarity, 6),
            "cluster_distance": round(pair.cluster_distance, 6),
            "layout_distance": round(pair.layout_distance, 6),
        }
        for pair in geometry.pairs
    ]


def _member_derived_cluster_label(summary) -> str:
    label = " · ".join(summary.representative_labels)
    hidden_count = summary.size - len(summary.representative_labels)
    return f"{label} +{hidden_count}" if hidden_count else label


def _geometry_cluster_metadata(
    geometry: SemanticGeometryResult,
    interpretations: dict[int, ClusterInterpretation] | None = None,
) -> list[dict[str, Any]]:
    clusters = []
    interpretations = interpretations or {}
    for summary in geometry.clusters:
        payload = summary.as_dict()
        interpretation = interpretations.get(summary.id)
        if interpretation:
            payload.update(
                {
                    "label": interpretation.label,
                    "rationale": interpretation.rationale,
                    "label_source": CLUSTER_LABEL_VERSION,
                }
            )
        else:
            payload.update(
                {
                    "label": _member_derived_cluster_label(summary),
                    "rationale": "",
                    "label_source": "representative_members_v1",
                }
            )
        clusters.append(payload)
    return clusters


def _geometry_cluster_variant_metadata(
    geometries: dict[int, SemanticGeometryResult],
    interpretations: dict[tuple[int, int], ClusterInterpretation],
) -> list[dict[str, Any]]:
    variants = []
    for cluster_count, geometry in sorted(geometries.items()):
        cluster_diagnostics = {
            key: deepcopy(value)
            for key, value in geometry.metadata.items()
            if key.startswith("cluster_") or key == "requested_cluster_count"
        }
        variant_interpretations = {
            cluster_id: interpretation
            for (count, cluster_id), interpretation in interpretations.items()
            if count == cluster_count
        }
        variants.append(
            {
                **cluster_diagnostics,
                "clusters": _geometry_cluster_metadata(
                    geometry,
                    variant_interpretations,
                ),
            }
        )
    return variants


def _cluster_metadata_after_local_item_change(
    geometry: SemanticGeometryResult,
    previous_clusters: Any,
) -> tuple[list[dict[str, Any]], bool]:
    clusters = _geometry_cluster_metadata(geometry)
    if not isinstance(previous_clusters, list):
        return clusters, False

    annotated_previous = []
    for previous in previous_clusters:
        if (
            isinstance(previous, dict)
            and previous.get("label_source") == CLUSTER_LABEL_VERSION
            and previous.get("label")
            and previous.get("rationale")
            and isinstance(previous.get("member_labels"), list)
        ):
            annotated_previous.append(
                (
                    {normalize_label(str(label)) for label in previous["member_labels"]},
                    previous,
                )
            )

    if not annotated_previous:
        return clusters, False

    used_labels: set[str] = set()
    stale = False
    for cluster in clusters:
        member_labels = {
            normalize_label(str(label))
            for label in cluster.get("member_labels", [])
        }
        candidates = [
            (previous_members, previous)
            for previous_members, previous in annotated_previous
            if member_labels and member_labels.issubset(previous_members)
        ]
        candidates.sort(key=lambda item: (len(item[0]), normalize_label(str(item[1]["label"]))))
        if candidates:
            previous = candidates[0][1]
            normalized_previous_label = normalize_label(str(previous["label"]))
            if normalized_previous_label not in used_labels:
                cluster.update(
                    {
                        "label": str(previous["label"]),
                        "rationale": str(previous["rationale"]),
                        "label_source": CLUSTER_LABEL_VERSION,
                    }
                )
                used_labels.add(normalized_previous_label)
                continue
        stale = True
    return clusters, stale


def interpret_semantic_clusters(
    geometry: SemanticGeometryResult,
    terms: list[ConceptTerm],
    *,
    title: str = "",
    raw_input: str = "",
    client: Any,
) -> dict[int, ClusterInterpretation]:
    if not hasattr(client, "responses"):
        raise GraphInputError("AI cluster labeling requires a Responses API client.")

    terms_by_id = {str(index): term for index, term in enumerate(terms)}
    request_clusters = []
    for summary in geometry.clusters:
        request_clusters.append(
            {
                "cluster_id": summary.id,
                "members": [
                    {
                        "label": terms_by_id[str(member_id)].label,
                        "description": terms_by_id[str(member_id)].description,
                    }
                    for member_id in summary.member_ids
                ],
            }
        )

    validation_feedback: list[str] = []
    for _attempt in range(2):
        try:
            response = client.responses.create(
                model=getattr(settings, "OPENAI_EXPANSION_MODEL", "gpt-5-mini"),
                instructions=(
                    "Name already-computed semantic clusters for a reader. Do not change memberships or invent new "
                    "clusters. For every cluster, write a concise label that states the shared semantic property that "
                    "best explains why those members are grouped together and distinguishes them from the other "
                    "clusters in this map. The property must positively apply to every member; never justify a cluster "
                    "by calling its members contrasting, divergent, mixed, assorted, outliers, exceptions, or merely "
                    "included for comparison. Prefer a supported shared role, political tendency, geography, period, "
                    "domain, function, or relationship over a summary of their differences. Use a short thematic "
                    "phrase, normally two to six words; use a plural or collective phrase when the cluster has more "
                    "than one member. Never build a label "
                    "from member names, never append a member count, and never use generic labels such as Cluster, "
                    "Group, Other, or Miscellaneous. For a singleton, use its defining trait from the supplied private "
                    "description instead of merely repeating its name. Add one short rationale grounded only in the "
                    "supplied labels and private descriptions. Use the map's language when it is clear; otherwise use "
                    "concise English. Return every supplied cluster_id exactly once."
                ),
                input=json.dumps(
                    {
                        "title": title,
                        "raw_input": raw_input,
                        "clusters": request_clusters,
                        "retry_feedback": validation_feedback,
                    },
                    ensure_ascii=False,
                ),
                max_output_tokens=max(700, len(request_clusters) * 220),
                reasoning={"effort": "low"},
                store=False,
                text={
                    "verbosity": "low",
                    "format": {
                        "type": "json_schema",
                        "name": "semantic_cluster_labels",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["clusters"],
                            "properties": {
                                "clusters": {
                                    "type": "array",
                                    "minItems": len(request_clusters),
                                    "maxItems": len(request_clusters),
                                    "items": {
                                        "type": "object",
                                        "additionalProperties": False,
                                        "required": ["cluster_id", "label", "rationale"],
                                        "properties": {
                                            "cluster_id": {"type": "integer"},
                                            "label": {
                                                "type": "string",
                                                "minLength": 1,
                                                "maxLength": 60,
                                            },
                                            "rationale": {
                                                "type": "string",
                                                "minLength": 1,
                                                "maxLength": 240,
                                            },
                                        },
                                    },
                                }
                            },
                        },
                    },
                },
            )
            payload = _load_expansion_json(getattr(response, "output_text", "") or "")
        except Exception:
            payload = None

        values = payload.get("clusters") if isinstance(payload, dict) else None
        interpretations, validation_feedback = _clean_cluster_interpretations(values, geometry)
        if not validation_feedback:
            return interpretations

    raise GraphInputError(
        "AI cluster labeling did not return a complete set of explanatory labels. Regenerate the map to try again."
    )


def interpret_semantic_cluster_variants(
    geometries: dict[int, SemanticGeometryResult],
    terms: list[ConceptTerm],
    *,
    title: str = "",
    raw_input: str = "",
    client: Any,
) -> dict[tuple[int, int], ClusterInterpretation]:
    if not hasattr(client, "responses"):
        raise GraphInputError("AI cluster labeling requires a Responses API client.")

    terms_by_id = {str(index): term for index, term in enumerate(terms)}
    request_clusters = []
    for cluster_count, geometry in sorted(geometries.items()):
        for summary in geometry.clusters:
            request_clusters.append(
                {
                    "cluster_count": cluster_count,
                    "cluster_id": summary.id,
                    "members": [
                        {
                            "label": terms_by_id[str(member_id)].label,
                            "description": terms_by_id[str(member_id)].description,
                        }
                        for member_id in summary.member_ids
                    ],
                }
            )

    validation_feedback: list[str] = []
    for _attempt in range(2):
        try:
            response = client.responses.create(
                model=getattr(settings, "OPENAI_EXPANSION_MODEL", "gpt-5-mini"),
                instructions=(
                    "Name already-computed semantic cluster variants for a reader. Do not change memberships or "
                    "invent new clusters. Each result is identified by cluster_count and cluster_id; return every "
                    "supplied pair exactly once. Within each cluster_count variant, write concise, distinct labels "
                    "that state the shared semantic property applying positively to every member and distinguish "
                    "that cluster from the other clusters in the same variant. Never describe members as mixed, "
                    "contrasting, divergent, assorted, outliers, or exceptions. Prefer a supported shared role, "
                    "political tendency, geography, period, domain, function, or relationship. Use a short thematic "
                    "phrase, normally two to six words; use a plural or collective phrase for multi-member clusters. "
                    "Never build a label from member names, append a member count, or use generic labels such as "
                    "Cluster, Group, Other, or Miscellaneous. For a singleton, use its defining trait from the "
                    "supplied private description. Add one short rationale grounded only in supplied labels and "
                    "descriptions. Use the map's language when clear; otherwise use concise English. Labels may "
                    "repeat across different cluster_count variants when they describe the same stable theme."
                ),
                input=json.dumps(
                    {
                        "title": title,
                        "raw_input": raw_input,
                        "clusters": request_clusters,
                        "retry_feedback": validation_feedback,
                    },
                    ensure_ascii=False,
                ),
                max_output_tokens=max(900, len(request_clusters) * 220),
                reasoning={"effort": "low"},
                store=False,
                text={
                    "verbosity": "low",
                    "format": {
                        "type": "json_schema",
                        "name": "semantic_cluster_variant_labels",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["clusters"],
                            "properties": {
                                "clusters": {
                                    "type": "array",
                                    "minItems": len(request_clusters),
                                    "maxItems": len(request_clusters),
                                    "items": {
                                        "type": "object",
                                        "additionalProperties": False,
                                        "required": [
                                            "cluster_count",
                                            "cluster_id",
                                            "label",
                                            "rationale",
                                        ],
                                        "properties": {
                                            "cluster_count": {"type": "integer"},
                                            "cluster_id": {"type": "integer"},
                                            "label": {
                                                "type": "string",
                                                "minLength": 1,
                                                "maxLength": 60,
                                            },
                                            "rationale": {
                                                "type": "string",
                                                "minLength": 1,
                                                "maxLength": 240,
                                            },
                                        },
                                    },
                                }
                            },
                        },
                    },
                },
            )
            payload = _load_expansion_json(getattr(response, "output_text", "") or "")
        except Exception:
            payload = None

        values = payload.get("clusters") if isinstance(payload, dict) else None
        interpretations, validation_feedback = _clean_cluster_variant_interpretations(
            values,
            geometries,
        )
        if not validation_feedback:
            return interpretations

    raise GraphInputError(
        "AI cluster labeling did not return a complete set of explanatory labels. Regenerate the map to try again."
    )


def _clean_cluster_variant_interpretations(
    values: Any,
    geometries: dict[int, SemanticGeometryResult],
) -> tuple[dict[tuple[int, int], ClusterInterpretation], list[str]]:
    if not isinstance(values, list):
        return {}, ["Return a clusters array."]

    expected_counts = set(geometries)
    values_by_count: dict[int, list[Any]] = {count: [] for count in expected_counts}
    errors: list[str] = []
    for value in values:
        if not isinstance(value, dict):
            errors.append("Every cluster result must be an object.")
            continue
        cluster_count = value.get("cluster_count")
        if (
            not isinstance(cluster_count, int)
            or isinstance(cluster_count, bool)
            or cluster_count not in expected_counts
        ):
            errors.append("Every cluster_count must match a supplied variant.")
            continue
        values_by_count[cluster_count].append(value)

    interpretations: dict[tuple[int, int], ClusterInterpretation] = {}
    for cluster_count, geometry in sorted(geometries.items()):
        cleaned, variant_errors = _clean_cluster_interpretations(
            values_by_count[cluster_count],
            geometry,
        )
        interpretations.update(
            {
                (cluster_count, cluster_id): interpretation
                for cluster_id, interpretation in cleaned.items()
            }
        )
        errors.extend(
            f"Variant {cluster_count}: {error}"
            for error in variant_errors
        )
    expected_total = sum(len(geometry.clusters) for geometry in geometries.values())
    if len(values) != expected_total:
        errors.append(f"Return exactly {expected_total} cluster results across all variants.")
    return interpretations, errors


def _clean_cluster_interpretations(
    values: Any,
    geometry: SemanticGeometryResult,
) -> tuple[dict[int, ClusterInterpretation], list[str]]:
    expected = {summary.id: summary for summary in geometry.clusters}
    if not isinstance(values, list):
        return {}, ["Return a clusters array."]

    interpretations: dict[int, ClusterInterpretation] = {}
    errors: list[str] = []
    normalized_labels: set[str] = set()
    for value in values:
        if not isinstance(value, dict):
            errors.append("Every cluster result must be an object.")
            continue
        cluster_id = value.get("cluster_id")
        if not isinstance(cluster_id, int) or isinstance(cluster_id, bool) or cluster_id not in expected:
            errors.append("Every cluster_id must match a supplied cluster.")
            continue
        if cluster_id in interpretations:
            errors.append(f"Cluster {cluster_id} was returned more than once.")
            continue

        label = display_label(str(value.get("label") or ""))
        rationale = display_label(str(value.get("rationale") or ""))
        normalized = normalize_label(label)
        if not label or not rationale:
            errors.append(f"Cluster {cluster_id} needs both a label and rationale.")
            continue
        if len(label) > 60 or len(rationale) > 240:
            errors.append(f"Cluster {cluster_id} label or rationale is too long.")
            continue
        if normalized in normalized_labels:
            errors.append("Cluster labels must be distinct.")
            continue
        if _cluster_label_is_generic(label):
            errors.append(f"Cluster {cluster_id} has a generic label.")
            continue
        if _cluster_interpretation_denies_shared_property(label, rationale):
            errors.append(f"Cluster {cluster_id} must name one property shared by every member.")
            continue
        if _cluster_label_uses_only_member_names(label, expected[cluster_id]):
            errors.append(f"Cluster {cluster_id} label lists members instead of explaining their commonality.")
            continue

        normalized_labels.add(normalized)
        interpretations[cluster_id] = ClusterInterpretation(
            cluster_id=cluster_id,
            label=label,
            rationale=rationale,
        )

    missing_ids = sorted(set(expected) - set(interpretations))
    if missing_ids:
        errors.append(f"Missing valid cluster ids: {', '.join(str(value) for value in missing_ids)}.")
    if len(values) != len(expected):
        errors.append(f"Return exactly {len(expected)} cluster results.")
    return interpretations, errors


def _cluster_label_is_generic(label: str) -> bool:
    normalized = normalize_label(label).strip(" .:-_")
    words = re.findall(r"[^\W_]+", normalized, flags=re.UNICODE)
    return bool(
        re.search(r"\+\s*\d+", label)
        or len([word for word in words if not word.isdigit()]) > 8
        or {"cluster", "group", "other", "others", "misc", "miscellaneous"}.intersection(words)
    )


def _cluster_label_uses_only_member_names(label: str, summary) -> bool:
    label_tokens = [
        token.casefold()
        for token in re.findall(r"[^\W_]+", label, flags=re.UNICODE)
        if not token.isdigit()
    ]
    member_tokens = {
        token.casefold()
        for member_label in summary.member_labels
        for token in re.findall(r"[^\W_]+", member_label, flags=re.UNICODE)
    }
    return bool(label_tokens) and set(label_tokens).issubset(member_tokens)


def _cluster_interpretation_denies_shared_property(label: str, rationale: str) -> bool:
    normalized = normalize_label(f"{label} {rationale}")
    return bool(
        re.search(
            r"\b(?:contrast|contrasting|divergent|mixed|assorted|outlier|outliers|exception|exceptions)\b"
            r"|\bincluded\s+(?:only\s+)?for\s+(?:contrast|comparison)\b"
            r"|\b(?:do(?:es)?\s+not|not)\s+shar(?:e|ing)\b",
            normalized,
        )
    )


def generate_graph_payload(
    raw_input: str,
    *,
    title: str = "",
    expand: bool = False,
    relationship_mode: str = DEFAULT_RELATIONSHIP_MODE,
    anchor: str = "",
    client: Any | None = None,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    user_terms = parse_concepts(raw_input)
    openai_client = client or _openai_client()
    terms = user_terms
    mode = normalize_relationship_mode(relationship_mode)

    if expand:
        _report_progress(progress_callback, 15, "Expanding concepts with AI...")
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
        progress_callback=progress_callback,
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
    embedding_client: Any | None = None,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    terms = dedupe_terms(terms)
    validate_term_count(terms)
    concept_sets = concept_sets_from_terms(terms)
    openai_client = client or _openai_client()
    mode = normalize_relationship_mode(relationship_mode)
    mode_settings = relationship_mode_settings(mode)

    embedding_config = resolve_embedding_config()
    if embedding_client is None:
        embedding_client = (
            openai_client if embedding_config.provider == "openai" else _cohere_client()
        )
    _report_progress(progress_callback, 38, "Generating semantic embeddings...")
    embeddings = embed_terms(
        terms,
        client=embedding_client,
        embedding_config=embedding_config,
    )
    if len(embeddings) != len(terms):
        raise GraphInputError("Embedding response did not match the concept count.")
    _report_progress(progress_callback, 52, "Calculating semantic geometry and cluster variants...")
    geometry_variants = semantic_geometry_variants_for_embeddings(
        embeddings,
        [term.label for term in terms],
    )
    default_cluster_count = default_cluster_variant_count(len(terms))
    geometry = geometry_variants[default_cluster_count]
    _report_progress(progress_callback, 60, "Interpreting semantic cluster variants with AI...")
    cluster_interpretations = interpret_semantic_cluster_variants(
        geometry_variants,
        terms,
        title=title,
        raw_input=raw_input,
        client=openai_client,
    )
    cluster_variants = _geometry_cluster_variant_metadata(
        geometry_variants,
        cluster_interpretations,
    )
    default_cluster_interpretations = {
        cluster_id: interpretation
        for (cluster_count, cluster_id), interpretation in cluster_interpretations.items()
        if cluster_count == default_cluster_count
    }
    _report_progress(progress_callback, 72, "Building map relationships...")

    edge_records = build_edge_records(
        embeddings,
        threshold=mode_settings["threshold"],
        top_k=mode_settings["top_k"],
        weight_curve=mode_settings["weight_curve"],
    )
    distance_records = _geometry_distance_records(geometry)
    clusters = [point.cluster_id for point in geometry.points]
    coordinates = [(point.x, point.y) for point in geometry.points]
    node_records = build_node_records(
        terms,
        embeddings,
        clusters,
        edge_records,
        coordinates=coordinates,
    )
    _report_progress(progress_callback, 82, "Preparing AI anchor suggestions...")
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
        "embedding_provider_requested": embedding_config.requested_provider,
        "embedding_provider": embedding_config.provider,
        "embedding_model": embedding_config.model,
        "embedding_input_type": embedding_config.input_type,
        "embedding_dimensions": len(embeddings[0]) if embeddings else 0,
        "embedding_input_version": EMBEDDING_INPUT_VERSION,
        "description_context_version": (
            DESCRIPTION_CONTEXT_VERSION if any(term.description for term in terms) else ""
        ),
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
        **geometry.metadata,
        "clusters": _geometry_cluster_metadata(
            geometry,
            default_cluster_interpretations,
        ),
        "default_cluster_count": default_cluster_count,
        "cluster_variants": cluster_variants,
        "cluster_label_version": CLUSTER_LABEL_VERSION,
        "input_mode": normalize_input_mode(input_mode),
        "expansion_mode": EXPANSION_MODE_CONTEXTUAL_HYBRID,
        "anchor_suggestions": anchor_suggestion_payload(anchor_suggestions),
    }
    if embedding_config.fallback_reason:
        model_metadata["embedding_fallback_reason"] = embedding_config.fallback_reason
    if concept_sets:
        model_metadata["map_mode"] = MAP_MODE_MULTI_SET
        model_metadata["sets"] = concept_sets
    if generation_source:
        model_metadata["generation_source"] = generation_source
    graph_json["meta"].update(model_metadata)

    _report_progress(progress_callback, 94, "Saving the generated draft...")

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
    embedding_client: Any | None = None,
    embedding_config: EmbeddingRuntimeConfig | None = None,
) -> dict[str, Any]:
    anchor_label = normalize_anchor_label(anchor)
    if not anchor_label:
        clear_anchor_overlay(node_records)
        return {}

    embedding_config = embedding_config or resolve_embedding_config()
    if embedding_client is None:
        embedding_client = (
            client if embedding_config.provider == "openai" else _cohere_client()
        )

    anchor_term = describe_anchor_context(anchor_label, terms, client=client)
    anchor_embeddings = embed_terms(
        [anchor_term],
        client=embedding_client,
        embedding_config=embedding_config,
    )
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
        "label": anchor_label,
        "embedding_text": embedding_input(anchor_term),
        "provider": embedding_config.provider,
        "model": embedding_config.model,
        "similarity_min": round(similarity_min, 6),
        "similarity_max": round(similarity_max, 6),
        "similarity_metric": "cosine",
        "score_method": "within_map_min_max",
        "rank_method": "descending_similarity",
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
    return ConceptTerm(
        label=label,
        normalized_label=normalize_label(label),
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



def relationship_weight(similarity: float, weight_curve: str = "linear") -> float:
    similarity = max(0.0, min(1.0, similarity))
    if weight_curve == "square":
        return similarity * similarity
    if weight_curve == "sqrt":
        return math.sqrt(similarity)
    return similarity


def build_node_records(
    terms: list[ConceptTerm],
    embeddings: list[list[float]],
    clusters: list[int],
    edge_records: list[dict[str, Any]],
    *,
    coordinates: list[tuple[float, float]],
) -> list[dict[str, Any]]:
    if len(embeddings) != len(terms) or len(clusters) != len(terms):
        raise GraphInputError("Node geometry did not match the concept count.")
    if len(coordinates) != len(terms):
        raise GraphInputError("Projection coordinates did not match the concept count.")
    degree = {index: 0 for index in range(len(terms))}
    for edge in edge_records:
        degree[edge["source_index"]] += 1
        degree[edge["target_index"]] += 1

    records = []
    for index, term in enumerate(terms):
        x, y = coordinates[index]
        projection = {
            "x": round(x, 6),
            "y": round(y, 6),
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


def _graph_distance_payload(record: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "source": str(record["source_index"]),
        "target": str(record["target_index"]),
        "similarity": record["similarity"],
        "distance": record["distance"],
    }
    for key in ("relative_similarity", "cluster_distance", "layout_distance"):
        if key in record:
            payload[key] = record[key]
    return payload


def build_graph_json(
    node_records: list[dict[str, Any]],
    edge_records: list[dict[str, Any]],
    distance_records: list[dict[str, Any]],
    *,
    threshold: float = DEFAULT_THRESHOLD,
    top_k: int = DEFAULT_TOP_K,
) -> dict[str, Any]:
    expected_distance_count = len(node_records) * (len(node_records) - 1) // 2
    if len(distance_records) != expected_distance_count:
        raise GraphInputError(
            f"Semantic geometry requires {expected_distance_count} all-pair distance records."
        )
    if any(
        "relative_similarity" not in record
        or "cluster_distance" not in record
        or "layout_distance" not in record
        for record in distance_records
    ):
        raise GraphInputError("Semantic geometry distance records are incomplete.")
    concept_sets = concept_sets_from_records(node_records)
    meta = {
        "node_count": len(node_records),
        "edge_count": len(edge_records),
        "distance_count": len(distance_records),
        "layout_model": SEMANTIC_MDS_LAYOUT,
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
        "distances": [_graph_distance_payload(record) for record in distance_records],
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


def strict_graph_json_payload(
    graph_json: dict[str, Any] | None,
    node_records: list[dict[str, Any]],
    *,
    include_descriptions: bool = False,
) -> dict[str, Any]:
    if not isinstance(graph_json, dict):
        raise GraphInputError("Semantic graph payload is missing.")
    payload = dict(graph_json)
    payload["meta"] = dict(payload.get("meta") or {})
    if payload["meta"].get("layout_model") != SEMANTIC_MDS_LAYOUT:
        raise GraphInputError("Only raw_cosine_weighted_smacof_v1 graph payloads are supported.")

    graph_nodes = payload.get("nodes")
    if not isinstance(graph_nodes, list) or len(graph_nodes) < MIN_CONCEPTS:
        raise GraphInputError("Semantic graph payload must contain at least two nodes.")
    if len(node_records) != len(graph_nodes):
        raise GraphInputError("Persisted graph nodes do not match their node records.")
    payload["nodes"] = _graph_nodes_for_payload(
        graph_nodes,
        node_records,
        include_descriptions=include_descriptions,
    )
    coordinate_radius = payload["meta"].get("coordinate_max_radius")
    if not _is_finite_number(coordinate_radius) or coordinate_radius <= 0:
        raise GraphInputError("Semantic graph coordinate_max_radius is invalid.")
    node_ids: set[str] = set()
    coordinate_pairs: set[tuple[float, float]] = set()
    for node in payload["nodes"]:
        node_id = node.get("id")
        x = node.get("x")
        y = node.get("y")
        if not isinstance(node_id, str) or not node_id or node_id in node_ids:
            raise GraphInputError("Semantic graph node ids must be unique strings.")
        if not _is_finite_number(x) or not _is_finite_number(y):
            raise GraphInputError("Semantic graph node coordinates must be finite numbers.")
        if math.hypot(x, y) > coordinate_radius + 0.00001:
            raise GraphInputError("Semantic graph node coordinates exceed coordinate_max_radius.")
        if not isinstance(node.get("cluster"), int) or isinstance(node.get("cluster"), bool):
            raise GraphInputError("Semantic graph node cluster ids must be integers.")
        node_ids.add(node_id)
        coordinate_pairs.add((float(x), float(y)))
    if len(coordinate_pairs) < 2:
        raise GraphInputError("Semantic graph node coordinates are degenerate.")

    if not isinstance(payload.get("edges"), list):
        raise GraphInputError("Semantic graph edges must be a list.")
    expected_distance_count = len(payload["nodes"]) * (len(payload["nodes"]) - 1) // 2
    distances = payload.get("distances")
    if not isinstance(distances, list) or len(distances) != expected_distance_count:
        raise GraphInputError(
            f"Semantic graph payload requires {expected_distance_count} all-pair distances."
        )
    pair_keys: set[tuple[str, str]] = set()
    for record in distances:
        if not isinstance(record, dict):
            raise GraphInputError("Semantic graph distance records must be objects.")
        if any(
            not _is_finite_number(record.get(key))
            for key in (
                "similarity",
                "distance",
                "relative_similarity",
                "cluster_distance",
                "layout_distance",
            )
        ):
            raise GraphInputError("Semantic graph distance records are incomplete.")
        if (
            not -1.0 <= float(record["similarity"]) <= 1.0
            or not 0.0 <= float(record["distance"]) <= 2.0
            or not -1.0 <= float(record["relative_similarity"]) <= 1.0
            or not 0.0 <= float(record["cluster_distance"]) <= 1.0
            or not 0.0 <= float(record["layout_distance"]) <= 2.0
            or abs(float(record["distance"]) - (1.0 - float(record["similarity"]))) > 0.000002
            or abs(float(record["layout_distance"]) - float(record["distance"])) > 0.000001
        ):
            raise GraphInputError(
                "Semantic graph raw cosine and layout distances are inconsistent."
            )
        source = record.get("source")
        target = record.get("target")
        if (
            not isinstance(source, str)
            or not isinstance(target, str)
            or source not in node_ids
            or target not in node_ids
            or source == target
        ):
            raise GraphInputError("Semantic graph distance node references are invalid.")
        pair_key = tuple(sorted((source, target)))
        if pair_key in pair_keys:
            raise GraphInputError("Semantic graph distance pairs must be unique.")
        pair_keys.add(pair_key)
    clusters = payload["meta"].get("clusters")
    if not isinstance(clusters, list) or not clusters:
        raise GraphInputError("Semantic graph cluster metadata is missing.")
    if (
        not isinstance(payload["meta"].get("cluster_count"), int)
        or isinstance(payload["meta"].get("cluster_count"), bool)
        or payload["meta"]["cluster_count"] != len(clusters)
    ):
        raise GraphInputError("Semantic graph cluster_count is inconsistent.")
    cluster_ids: set[int] = set()
    for cluster in clusters:
        if not isinstance(cluster, dict):
            raise GraphInputError("Semantic graph cluster records must be objects.")
        cluster_id = cluster.get("id")
        if (
            not isinstance(cluster_id, int)
            or isinstance(cluster_id, bool)
            or cluster_id in cluster_ids
            or not isinstance(cluster.get("label"), str)
            or not cluster["label"].strip()
        ):
            raise GraphInputError("Semantic graph cluster ids and labels are invalid.")
        cluster_ids.add(cluster_id)
    if any(node["cluster"] not in cluster_ids for node in payload["nodes"]):
        raise GraphInputError("Semantic graph node clusters do not match meta.clusters.")

    variants = payload["meta"].get("cluster_variants")
    if variants is not None:
        if not isinstance(variants, list) or not variants:
            raise GraphInputError("Semantic graph cluster_variants must be a non-empty list.")
        expected_counts = set(available_cluster_variant_counts(len(payload["nodes"])))
        default_cluster_count = payload["meta"].get("default_cluster_count")
        if (
            not isinstance(default_cluster_count, int)
            or isinstance(default_cluster_count, bool)
            or default_cluster_count != default_cluster_variant_count(len(payload["nodes"]))
        ):
            raise GraphInputError("Semantic graph default_cluster_count is invalid.")

        variants_by_count: dict[int, dict[str, Any]] = {}
        assignments_by_count: dict[int, dict[str, int]] = {}
        for variant in variants:
            if not isinstance(variant, dict):
                raise GraphInputError("Every cluster variant must be an object.")
            variant_count = variant.get("cluster_count")
            variant_clusters = variant.get("clusters")
            if (
                not isinstance(variant_count, int)
                or isinstance(variant_count, bool)
                or variant_count in variants_by_count
                or variant_count not in expected_counts
                or not isinstance(variant_clusters, list)
                or len(variant_clusters) != variant_count
                or variant.get("requested_cluster_count") != variant_count
                or variant.get("cluster_method") != "average_linkage_fixed_count_v1"
                or variant.get("cluster_selection_mode") != "fixed_count"
                or not _is_finite_number(variant.get("cluster_silhouette"))
            ):
                raise GraphInputError("Semantic graph cluster variant metadata is invalid.")

            variant_cluster_ids: set[int] = set()
            node_assignments: dict[str, int] = {}
            for cluster in variant_clusters:
                if not isinstance(cluster, dict):
                    raise GraphInputError("Every cluster variant record must be an object.")
                cluster_id = cluster.get("id")
                member_ids = cluster.get("member_ids")
                if (
                    not isinstance(cluster_id, int)
                    or isinstance(cluster_id, bool)
                    or cluster_id in variant_cluster_ids
                    or not isinstance(cluster.get("label"), str)
                    or not cluster["label"].strip()
                    or not isinstance(member_ids, list)
                    or not member_ids
                    or any(not isinstance(member_id, str) for member_id in member_ids)
                    or len(member_ids) != len(set(member_ids))
                    or cluster.get("size") != len(member_ids)
                ):
                    raise GraphInputError("Semantic graph cluster variant records are invalid.")
                if any(member_id in node_assignments for member_id in member_ids):
                    raise GraphInputError("Cluster variant members must appear exactly once.")
                variant_cluster_ids.add(cluster_id)
                node_assignments.update({member_id: cluster_id for member_id in member_ids})
            if set(node_assignments) != node_ids:
                raise GraphInputError("Every cluster variant must cover every graph node exactly once.")
            variants_by_count[variant_count] = variant
            assignments_by_count[variant_count] = node_assignments

        if set(variants_by_count) != expected_counts:
            raise GraphInputError("Semantic graph cluster variants are incomplete.")
        default_variant = variants_by_count[default_cluster_count]
        if (
            payload["meta"]["cluster_count"] != default_cluster_count
            or payload["meta"]["clusters"] != default_variant["clusters"]
            or any(
                node["cluster"] != assignments_by_count[default_cluster_count][node["id"]]
                for node in payload["nodes"]
            )
        ):
            raise GraphInputError("Top-level cluster metadata must match the default variant.")

    anchor = payload["meta"].get("anchor")
    if anchor is not None:
        if not isinstance(anchor, dict) or not isinstance(anchor.get("label"), str) or not anchor["label"].strip():
            raise GraphInputError("Semantic graph anchor metadata is invalid.")
        for node in payload["nodes"]:
            score = node.get("anchor_score")
            similarity = node.get("anchor_similarity")
            rank = node.get("anchor_rank")
            if (
                not _is_finite_number(score)
                or not 0.0 <= float(score) <= 1.0
                or not _is_finite_number(similarity)
                or not -1.0 <= float(similarity) <= 1.0
                or not isinstance(rank, int)
                or isinstance(rank, bool)
            ):
                raise GraphInputError("Every anchored node needs a bounded score, cosine similarity, and integer rank.")
        ranked_nodes = sorted(
            payload["nodes"],
            key=lambda node: (-float(node["anchor_similarity"]), str(node.get("label") or "")),
        )
        if any(node["anchor_rank"] != rank for rank, node in enumerate(ranked_nodes, start=1)):
            raise GraphInputError("Semantic graph anchor ranks do not match descending similarity.")
    return payload


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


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
    for node in nodes:
        record = records_by_index.get(str(node.get("id")))
        if not record:
            raise GraphInputError("Persisted graph node id does not match a node record.")
        projection = record.get("projection_metadata")
        if not isinstance(projection, dict) or "x" not in projection or "y" not in projection:
            raise GraphInputError("Persisted node projection metadata is incomplete.")
        for key in ("x", "y", "relation_type", "anchor_similarity", "anchor_score", "anchor_rank"):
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
        raise GraphInputError("Semantic graph nodes must be objects.")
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
    graph = strict_graph_json_payload(version.graph_json, node_records, include_descriptions=True)
    from .anchors import graph_with_default_anchor

    graph, _active_anchor = graph_with_default_anchor(
        graph,
        version.concept_map,
        version=version,
    )
    return graph


def normalize_title(title: str) -> str:
    title = display_label(title)
    return title[:180] if title else DEFAULT_TITLE


def create_map_draft_from_seed(
    owner,
    *,
    seed: str,
    anchor: str | None = "",
    progress_callback: ProgressCallback | None = None,
) -> ConceptMap:
    seed = validate_map_brief(seed)
    draft = generate_seed_draft(seed, anchor="", progress_callback=progress_callback)
    concept_map = ConceptMap.objects.create(
        owner=owner,
        draft_title=draft["title"],
        draft_brief=seed,
        draft_raw_input=draft["raw_input"],
        draft_expand=draft["expand"],
        draft_model_metadata=draft["model_metadata"],
        draft_graph_json=draft["graph_json"],
        draft_node_records=draft["node_records"],
        draft_edge_records=draft["edge_records"],
        draft_updated_at=timezone.now(),
    )
    if anchor:
        from .anchors import upsert_legacy_owner_anchor

        upsert_legacy_owner_anchor(concept_map, anchor, target="draft")
    return concept_map


def generate_seed_draft(
    seed: str,
    anchor: str = "",
    client: Any | None = None,
    progress_callback: ProgressCallback | None = None,
    treat_as_brief: bool = False,
) -> dict[str, Any]:
    seed = validate_map_brief(seed)
    openai_client = client or _openai_client()
    _report_progress(progress_callback, 12, "Interpreting the map seed with AI...")
    interpretation = interpret_seed(
        seed,
        client=openai_client,
        treat_as_brief=treat_as_brief,
    )
    _report_progress(progress_callback, 28, "Preparing concepts for the map...")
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
        generation_source="ai_brief" if treat_as_brief else "ai_seed",
        anchor=anchor,
        client=openai_client,
        progress_callback=progress_callback,
    )


@transaction.atomic
def create_map_draft(
    owner,
    *,
    title: str,
    raw_input: str,
    expand: bool = False,
    relationship_mode: str = DEFAULT_RELATIONSHIP_MODE,
    anchor: str | None = "",
) -> ConceptMap:
    draft = generate_graph_payload(
        raw_input,
        title=title,
        expand=expand,
        relationship_mode=relationship_mode,
        anchor="",
    )
    concept_map = ConceptMap.objects.create(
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
    if anchor:
        from .anchors import upsert_legacy_owner_anchor

        upsert_legacy_owner_anchor(concept_map, anchor, target="draft")
    return concept_map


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
        title=normalize_title(title) if title else default_title_from_terms(terms),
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
def update_map_draft_from_seed(
    concept_map: ConceptMap,
    *,
    seed: str,
    anchor: str | None = None,
    progress_callback: ProgressCallback | None = None,
    treat_as_brief: bool = False,
) -> ConceptMap:
    seed = validate_map_brief(seed)
    draft = generate_seed_draft(
        seed,
        anchor="",
        progress_callback=progress_callback,
        treat_as_brief=treat_as_brief,
    )
    concept_map.draft_title = draft["title"]
    concept_map.draft_brief = seed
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
            "draft_brief",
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
    if anchor is not None:
        from .anchors import upsert_legacy_owner_anchor

        upsert_legacy_owner_anchor(concept_map, anchor, target="draft")
    return concept_map


def update_map_draft_from_terms(
    concept_map: ConceptMap,
    *,
    terms: list[ConceptTerm],
    relationship_mode: str = DEFAULT_RELATIONSHIP_MODE,
    expand_with_ai: bool = False,
    anchor: str | None = None,
    progress_callback: ProgressCallback | None = None,
) -> ConceptMap:
    terms = dedupe_terms(terms)
    validate_term_count(terms)
    expanded_count = 0
    if expand_with_ai and is_multi_set_terms(terms):
        raise GraphInputError("AI expansion is not available for multi-set maps yet.")
    openai_client = _openai_client()

    if expand_with_ai and len(terms) < MAX_FINAL_CONCEPTS:
        _report_progress(progress_callback, 12, "Expanding concepts with AI...")
        expansion = expand_concept_context(terms, client=openai_client)
        terms = apply_descriptions(terms, expansion.descriptions_by_normalized_label)
        before_count = len(terms)
        terms = dedupe_terms(terms + expansion.expanded_terms)
        if len(terms) > MAX_FINAL_CONCEPTS:
            terms = terms[:MAX_FINAL_CONCEPTS]
        expanded_count = max(0, len(terms) - before_count)

    mode = normalize_relationship_mode(relationship_mode)
    _report_progress(progress_callback, 26, "Describing concepts with AI...")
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
        anchor="",
        client=openai_client,
        progress_callback=progress_callback,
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
    if anchor is not None:
        from .anchors import upsert_legacy_owner_anchor

        upsert_legacy_owner_anchor(concept_map, anchor, target="draft")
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
        title=normalize_title(draft_title) if draft_title else default_title_from_terms(terms),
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

    remaining_records: list[dict[str, Any]] = []
    for index, record in enumerate(node_records):
        if index == element_index:
            continue
        new_index = len(remaining_records)
        record["index"] = new_index
        remaining_records.append(record)

    embeddings = _embeddings_from_node_records(remaining_records)
    model_metadata = _draft_metadata_after_local_item_change(concept_map, remaining_records)
    previous_clusters = model_metadata.get("clusters")
    previous_variants = {
        variant.get("cluster_count"): variant
        for variant in (model_metadata.get("cluster_variants") or [])
        if isinstance(variant, dict)
        and isinstance(variant.get("cluster_count"), int)
    }
    geometry_variants = semantic_geometry_variants_for_embeddings(
        embeddings,
        [str(record["label"]) for record in remaining_records],
    )
    default_cluster_count = default_cluster_variant_count(len(remaining_records))
    geometry = geometry_variants[default_cluster_count]
    remaining_edges = build_edge_records(
        embeddings,
        threshold=float(model_metadata["threshold"]),
        top_k=int(model_metadata["top_k"]),
        weight_curve=str(model_metadata["weight_curve"]),
    )
    distance_records = _geometry_distance_records(geometry)
    _apply_semantic_geometry_to_node_records(remaining_records, geometry)
    _refresh_node_degrees(remaining_records, remaining_edges)
    cluster_variants = []
    default_clusters = []
    default_labels_stale = False
    for cluster_count, variant_geometry in sorted(geometry_variants.items()):
        previous_variant = previous_variants.get(cluster_count) or {}
        previous_variant_clusters = previous_variant.get("clusters")
        if previous_variant_clusters is None and cluster_count == default_cluster_count:
            previous_variant_clusters = previous_clusters
        clusters, labels_stale = _cluster_metadata_after_local_item_change(
            variant_geometry,
            previous_variant_clusters,
        )
        variant_metadata = {
            key: deepcopy(value)
            for key, value in variant_geometry.metadata.items()
            if key.startswith("cluster_") or key == "requested_cluster_count"
        }
        variant_metadata["clusters"] = clusters
        if labels_stale:
            variant_metadata["cluster_labels_stale"] = True
        cluster_variants.append(variant_metadata)
        if cluster_count == default_cluster_count:
            default_clusters = clusters
            default_labels_stale = labels_stale

    cluster_metadata = {
        key: deepcopy(value)
        for key, value in geometry.metadata.items()
        if key.startswith("cluster_") or key == "requested_cluster_count"
    }
    cluster_metadata.update(
        {
            "clusters": default_clusters,
            "default_cluster_count": default_cluster_count,
            "cluster_variants": cluster_variants,
            "cluster_label_version": CLUSTER_LABEL_VERSION,
        }
    )
    if default_labels_stale:
        cluster_metadata["cluster_labels_stale"] = True
    _replace_layout_metadata(model_metadata, geometry.metadata)
    _replace_cluster_metadata(model_metadata, cluster_metadata)
    model_metadata["embedding_dimensions"] = len(embeddings[0])
    model_metadata["embedding_input_version"] = EMBEDDING_INPUT_VERSION
    model_metadata.pop("anchor", None)
    clear_anchor_overlay(remaining_records)
    graph_json = build_graph_json(
        remaining_records,
        remaining_edges,
        distance_records,
        threshold=float(model_metadata["threshold"]),
        top_k=int(model_metadata["top_k"]),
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


def _replace_cluster_metadata(
    metadata: dict[str, Any],
    cluster_metadata: dict[str, Any],
) -> None:
    for key in list(metadata):
        if key == "clusters" or key == "requested_cluster_count" or key.startswith("cluster_"):
            metadata.pop(key, None)
    metadata.update(deepcopy(cluster_metadata))


def _replace_layout_metadata(
    metadata: dict[str, Any],
    geometry_metadata: dict[str, Any],
) -> None:
    direct_keys = {
        "coordinate_max_radius",
        "distance_metric",
        "relative_similarity_metric",
        "relative_vector_model",
        "centering_applied",
        "centering_min_items",
    }
    prefixes = (
        "layout_",
        "projection_",
        "neighbor_",
        "weighted_projection_",
        "cluster_centering_",
    )
    for key in list(metadata):
        if key in direct_keys or key.startswith(prefixes):
            metadata.pop(key, None)
    metadata.update(
        deepcopy(
            {
                key: value
                for key, value in geometry_metadata.items()
                if not key.startswith("cluster_") and key != "requested_cluster_count"
            }
        )
    )
    if "cluster_centering_applied" in geometry_metadata:
        metadata["cluster_centering_applied"] = deepcopy(
            geometry_metadata["cluster_centering_applied"]
        )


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


def _apply_semantic_geometry_to_node_records(
    node_records: list[dict[str, Any]],
    geometry: SemanticGeometryResult,
) -> None:
    if len(node_records) != len(geometry.points):
        raise GraphInputError("Semantic geometry did not match the concept count.")
    for record, point in zip(node_records, geometry.points, strict=True):
        if not isinstance(record.get("projection_metadata"), dict):
            raise GraphInputError("Draft item projection metadata is missing.")
        projection = dict(record["projection_metadata"])
        projection["x"] = round(point.x, 6)
        projection["y"] = round(point.y, 6)
        record["projection_metadata"] = projection
        record["cluster"] = point.cluster_id


def _embeddings_from_node_records(node_records: list[dict[str, Any]]) -> list[list[float]]:
    embeddings = []
    for record in node_records:
        embedding = record.get("embedding_vector")
        if not isinstance(embedding, list):
            raise GraphInputError("Every draft item must have a stored embedding vector.")
        embeddings.append(embedding)
    return embeddings


def _draft_metadata_after_local_item_change(
    concept_map: ConceptMap,
    node_records: list[dict[str, Any]],
) -> dict[str, Any]:
    metadata = dict(concept_map.draft_model_metadata or {})
    metadata.pop("anchor", None)
    if metadata.get("layout_model") != SEMANTIC_MDS_LAYOUT:
        raise GraphInputError("Only current semantic projection drafts can be edited.")
    mode = normalize_relationship_mode(metadata.get("relationship_mode"))
    mode_settings = relationship_mode_settings(mode)
    input_count = len(
        [record for record in node_records if record.get("source_type") == ConceptNode.SOURCE_USER]
    )
    metadata.update(
        {
            "relationship_mode": mode,
            "relationship_mode_label": mode_settings["label"],
            "threshold": mode_settings["threshold"],
            "top_k": mode_settings["top_k"],
            "weight_curve": mode_settings["weight_curve"],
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
        anchor="",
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
    if anchor is not None:
        from .anchors import upsert_legacy_owner_anchor

        upsert_legacy_owner_anchor(concept_map, anchor, target="draft")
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

    node_records = deepcopy(concept_map.draft_node_records or [])
    clear_anchor_overlay(node_records)
    model_metadata = deepcopy(concept_map.draft_model_metadata or {})
    model_metadata.pop("anchor", None)
    graph_json = strict_graph_json_payload(concept_map.draft_graph_json, concept_map.draft_node_records)
    from .anchors import base_graph_payload

    graph_json = base_graph_payload(graph_json)
    version = ConceptMapVersion.objects.create(
        concept_map=concept_map,
        version_number=next_number,
        title=concept_map.draft_title or DEFAULT_TITLE,
        brief=concept_map.draft_brief,
        raw_input=concept_map.draft_raw_input,
        expand=concept_map.draft_expand,
        model_metadata=model_metadata,
        graph_json=graph_json,
    )
    node_by_index = _create_version_nodes(version, node_records)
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
            "projection_metadata": dict(node.projection_metadata or {}),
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
    clear_anchor_overlay(node_records)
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
    model_metadata = deepcopy(version.model_metadata or {})
    model_metadata.pop("anchor", None)
    graph_json = strict_graph_json_payload(version.graph_json, node_records)
    from .anchors import base_graph_payload

    graph_json = base_graph_payload(graph_json)
    return ConceptMap.objects.create(
        owner=owner,
        forked_from_version=version,
        draft_title=title[:180],
        draft_brief=version.brief,
        draft_raw_input=version.raw_input,
        draft_expand=version.expand,
        draft_model_metadata=model_metadata,
        draft_graph_json=graph_json,
        draft_node_records=node_records,
        draft_edge_records=edge_records,
        draft_updated_at=timezone.now(),
    )


def _node_degree(node: ConceptNode) -> int:
    return node.outgoing_edges.count() + node.incoming_edges.count()


def latest_published_versions(limit: int = 20):
    return (
        ConceptMap.objects.filter(latest_published_version__isnull=False)
        .select_related("owner", "owner__profile", "latest_published_version")
        .order_by(F("latest_published_version__published_at").desc(nulls_last=True))[:limit]
    )


def version_payload(version: ConceptMapVersion, request_user=None) -> dict[str, Any]:
    concept_map = version.concept_map
    is_owner = bool(request_user and request_user.is_authenticated and concept_map.owner_id == request_user.id)
    graph = graph_json_for_version(version)
    from .anchors import anchor_collection_payload

    anchor_collection = anchor_collection_payload(concept_map, request_user)
    active_anchor = graph.get("meta", {}).get("anchor") or {}
    return {
        "public_id": str(concept_map.public_id),
        "version": version.version_number,
        "title": version.title,
        "owner": _owner_payload(concept_map.owner),
        "published_at": version.published_at.isoformat(),
        "is_owner": is_owner,
        "is_latest": concept_map.latest_published_version_id == version.id,
        "forked_from": _fork_payload(concept_map.forked_from_version),
        "graph": graph,
        "meta": graph.get("meta", {}),
        "anchors": anchor_collection["anchors"],
        "active_anchor_id": active_anchor.get("id"),
        "anchor_limit": anchor_collection["limit"],
    }


def draft_payload(concept_map: ConceptMap, request_user=None) -> dict[str, Any]:
    is_owner = bool(request_user and request_user.is_authenticated and concept_map.owner_id == request_user.id)
    graph = strict_graph_json_payload(
        concept_map.draft_graph_json,
        concept_map.draft_node_records,
        include_descriptions=is_owner,
    )
    from .anchors import anchor_collection_payload, graph_with_default_anchor

    graph, _active_anchor = graph_with_default_anchor(graph, concept_map)
    anchor_collection = anchor_collection_payload(concept_map, request_user)
    active_anchor = graph.get("meta", {}).get("anchor") or {}
    return {
        "public_id": str(concept_map.public_id),
        "title": concept_map.draft_title or DEFAULT_TITLE,
        "brief": concept_map.draft_brief if is_owner else "",
        "owner": _owner_payload(concept_map.owner),
        "is_owner": is_owner,
        "has_unpublished_changes": concept_map.has_unpublished_changes,
        "graph": graph,
        "meta": graph.get("meta", {}),
        "anchors": anchor_collection["anchors"],
        "active_anchor_id": active_anchor.get("id"),
        "anchor_limit": anchor_collection["limit"],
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
