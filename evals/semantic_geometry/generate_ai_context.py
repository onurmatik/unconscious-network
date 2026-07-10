"""Capture the application's real AI descriptions for representative word sets."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import django


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "output/semantic-geometry/ai-context/descriptions.json"
DEFAULT_DATASETS = (
    "animals_en",
    "animals_tr",
    "plants_tr",
    "living_things_multilingual",
    "public_figures_us_tr_mixed",
    "historic_events_global_en",
    "ambiguous_animals_en",
    "nonsense_flat",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dataset", action="append", dest="datasets")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Generate production descriptions for every benchmark dataset.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "unconscious.settings")
    django.setup()

    from .datasets import DATASETS
    from maps.services import (
        INPUT_MODE_CONCEPT_LIST,
        UNKNOWN_EMBEDDING_DESCRIPTION,
        interpret_seed,
    )

    requested = {dataset.name for dataset in DATASETS} if args.all else set(args.datasets or DEFAULT_DATASETS)
    selected = [dataset for dataset in DATASETS if dataset.name in requested]
    missing = requested - {dataset.name for dataset in selected}
    if missing:
        raise SystemExit(f"Unknown datasets: {', '.join(sorted(missing))}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        payload = json.loads(args.output.read_text(encoding="utf-8"))
    else:
        payload = {"generated_at": "", "datasets": {}}
    records = payload.setdefault("datasets", {})

    for position, dataset in enumerate(selected, start=1):
        if dataset.name in records:
            print(f"[{position}/{len(selected)}] {dataset.name}: cached", flush=True)
            continue
        print(f"[{position}/{len(selected)}] {dataset.name}: describing", flush=True)
        interpretation = interpret_seed("\n".join(term.label for term in dataset.terms))
        if interpretation.input_mode != INPUT_MODE_CONCEPT_LIST:
            raise RuntimeError(f"{dataset.name} was not preserved as a concept list.")
        returned_labels = [term.label for term in interpretation.terms]
        expected_labels = [term.label for term in dataset.terms]
        if returned_labels != expected_labels:
            raise RuntimeError(f"{dataset.name} labels or order changed during interpretation.")
        missing_descriptions = [term.label for term in interpretation.terms if not term.description]
        if missing_descriptions:
            raise RuntimeError(
                f"{dataset.name} has empty descriptions: {', '.join(missing_descriptions)}"
            )
        unknown_labels = {
            term.label
            for term in dataset.terms
            if term.group in {"noise", "unstructured"}
        }
        non_neutral_unknowns = [
            term.label
            for term in interpretation.terms
            if term.label in unknown_labels
            and term.description != UNKNOWN_EMBEDDING_DESCRIPTION
        ]
        if non_neutral_unknowns:
            raise RuntimeError(
                f"{dataset.name} invented meanings for unknown labels: "
                f"{', '.join(non_neutral_unknowns)}"
            )
        records[dataset.name] = {
            "title": interpretation.title,
            "relationship_mode": interpretation.relationship_mode,
            "terms": [
                {"label": term.label, "description": term.description}
                for term in interpretation.terms
            ],
        }
        payload["generated_at"] = datetime.now(timezone.utc).isoformat()
        args.output.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(args.output)


if __name__ == "__main__":
    main()
