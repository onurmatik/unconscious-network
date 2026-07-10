"""Embedding-provider adapters with deterministic local caching."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

import cohere
from dotenv import load_dotenv
from openai import OpenAI


@dataclass(frozen=True)
class EmbeddingConfig:
    provider: str
    model: str
    dimensions: int
    input_type: str = ""
    languages: tuple[str, ...] = ()

    @property
    def key(self) -> str:
        parts = [self.provider, self.model, str(self.dimensions)]
        if self.input_type:
            parts.append(self.input_type)
        return "__".join(parts).replace("/", "-")

    def supports_language(self, language: str) -> bool:
        return not self.languages or language in self.languages


def configs_for_profile(profile: str, providers: Iterable[str]) -> list[EmbeddingConfig]:
    requested = set(providers)
    configs: list[EmbeddingConfig] = []
    if "openai" in requested:
        if profile == "core":
            configs.extend(
                (
                    EmbeddingConfig("openai", "text-embedding-3-small", 1536),
                    EmbeddingConfig("openai", "text-embedding-3-large", 1024),
                    EmbeddingConfig("openai", "text-embedding-3-large", 3072),
                )
            )
        else:
            configs.extend(
                EmbeddingConfig("openai", "text-embedding-3-small", dimensions)
                for dimensions in (256, 512, 1024, 1536)
            )
            configs.extend(
                EmbeddingConfig("openai", "text-embedding-3-large", dimensions)
                for dimensions in (256, 512, 1024, 1536, 3072)
            )
    if "cohere" in requested:
        if profile == "core":
            configs.extend(
                (
                    EmbeddingConfig("cohere", "embed-v4.0", 1024, "clustering"),
                    EmbeddingConfig("cohere", "embed-multilingual-v3.0", 1024, "clustering"),
                )
            )
        else:
            configs.extend(
                EmbeddingConfig("cohere", "embed-v4.0", dimensions, input_type)
                for input_type in ("clustering", "classification", "search_document")
                for dimensions in (256, 512, 1024, 1536)
            )
            configs.extend(
                (
                    EmbeddingConfig("cohere", "embed-multilingual-v3.0", 1024, "clustering"),
                    EmbeddingConfig("cohere", "embed-multilingual-v3.0", 1024, "classification"),
                    EmbeddingConfig("cohere", "embed-english-v3.0", 1024, "clustering", ("en",)),
                    EmbeddingConfig("cohere", "embed-english-v3.0", 1024, "classification", ("en",)),
                )
            )
    return configs


def load_embeddings(
    config: EmbeddingConfig,
    texts: list[str],
    *,
    cache_dir: Path,
    env_path: Path,
) -> list[list[float]]:
    """Return vectors in input order without ever printing credentials."""

    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(
        json.dumps(
            {"config": asdict(config), "texts": texts},
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:20]
    cache_path = cache_dir / f"{config.key}__{digest}.json.gz"
    if cache_path.exists():
        with gzip.open(cache_path, "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
        return payload["vectors"]

    load_dotenv(dotenv_path=env_path, override=False)
    if config.provider == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not available.")
        vectors = _embed_openai(config, texts)
    elif config.provider == "cohere":
        if not os.environ.get("COHERE_API_KEY"):
            raise RuntimeError("COHERE_API_KEY is not available.")
        vectors = _embed_cohere(config, texts)
    else:
        raise ValueError(f"Unsupported provider: {config.provider}")

    if len(vectors) != len(texts):
        raise RuntimeError(f"{config.key} returned {len(vectors)} vectors for {len(texts)} inputs.")
    if any(len(vector) != config.dimensions for vector in vectors):
        raise RuntimeError(f"{config.key} returned an unexpected vector dimension.")

    with gzip.open(cache_path, "wt", encoding="utf-8") as handle:
        json.dump(
            {"config": asdict(config), "texts": texts, "vectors": vectors},
            handle,
            ensure_ascii=False,
            separators=(",", ":"),
        )
    return vectors


def _embed_openai(config: EmbeddingConfig, texts: list[str]) -> list[list[float]]:
    client = OpenAI()
    vectors: list[list[float]] = []
    for batch in _batches(texts, 512):
        response = _with_backoff(
            lambda: client.embeddings.create(
                model=config.model,
                input=batch,
                dimensions=config.dimensions,
                encoding_format="float",
            )
        )
        ordered = sorted(response.data, key=lambda item: item.index)
        vectors.extend([list(item.embedding) for item in ordered])
    return vectors


def _embed_cohere(config: EmbeddingConfig, texts: list[str]) -> list[list[float]]:
    client = cohere.ClientV2()
    vectors: list[list[float]] = []
    for batch in _batches(texts, 96):
        kwargs = {
            "model": config.model,
            "texts": batch,
            "input_type": config.input_type,
            "embedding_types": ["float"],
        }
        if config.model == "embed-v4.0":
            kwargs["output_dimension"] = config.dimensions
        response = _with_backoff(lambda: client.embed(**kwargs))
        vectors.extend([list(vector) for vector in response.embeddings.float])
    return vectors


def _batches(values: list[str], size: int):
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _with_backoff(call: Callable[[], object], attempts: int = 6):
    delay = 1.0
    for attempt in range(attempts):
        try:
            return call()
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(delay)
            delay = min(delay * 2.0, 16.0)
    raise AssertionError("unreachable")
