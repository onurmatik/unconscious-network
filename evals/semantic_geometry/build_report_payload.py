"""Build the bounded Data Analytics report manifest and snapshot."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .datasets import DATASETS


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "output/semantic-geometry/report"
TITLE = "Semantic Geometri ve Embedding Değerlendirmesi"
TRANSFORM_REFERENCE = "openai__text-embedding-3-small__1536"
FINALISTS = (
    "cohere__embed-multilingual-v3.0__1024__clustering",
    "openai__text-embedding-3-large__1024",
    "openai__text-embedding-3-small__1536",
    "openai__text-embedding-3-large__3072",
    "cohere__embed-v4.0__1024__clustering",
)
UNKNOWN_DESCRIPTION = "unknown or coined term; meaning not established by this list"


def source(
    source_id: str,
    label: str,
    path: str,
    sql: str,
    description: str,
    tables: list[str],
    filters: list[str],
    definitions: list[str],
) -> dict[str, object]:
    return {
        "id": source_id,
        "label": label,
        "path": path,
        "query": {
            "engine": "duckdb",
            "language": "sql",
            "sql": sql,
            "description": description,
            "tables_used": tables,
            "filters": filters,
            "metric_definitions": definitions,
            "executed_at": "2026-07-10T00:00:00+03:00",
        },
    }


def provider_aggregate() -> pd.DataFrame:
    frames = []
    for replicate, relative_path in (
        ("replicate_1", "production-threshold-sweep/summary.csv"),
        ("replicate_2", "production-threshold-r2/summary.csv"),
        ("replicate_3", "production-core-r3/summary.csv"),
    ):
        frame = pd.read_csv(ROOT / "output/semantic-geometry" / relative_path)
        frame = frame[
            (frame["cluster_min_silhouette"] == 0.08)
            & frame["config_key"].isin(FINALISTS)
        ].copy()
        frame["replicate"] = replicate
        frames.append(frame)
    finalists = pd.concat(frames, ignore_index=True)
    aggregate = finalists.groupby("config_key").agg(
        replicate_count=("replicate", "nunique"),
        mean_robust=("robust_score", "mean"),
        worst_replicate=("robust_score", "min"),
        robust_std=("robust_score", "std"),
        mean_overall=("mean_overall", "mean"),
        mean_pair_auc=("mean_pair_auc", "mean"),
        mean_adjusted_rand=("mean_adjusted_rand", "mean"),
        mean_neighbor_preservation=("mean_neighbor_preservation", "mean"),
        worst_dataset=("worst_overall", "min"),
        nonsense_pass=("unstructured_score", "mean"),
    ).reset_index()
    aggregate["replicate_robustness"] = (
        0.60 * aggregate["mean_robust"]
        + 0.30 * aggregate["worst_replicate"]
        + 0.10 * aggregate["nonsense_pass"]
    )
    aggregate.sort_values("replicate_robustness", ascending=False, inplace=True)
    aggregate.insert(0, "rank", range(1, len(aggregate) + 1))
    aggregate["config"] = aggregate["config_key"].str.replace("__", " · ", regex=False)
    return aggregate


def prompt_completeness_rows() -> list[dict[str, object]]:
    unknown_labels = {
        term.label
        for dataset in DATASETS
        for term in dataset.terms
        if term.group in {"noise", "unstructured"}
    }
    rows = []
    for replicate in (1, 2, 3):
        suffix = "" if replicate == 1 else f"-r{replicate}"
        relative_path = f"output/semantic-geometry/ai-context/descriptions-all-complete{suffix}.json"
        payload = json.loads((ROOT / relative_path).read_text(encoding="utf-8"))["datasets"]
        terms = [term for dataset in payload.values() for term in dataset["terms"]]
        rows.append({
            "replicate": replicate,
            "dataset_count": len(payload),
            "term_count": len(terms),
            "empty_descriptions": sum(not term["description"].strip() for term in terms),
            "non_neutral_unknowns": sum(
                term["label"] in unknown_labels and term["description"] != UNKNOWN_DESCRIPTION
                for term in terms
            ),
            "source_path": relative_path,
        })
    return rows


def build_payload() -> dict[str, object]:
    out = ROOT / "output/semantic-geometry"
    manifest_data = json.loads((out / "full/run_manifest.json").read_text(encoding="utf-8"))
    provider = provider_aggregate()

    full_summary = pd.read_csv(out / "full/summary.csv")
    distance = full_summary[
        (full_summary["config_key"] == TRANSFORM_REFERENCE)
        & (full_summary["input_mode"] == "contextual")
    ].copy()
    distance["nonsense_status"] = distance["unstructured_score"].map(
        lambda value: "Nonsense: one cluster" if value == 1 else "Nonsense: false clusters"
    )
    distance_rows = distance[[
        "geometry_method",
        "robust_score",
        "mean_overall",
        "mean_pair_auc",
        "mean_adjusted_rand",
        "mean_neighbor_preservation",
        "mean_projection_stress",
        "unstructured_score",
        "unstructured_cluster_count",
        "nonsense_status",
    ]].sort_values("robust_score", ascending=False).round(6).to_dict("records")

    production_sweep = pd.read_csv(out / "production-threshold-sweep/summary.csv")
    eligible = production_sweep[production_sweep["unstructured_cluster_count"].notna()]
    sweep = eligible.groupby("cluster_min_silhouette").agg(
        configuration_count=("config_key", "nunique"),
        mean_robust=("robust_score", "mean"),
        best_robust=("robust_score", "max"),
        mean_ari=("mean_adjusted_rand", "mean"),
        mean_noise_pass=("unstructured_score", "mean"),
        false_cluster_configs=("unstructured_score", lambda values: int((values < 1).sum())),
    ).reset_index()
    sweep_rows = sweep.round(6).to_dict("records")

    provider_rows = provider[[
        "rank",
        "config",
        "replicate_count",
        "replicate_robustness",
        "mean_robust",
        "worst_replicate",
        "robust_std",
        "mean_pair_auc",
        "mean_adjusted_rand",
        "mean_neighbor_preservation",
        "worst_dataset",
        "nonsense_pass",
    ]].round(6).to_dict("records")
    prompt_rows = prompt_completeness_rows()
    winner = provider.iloc[0]
    headline_rows = [{
        "dataset_count": len(manifest_data["datasets"]),
        "config_count": len(manifest_data["configs"]),
        "prompt_replicates": 3,
        "winner_replicate_robustness": float(winner["replicate_robustness"]),
        "cluster_threshold": 0.08,
    }]

    provider_sql = (
        "WITH reps AS ("
        "SELECT 'replicate_1' replicate, * FROM read_csv_auto('output/semantic-geometry/production-threshold-sweep/summary.csv') WHERE cluster_min_silhouette = 0.08 "
        "UNION ALL SELECT 'replicate_2', * FROM read_csv_auto('output/semantic-geometry/production-threshold-r2/summary.csv') WHERE cluster_min_silhouette = 0.08 "
        "UNION ALL SELECT 'replicate_3', * FROM read_csv_auto('output/semantic-geometry/production-core-r3/summary.csv') WHERE cluster_min_silhouette = 0.08) "
        "SELECT config_key, avg(robust_score) mean_robust, min(robust_score) worst_replicate, avg(mean_pair_auc) mean_pair_auc, avg(mean_adjusted_rand) mean_adjusted_rand FROM reps GROUP BY config_key"
    )
    sources = [
        source(
            "provider_replicates",
            "Üç üretim-context sağlayıcı tekrarı",
            "output/semantic-geometry/production-core-r3/summary.csv",
            provider_sql,
            "Üç bağımsız strict interpret_seed koşusunda finalist sağlayıcıları karşılaştırır.",
            [
                "output/semantic-geometry/production-threshold-sweep/summary.csv",
                "output/semantic-geometry/production-threshold-r2/summary.csv",
                "output/semantic-geometry/production-core-r3/summary.csv",
            ],
            ["cluster_min_silhouette = 0.08", "five finalist configurations"],
            [
                "robust_score = 0.65 * mean_overall + 0.25 * worst_overall + 0.10 * unstructured_score",
                "replicate_robustness = 0.60 * mean_robust + 0.30 * worst_replicate + 0.10 * nonsense_pass",
            ],
        ),
        source(
            "production_threshold",
            "Üretim küme güven eşiği taraması",
            "output/semantic-geometry/production-threshold-sweep/summary.csv",
            "SELECT cluster_min_silhouette, avg(robust_score) mean_robust, avg(mean_adjusted_rand) mean_ari, avg(unstructured_score) mean_noise_pass FROM read_csv_auto('output/semantic-geometry/production-threshold-sweep/summary.csv') WHERE unstructured_cluster_count IS NOT NULL GROUP BY cluster_min_silhouette ORDER BY cluster_min_silhouette",
            "Gerçek üretim açıklamalarında 0.06-0.15 silhouette eşiklerini karşılaştırır.",
            ["output/semantic-geometry/production-threshold-sweep/summary.csv"],
            ["full-coverage configurations only"],
            ["mean_noise_pass = average unstructured control score"],
        ),
        source(
            "distance_grid",
            "Mesafe dönüşümü matrisi",
            "output/semantic-geometry/full/summary.csv",
            "SELECT * FROM read_csv_auto('output/semantic-geometry/full/summary.csv') WHERE config_key = 'openai__text-embedding-3-small__1536' AND input_mode = 'contextual'",
            "Monoton ve set-centered mesafe dönüşümlerini aynı referans embedding üzerinde karşılaştırır.",
            ["output/semantic-geometry/full/summary.csv"],
            ["config_key = openai small/1536", "input_mode = contextual"],
            ["unstructured_score = 1 when nonsense remains one cluster"],
        ),
        source(
            "prompt_contract",
            "Strict AI açıklama sözleşmesi",
            "output/semantic-geometry/ai-context/descriptions-all-complete.json",
            "SELECT * FROM read_json_auto(['output/semantic-geometry/ai-context/descriptions-all-complete.json','output/semantic-geometry/ai-context/descriptions-all-complete-r2.json','output/semantic-geometry/ai-context/descriptions-all-complete-r3.json'])",
            "Üç tam prompt tekrarında exact coverage, non-empty descriptions ve neutral unknown koşullarını denetler.",
            [
                "output/semantic-geometry/ai-context/descriptions-all-complete.json",
                "output/semantic-geometry/ai-context/descriptions-all-complete-r2.json",
                "output/semantic-geometry/ai-context/descriptions-all-complete-r3.json",
            ],
            ["16 datasets per replicate", "unknown/noise labels must use the neutral description"],
            ["empty_descriptions and non_neutral_unknowns must both equal zero"],
        ),
    ]

    generated_at = datetime.now(timezone.utc).isoformat()
    manifest = {
        "version": 1,
        "surface": "report",
        "title": TITLE,
        "description": "Çok dilli embedding, mesafe dönüşümü ve kümeleme değerlendirmesinin teknik karar raporu.",
        "generatedAt": generated_at,
        "blocks": [
            {"id": "title", "type": "markdown", "layout": "full", "body": f"# {TITLE}"},
            {
                "id": "summary",
                "type": "markdown",
                "layout": "full",
                "body": (
                    "## Teknik Özet\n\n"
                    "One-size üretim seçimi **Cohere embed-multilingual-v3.0 / 1024 / clustering**. "
                    "Set-centered angular geometri ve classical MDS korunuyor; minimum cluster silhouette **0.08**. "
                    "AI açıklamaları exact-cardinality, non-empty, single-sense ve neutral-unknown sözleşmesiyle üretiliyor."
                ),
            },
            {"id": "headline", "type": "metric-strip", "layout": "full", "cardIds": [
                "datasets_card", "configs_card", "replicates_card", "score_card", "threshold_card"
            ]},
            {
                "id": "provider_finding",
                "type": "markdown",
                "layout": "full",
                "body": (
                    "## Sağlayıcı seçimi: Cohere multilingual v3 en güçlü ortak yol\n\n"
                    "Üç bağımsız production-context tekrarında en yüksek replicate robustness, pair AUC ve worst-dataset "
                    "skorunu veriyor. OpenAI large/1024 en yakın alternatif; Cohere v4 bu kısa semantic-label görevinde geride."
                ),
            },
            {"id": "provider_chart_block", "type": "chart", "layout": "full", "chartId": "provider_chart"},
            {
                "id": "threshold_finding",
                "type": "markdown",
                "layout": "full",
                "body": (
                    "## Küme güveni: 0.08 doğru denge\n\n"
                    "0.06 çoğu modelde nonsense false-cluster üretirken 0.10 global history, mixed living things ve US figures "
                    "gibi gözle anlamlı zayıf yapıları bastırıyor. Finalistlerin tamamı 0.08'de nonsense'i tek kümede tutuyor."
                ),
            },
            {"id": "threshold_chart_block", "type": "chart", "layout": "full", "chartId": "threshold_chart"},
            {
                "id": "distance_finding",
                "type": "markdown",
                "layout": "full",
                "body": (
                    "## Mesafe dönüşümü: d² yapı ile birlikte hatayı da büyütüyor\n\n"
                    "Monoton dönüşümler komşu sırasını değiştirmez. Centered squared ve centered cosine yapı skorunu "
                    "artırsa da anlamsız sette altı küme üretir; centered angular en iyi kalite/güvenlik dengesidir."
                ),
            },
            {"id": "distance_chart_block", "type": "chart", "layout": "full", "chartId": "distance_chart"},
            {
                "id": "prompt_finding",
                "type": "markdown",
                "layout": "full",
                "body": (
                    "## Prompt handoff artık eksik açıklamayı sessizce kabul etmiyor\n\n"
                    "Structured output exact item count ve non-empty description gerektiriyor. Servis label coverage'ı kontrol "
                    "ediyor, fixed list'i bir kez tekrar ediyor ve hâlâ eksikse görünür hata veriyor. Üç tam koşuda sıfır boş "
                    "açıklama ve sıfır uydurulmuş unknown anlamı var."
                ),
            },
            {"id": "prompt_table_block", "type": "table", "layout": "full", "tableId": "prompt_table"},
            {
                "id": "recommendations",
                "type": "markdown",
                "layout": "full",
                "body": (
                    "## Uygulanan kararlar ve sınırlar\n\n"
                    "1. Cohere multilingual v3/1024/clustering provider yolunu kullan.\n"
                    "2. Set-center → angular → classical MDS hattını koru.\n"
                    "3. Minimum silhouette değerini 0.08 tut.\n"
                    "4. Exact/non-empty/single-sense/neutral-unknown açıklama sözleşmesini uygula.\n"
                    "5. Yerel dimension seçimi, eksen ağırlığı veya bare/context vector blend ekleme.\n"
                    "6. Şimdilik size/language router ekleme; alt-grup örneklemleri yetersiz.\n\n"
                    "### Sınırlamalar\n\n"
                    "Gold gruplar tek olası okuma değildir; mixed US/TR public figures ülke veya domain ekseninde anlamlı "
                    "ayrışabilir. 2D projection bütün yüksek-boyutlu ilişkileri koruyamaz. Prompt çıktıları stochastic olduğu "
                    "için weak-silhouette haritalar üretimde örneklenmelidir."
                ),
            },
            {
                "id": "sources_note",
                "type": "markdown",
                "layout": "full",
                "body": (
                    "## Kaynaklar\n\n"
                    "Yerel tekrar üretim: `docs/semantic-geometry-evaluation.ipynb`. Resmî kaynaklar: "
                    "[OpenAI Embeddings API](https://developers.openai.com/api/reference/resources/embeddings), "
                    "[Cohere Embed](https://docs.cohere.com/docs/cohere-embed), "
                    "[Cohere input types](https://docs.cohere.com/v1/docs/embeddings)."
                ),
            },
        ],
        "cards": [
            {"id": "datasets_card", "dataset": "headline", "source": sources[0], "metrics": [
                {"label": "İncelenen set", "field": "dataset_count", "format": "number"}
            ]},
            {"id": "configs_card", "dataset": "headline", "source": sources[0], "metrics": [
                {"label": "Embedding konfigürasyonu", "field": "config_count", "format": "number"}
            ]},
            {"id": "replicates_card", "dataset": "headline", "source": sources[0], "metrics": [
                {"label": "Prompt tekrarı", "field": "prompt_replicates", "format": "number"}
            ]},
            {"id": "score_card", "dataset": "headline", "source": sources[0], "metrics": [
                {"label": "Kazanan replicate robustness", "field": "winner_replicate_robustness", "format": "number"}
            ]},
            {"id": "threshold_card", "dataset": "headline", "source": sources[1], "metrics": [
                {"label": "Minimum silhouette", "field": "cluster_threshold", "format": "number"}
            ]},
        ],
        "charts": [
            {
                "id": "provider_chart",
                "title": "Üç üretim-context tekrarında finalist sıralaması",
                "subtitle": "Cohere multilingual v3 en yüksek replicate robustness ve worst-set kalitesini veriyor.",
                "type": "bar",
                "dataset": "provider_leaderboard",
                "source": sources[0],
                "encodings": {
                    "x": {"field": "config", "type": "nominal", "label": "Konfigürasyon"},
                    "y": {"field": "replicate_robustness", "type": "quantitative", "label": "Replicate robustness", "format": "number"},
                },
                "options": {"orientation": "horizontal", "grouping": "single"},
                "valueFormat": "number",
                "layout": "full",
            },
            {
                "id": "threshold_chart",
                "title": "Üretim minimum silhouette hassasiyeti",
                "subtitle": "0.08, nonsense güvenliğini korurken anlamlı zayıf kümeleri geri getiriyor.",
                "type": "line",
                "dataset": "threshold_sweep",
                "source": sources[1],
                "encodings": {
                    "x": {"field": "cluster_min_silhouette", "type": "quantitative", "label": "Minimum silhouette"},
                    "y": {"field": "mean_robust", "type": "quantitative", "label": "Ortalama robust skor", "format": "number"},
                },
                "valueFormat": "number",
                "layout": "full",
            },
            {
                "id": "distance_chart",
                "title": "Mesafe dönüşümü kalite/güvenlik dengesi",
                "subtitle": "False-cluster üreten centered squared/cosine varyantları kırmızı grupta.",
                "type": "bar",
                "dataset": "distance_variants",
                "source": sources[2],
                "encodings": {
                    "x": {"field": "geometry_method", "type": "nominal", "label": "Geometri"},
                    "y": {"field": "robust_score", "type": "quantitative", "label": "Robust skor", "format": "number"},
                    "color": {"field": "nonsense_status", "type": "nominal"},
                },
                "options": {"orientation": "vertical", "grouping": "grouped"},
                "valueFormat": "number",
                "layout": "full",
            },
        ],
        "tables": [
            {
                "id": "prompt_table",
                "title": "Strict AI açıklama sözleşmesi — üç tekrar",
                "subtitle": "Her tekrarda 16 set ve 322 element satırı",
                "dataset": "prompt_completeness",
                "source": sources[3],
                "defaultSort": {"field": "replicate", "direction": "asc"},
                "columns": [
                    {"field": "replicate", "label": "Tekrar", "format": "number"},
                    {"field": "dataset_count", "label": "Set", "format": "number"},
                    {"field": "term_count", "label": "Element", "format": "number"},
                    {"field": "empty_descriptions", "label": "Boş açıklama", "format": "number"},
                    {"field": "non_neutral_unknowns", "label": "Uydurulmuş unknown", "format": "number"},
                ],
                "layout": "full",
            }
        ],
        "sources": sources,
    }
    snapshot = {
        "version": 1,
        "generatedAt": generated_at,
        "status": "ready",
        "datasets": {
            "headline": headline_rows,
            "provider_leaderboard": provider_rows,
            "threshold_sweep": sweep_rows,
            "distance_variants": distance_rows,
            "prompt_completeness": prompt_rows,
        },
    }
    return {"manifest": manifest, "snapshot": snapshot, "sources": sources, "surface": "report"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    payload = build_payload()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "manifest.json").write_text(
        json.dumps(payload["manifest"], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (OUTPUT / "snapshot.json").write_text(
        json.dumps(payload["snapshot"], ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, allow_nan=False))
    else:
        print(OUTPUT)


if __name__ == "__main__":
    main()
