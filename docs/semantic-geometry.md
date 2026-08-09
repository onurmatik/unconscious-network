# Semantic Geometry

## Goal

The map should make its visible proximity agree with the raw cosine values
shown to users while still revealing useful cluster structure *inside the
supplied concept set*. These are different jobs, so the pipeline uses raw
cosine distance for layout and set-centered angular distance only for
clustering.

## Why a distance power is not the core fix

For L2-normalized vectors with cosine similarity `s`:

```text
cosine distance = 1 - s
Euclidean distance = sqrt(2 - 2s)
angular distance = acos(s) / pi
```

All three produce the same nearest-neighbor order. Any strictly increasing
`f(d)`, including `d^2` or a safe logarithmic transform, also preserves that
order. A transform can change a force layout, MDS objective, threshold, or
linkage result, but it does not add semantic information.

The previous frontend already min-max normalized each map and applied a
piecewise `1.35` power curve. The remaining problem was architectural: a
fully-connected force graph tried to satisfy every pairwise constraint while
collision and repulsion forces contradicted the closest target distances.

## Geometry v2

`maps.geometry.build_semantic_geometry()` is language-agnostic and uses no
stemming, dictionaries, translated labels, or category rules.

1. L2-normalize every embedding.
2. Keep raw cosine similarity and `1 - cosine` as the inspectable semantic
   values.
3. Use the complete raw cosine-distance matrix as the layout target. Initialize
   deterministically with classical MDS, then minimize metric stress with
   SMACOF. Weight each pair by `1 / max(distance, 0.05)` so the closest pairs
   shown in the UI receive the greatest local fidelity without dropping any
   distant pair.
4. Separately, for sets with at least four items, subtract the set centroid and
   normalize the residual vectors. This removes the direction shared by the
   whole set (for example, generic "animal-ness") and exposes within-set facets.
5. Compute angular distance from those residual values for clustering only.
6. Build one deterministic average-linkage hierarchy and persist fixed cuts at
   2, 3, and 4 clusters when the node count permits. Three clusters is the
   default display; smaller maps expose only valid cuts.
7. Persist raw, cluster-relative, and layout pair values, one shared 2D
   projection, every cluster variant, member/exemplar summaries, weighted and
   unweighted projection stress, and neighbor preservation.

Set-centering deliberately makes cluster membership relative to the current
set. It does not change layout coordinates. The visible closest-pair list and
the projection therefore share one raw cosine source of truth.

## Cluster-reading display

For new semantic snapshots, the browser treats the persisted weighted-SMACOF
coordinates as the layout source of truth instead of running a force layout.
Pastel regions wrap the active geometric cluster variant. The creation pipeline
labels every available 2/3/4 cut in one batched AI request and stores them in
`meta.cluster_variants`; `meta.clusters` mirrors the default variant for
backward-compatible readers. The AI receives each cluster's member labels and
private helper descriptions and returns a short shared-property label plus a
rationale. It cannot change membership. Labels made only from member names,
`+N` summaries, generic group names, duplicates within a variant, or incomplete
`(cluster_count, cluster_id)` coverage are rejected; the whole batch is retried
once and then fails visibly. The detail toolbar switches variants locally while
keeping coordinates, distances, edges, the selected anchor overlay, and zoom unchanged. The
same active explanatory labels appear in the region, legend, popover, and owner
item list. The renderer accepts only the
`raw_cosine_weighted_smacof_v1` contract. Missing D3, invalid coordinates,
incomplete pair geometry, or a legacy layout model produces an explicit error;
there is no alternate renderer or force-layout path.
Migration `maps.0008_raw_cosine_weighted_smacof_layout` deterministically
reprojects the immediately preceding semantic-layout contract from its stored
embeddings. Migration `maps.0002_delete_legacy_graphs` still removes older
pre-contract maps that lack complete stored geometry.

## Anchor lens

Anchors are independent, map-scoped lens records rather than graph metadata.
The map owner creates public lenses and may mark one as the public default;
authenticated viewers create private lenses visible only to themselves. A user
may keep up to 20 case-insensitively unique lenses on a map. Guests may switch
between public lenses, while adding one requires authentication.

An anchor is contextualized once against the map and stores that private helper
text. On first use for an artifact, it is embedded with that draft revision's
or published version's provider/model and compared with every stored node
embedding using raw cosine similarity. The node similarity, min-max score, and
deterministic rank overlay is cached by anchor plus immutable version or
`draft_updated_at` revision. A changed draft therefore receives a fresh cache;
versions that use different embedding models independently re-embed the same
stored contextual text.

The anchor is an overlay, not a SMACOF member. It cannot change node coordinates,
pair distances, cluster membership, or cluster labels. The graph therefore
keeps every node at the same base radius and shows anchor name, color scale, and
closest ranks in a persistent bar. This avoids presenting anchor closeness as
node importance or centrality.

Map Detail begins with the owner's default lens, or with `No anchor` when no
default exists. Switching and personal selection are session-local: they are
not stored and do not appear in the URL. Landing cards, public graph payloads,
and social images use only the owner's default. If evaluation fails, the
existing graph/lens remains visible and the UI offers a retryable error instead
of changing geometry.

## Embedding provider and dimensions

Raw embedding coordinates are not independently meaningful semantic axes, so
the application does not hand-pick or manually weight them. A rotated latent
space preserves cosine similarity while changing every such coordinate rule.

The runtime supports explicit OpenAI and Cohere providers. The operational
default is OpenAI `text-embedding-3-large` shortened to 1024 dimensions through
the model-trained `dimensions` parameter:

```text
EMBEDDING_PROVIDER=openai
OPENAI_EMBEDDING_MODEL=text-embedding-3-large
OPENAI_EMBEDDING_DIMENSIONS=1024
```

Cohere remains an explicit opt-in:

```text
EMBEDDING_PROVIDER=cohere
COHERE_EMBEDDING_MODEL=embed-multilingual-v3.0
COHERE_EMBEDDING_INPUT_TYPE=clustering
COHERE_API_KEY=...
```

If Cohere is requested without a key, the complete embedding run resolves to
OpenAI large/1024. Authentication, quota, network, and provider runtime errors
do not silently fall back. Cohere Embed v4 still accepts
`COHERE_EMBEDDING_DIMENSIONS`; multilingual v3 has a fixed 1024-dimensional
output. Every new graph persists the requested provider, effective provider,
model, input type, dimensions, optional fallback reason, and description-
contract version.

## Evaluation snapshot (2026-07-10)

The reproducible benchmark in `evals/semantic_geometry/` covers 16 reviewed
sets and 25 embedding configurations. It includes English, Turkish, mixed
English/Turkish/Spanish/German/French labels, animals, plants, combined living
things, public figures, historical events, ambiguous words, small sets, and
invented tokens. The full run produced 6,150 metric rows across:

- OpenAI `text-embedding-3-small` at 256/512/1024/1536 dimensions;
- OpenAI `text-embedding-3-large` at 256/512/1024/1536/3072 dimensions;
- Cohere Embed v4 at 256/512/1024/1536 dimensions with `clustering`,
  `classification`, and `search_document` input types;
- Cohere multilingual/English v3 controls;
- raw and set-centered cosine/angular/Euclidean, squared, and safe-log
  distance variants; and
- provider dimensions versus local prefix, top-variance, variance-weighted,
  standardized, and per-set PCA feature variants.

Structured-set quality combines pair AUC, nearest-neighbor purity, ARI/NMI,
projection stress, and 2D neighbor preservation. A deliberately meaningless
set supplies a separate false-cluster check. Gold groups encode one useful
reading, not the only valid semantic hierarchy.

### Benchmark one-size recommendation

The final provider decision uses three independent runs of the application's
real `interpret_seed` description path. Every run contains all 16 sets, exact
label coverage, non-empty descriptions, and identical neutral descriptions for
unknown tokens. `replicate robustness` weights mean robust score 60%, the worst
prompt replicate 30%, and the nonsense pass 10%.

| Configuration | Replicate robustness | Mean robust | Worst replicate | Pair AUC | ARI | Worst dataset | Nonsense clusters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cohere multilingual v3 / 1024 / `clustering` | 0.8030 | 0.7876 | 0.7681 | 0.9179 | 0.6487 | 0.6202 | 1 |
| OpenAI large / 1024 | 0.7939 | 0.7724 | 0.7681 | 0.9156 | 0.6693 | 0.5666 | 1 |
| OpenAI small / 1536 | 0.7906 | 0.7689 | 0.7642 | 0.9090 | 0.6463 | 0.5693 | 1 |
| OpenAI large / 3072 | 0.7886 | 0.7692 | 0.7569 | 0.9124 | 0.6513 | 0.5520 | 1 |
| Cohere v4 / 1024 / `clustering` | 0.7720 | 0.7531 | 0.7338 | 0.8966 | 0.5725 | 0.5705 | 1 |

Cohere multilingual v3 remains the benchmark winner across model quality,
prompt-replicate robustness, Turkish/mixed-language coverage, and worst-case
set quality. Its aggregate advantage over OpenAI large/1024 is small enough
that the application uses OpenAI as the operational default to keep one
required provider and credential. Cohere remains available as an explicit
quality opt-in; a missing Cohere key is the only silent selection fallback.

### Distance transforms and cluster confidence

For OpenAI small/1536, centered cosine and squared distance improve structured
fit but confidently turn the flat nonsense control into six clusters. Angular
distance keeps one cluster and retains a 0.9088 robust score. Safe-log distance
also avoids false structure but has higher projection stress and a slightly
lower score. Since all strictly monotone transforms preserve neighbor order,
their only benefit or harm comes from projection and clustering objectives.

A production-context sweep found `0.08` to be the useful shared minimum. At
`0.06`, 18 of 23 full-coverage configurations invent structure in the nonsense
control. At `0.08`, every leading OpenAI and Cohere configuration keeps nonsense
as one cluster; only the low-ranked Cohere v4/256 `classification` variant
fails. Raising the threshold to `0.10` suppresses visually meaningful groups
in global history, mixed living things, and US public figures. For OpenAI
small/1536, `0.08` improves robust score from 0.7527 to 0.7678 without a noise
regression. Production therefore uses `cluster_min_silhouette = 0.08`.

### Dimensions, languages, and local feature weighting

The English-only Cohere v3 model is strong on its supported subset, but cannot
serve Turkish, mixed-language, or synthetic controls and is not a one-size
candidate. The small-set cut still contains only one six-item dataset. There
is not enough subgroup evidence to justify a size- or language-specific router;
Cohere multilingual v3/1024 is the simpler shared path.

Selecting the 256 locally highest-variance OpenAI-small dimensions improves
the contextual mean by 0.0053 but regresses the mixed living-things set by
0.0096. Prefix slicing, variance weighting, standardization, and per-set PCA
also have negative cases. The application therefore uses only the provider's
trained `dimensions` option and does not assign local semantic meaning or
weights to individual axes.

An additional input-blend study embedded stable bare labels and stochastic
`label: description` text separately, then mixed normalized vectors at
25/50/75% label weights across two prompt replicates. Every blend underperformed
context-only embeddings for both OpenAI finalists. The application therefore
does not add a second embedding call or a hand-tuned label/context weight.

### Production AI description contract

The production path embeds `label: private description`, so description quality
matters more than the small differences among leading embedding models. The
original prompt produced verbose biographies, alternate senses, and invented
definitions for nonsense tokens. On the initial eight-set production-context
evaluation, OpenAI small/1536 had mean ARI 0.0295 and pair AUC 0.8392.

The revised generic prompt asks for one intended sense, a short shared
type/domain phrase, a single English helper vocabulary across label languages,
at most one distinguishing attribute, and the same neutral description for
unknown/coined terms. Structured Outputs now require exact list cardinality and
non-empty descriptions. The service checks label coverage, retries the fixed
list once when necessary, and raises a visible error rather than silently
embedding partially bare input. Three complete 16-set runs passed this contract;
all pure and mixed-in nonsense labels retained the same neutral description.

Generative descriptions remain stochastic, and domain-versus-country readings
for mixed public figures are genuinely ambiguous, so weak-silhouette maps and
prompt outputs should still be sampled in production.

### Label readability and responsive density

Persisted semantic coordinates must not move to make labels fit. Before label
placement, a deterministic display-only pass separates dot centers that would
otherwise be closer than the 21-pixel glyph minimum; this affects only already
overlapping marks and retains each persisted coordinate for inspection. The
label solver in `static/maps/label-layout.js` then holds the adjusted display
nodes fixed and searches candidate text positions around them. At a browser-like 960×640 viewport with a
bold 12-pixel font proxy, the current centered-above rule produces 151
overlapping label pairs and 225 labels crossing another node across the 16
winning layouts. The candidate placement reduces both counts to zero with zero
boundary violations.

Showing every label is not a reliable one-size policy for narrow screens. A
collision-free disclosure pass gives the following evidence-backed route:

| Viewport | Labels visible without collisions | Worst dataset | Predicted clusters with a visible node label |
| --- | ---: | ---: | ---: |
| 960×640 | 322/322 (100%) | 100% | 59/59 |
| 520×560 | 314/322 (97.5%) | 83.3% | 59/59 |
| 390×520 | 294/322 (91.3%) | 62.5% | 58/59 |

The production display policy is therefore full collision-aware labels at
desktop width, then hide only conflicting compact/mobile labels while keeping
every node interactive through tap/focus detail and retaining the cluster-region
summary. `static/maps/graph.js` measures the actual SVG text, avoids both nodes
and cluster-label pills, draws subtle leader lines for displaced labels, and
truncates overlong visible text without changing its full ARIA/title/popover
value.

Rendered browser QA used the 24-item mixed US/TR public-figures map and the
24-item global-history long-label map. At a 1280-pixel browser viewport, both
1230×570 graph surfaces showed 24/24 labels with zero actual DOM box overlaps
against labels, foreign nodes, or cluster labels. At a 390-pixel browser
viewport, the 340×570 public-figures graph showed 15/24 labels with the same
zero-overlap invariants; tapping a hidden `Franklin D. Roosevelt` node opened
the full label and description in its popover. The table above remains the
font-metric benchmark across all 16 sets; production browser checks use exact
SVG bounding boxes. Reproducible measurements are in
`output/semantic-geometry/label-layout/`, and the inspected before/after sheet is
`output/semantic-geometry/figures/label_collision_before_after.png`.

The executed analysis is in `docs/semantic-geometry-evaluation.ipynb`; reviewed
contact sheets are under `output/semantic-geometry/figures/`.

## Quality metadata

New graph snapshots include:

```text
embedding_model
embedding_provider_requested
embedding_provider
embedding_fallback_reason (only after missing-key fallback)
embedding_input_type
embedding_dimensions
embedding_input_version
description_context_version
distance_metric
relative_vector_model
cluster_centering_applied
cluster_distance_metric
layout_distance_metric
layout_weight_model
layout_weight_distance_floor
layout_model
projection_method
projection_iterations
projection_stress
weighted_projection_stress
neighbor_preservation_at_3
cluster_method
cluster_count
cluster_silhouette
clusters
default_cluster_count
cluster_variants
```

The raw pair payload remains backward compatible through `similarity` and
`distance`; relative geometry adds `relative_similarity` and
`layout_distance`.

## References

- [OpenAI embeddings API reference](https://developers.openai.com/api/reference/resources/embeddings)
- [OpenAI embeddings guide](https://developers.openai.com/api/docs/guides/embeddings)
- [OpenAI text-embedding-3-large model](https://developers.openai.com/api/docs/models/text-embedding-3-large)
- [OpenAI embeddings FAQ](https://help.openai.com/en/articles/6824809-embeddings-frequently-asked-questions)
- [Cohere Embed model comparison](https://docs.cohere.com/docs/cohere-embed)
- [Cohere embedding input types and dimensions](https://docs.cohere.com/v1/docs/embeddings)
- [Matryoshka Representation Learning](https://proceedings.neurips.cc/paper_files/paper/2022/file/c32319f4868da7613d78af9993100e42-Paper-Conference.pdf)
