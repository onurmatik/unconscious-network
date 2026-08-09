# Unconscious Network Atlas Specification

## Summary

Unconscious Network Atlas is a web app that lets users enter a set of words or concepts, generates provider-selected embeddings, and visualizes their semantic relationships as a network graph.

The product language is English, written for an international audience with clear, non-localized terminology.

The default flow is input-only. Users can optionally enable AI expansion to add related concepts before the graph is generated. Generated maps are public, persistent, and shareable, but editable only by their owners.

Maps owned by other users are read-only. Any user who wants to build on an existing public map can fork it, creating a new owned version that preserves attribution to the source map.

## Key Changes

### Backend

- Use Django 6 and Django Ninja.
- Add the primary domain app named `maps`; `unconscious.network` remains the product/domain name.
- Add a separate `users` app for user profiles.
- Use Django auth plus `users` profiles for map ownership. Public authentication
  is passwordless through a 10-minute email magic link; Django
  admin keeps its username/password login.
- Keep v1 synchronous; no background job queue is required for the first implementation.

### Data Model

- `ConceptMap`: title, UUID public id, owner, optional `forked_from` reference, raw input, expansion flag, model metadata, graph JSON, and `created_at`.
- `ConceptNode`: label, source type (`user` or `ai_expanded`), embedding vector, and projection metadata.
- `ConceptEdge`: source, target, similarity, and weight.
- `MapAnchor`: map-scoped lens label, normalized label, creator, contextual
  embedding text, public/private visibility, optional public-default flag, and
  timestamps. Labels are case-insensitively unique per user and map, with a
  maximum of 20 per user/map and at most one public default per map.
- `MapAnchorEvaluation`: cached node similarity, score, and rank overlay for a
  published version or timestamped draft revision, including the effective
  embedding provider and model.
- `UserProfile`: one-to-one profile for Django `User`, with a unique public
  handle used for attribution without exposing the account email.

### API

- `POST /api/maps/`: create a map from concepts, optional title, and `expand=false|true`.
- `GET /api/maps/{public_id}/`: fetch the latest published version plus the
  current user's draft, when they own the map.
- `GET /api/maps/{public_id}/draft/`: fetch the owner's private draft as a
  structured JSON graph payload. Anonymous users and non-owners receive `404`.
- `GET /api/maps/{public_id}/versions/{version_number}/`: fetch a permanent,
  publicly readable published snapshot as structured JSON.
- `GET /api/maps/`: list recent public maps for the atlas index.
- `GET|POST /api/maps/{public_id}/anchors/`: list visible lenses or create a
  public owner lens/private viewer lens.
- `GET /api/maps/{public_id}/anchors/{anchor_id}/overlay/`: resolve and cache a
  lens for a published version or the owner's current draft revision.
- `PATCH|DELETE /api/maps/{public_id}/anchors/{anchor_id}/`: let the owner
  choose/clear the public default, or let a lens creator delete their lens.
- `POST /api/maps/{public_id}/versions/{version_number}/fork/`: create an owned
  copy of a published version for the current user.
- Graph mutations require ownership. Authenticated viewers may create and
  delete only their own private anchor lenses; those lenses never mutate the
  map artifact.
- Map detail pages link directly to the JSON endpoint for the snapshot being
  displayed. Graph responses expose nodes, edges, pairwise distances, and
  rendering metadata, but not embedding vectors.

### Embeddings

- Support explicit `EMBEDDING_PROVIDER=openai|cohere`; the operational default
  is OpenAI `text-embedding-3-large` shortened to 1024 dimensions.
- Keep Cohere `embed-multilingual-v3.0` with `input_type=clustering` as an
  explicit opt-in. It requires both `EMBEDDING_PROVIDER=cohere` and a non-empty
  `COHERE_API_KEY`; if the provider is requested without a key, resolve the
  whole embedding run to OpenAI rather than mixing providers.
- Persist both the requested and effective provider. Record
  `embedding_fallback_reason=missing_cohere_api_key` only when the missing-key
  fallback is used. Provider authentication, quota, network, and runtime errors
  remain visible and do not trigger a silent fallback.
- Forward `OPENAI_EMBEDDING_DIMENSIONS` through OpenAI's model-trained
  `dimensions` parameter; its default is 1024. Raw dimensions are not manually
  selected or weighted.
- Optional `COHERE_EMBEDDING_DIMENSIONS` is forwarded as `output_dimension`
  only for Cohere Embed v4.
- Keep raw cosine similarity and cosine distance as inspectable, cross-map
  values.
- Use the complete raw cosine-distance matrix for layout. Initialize with
  deterministic classical MDS, then minimize inverse-distance-weighted metric
  stress with SMACOF so the closest displayed pairs receive the strongest
  fidelity.
- Build cluster geometry separately from set-centered residual vectors and
  angular distance for sets of at least four items; smaller sets use normalized
  raw vectors. Cluster geometry must not move nodes.
- Build one deterministic average-linkage hierarchy and persist fixed 2, 3,
  and 4-cluster cuts when permitted by the node count. Default to three
  clusters (or two for a two-node map) without changing the shared projection.
- Persist sparse threshold/top-k edges for compatibility and semantic-region metadata.
- Include raw, cluster-relative, and layout values for all unordered pairs in
  graph JSON.
- Store embedding vectors in SQLite JSON for v1.
- Keep the service boundary open for pgvector later.

### AI Expansion

- Default `OPENAI_EXPANSION_MODEL=gpt-5-mini`.
- When enabled, generate 3-8 related concepts for the input set.
- Dedupe generated concepts against user-provided terms before embedding.
- Keep private embedding-helper descriptions short and single-sense, use a
  consistent English type/domain vocabulary across label languages, and do not
  invent meanings for unknown or coined tokens.
- Require exact output cardinality and non-empty descriptions; retry a fixed
  list once and fail visibly if any label still lacks context.
- After geometry fixes all cluster variants, generate one short,
  discriminative thematic label and rationale for every cluster in one batched
  request. Reject member-name enumerations, count suffixes, generic names,
  duplicate labels within a variant, and incomplete `(cluster_count,
  cluster_id)` coverage; retry once and fail visibly if incomplete.
- Embed all final terms together before graph construction.

### Frontend

- Use Django templates, vanilla JavaScript, and Tailwind CSS.
- Render new semantic snapshots from their persisted weighted-SMACOF
  coordinates; do not let a force layout overwrite the projection.
- Show cluster-reading regions and AI-generated explanatory labels from
  `meta.clusters` in the canvas, legend, and owner item list. Preserve the
  geometry-derived member/exemplar metadata and expose each label's rationale
  in detail/tooltip surfaces.
- On draft, latest-published, and permanent-version detail views, show an
  accessible segmented control for the available 2/3/4 variants. Switching is
  client-side only and must preserve node coordinates, distances, edges,
  anchor values, and the current zoom/pan transform.
- Treat anchors as a map-level lens collection, separate from graph metadata.
  Owners create public map lenses and may choose one default; authenticated
  viewers create private lenses visible only to themselves. Guests may switch
  public lenses but must sign in to add one.
- Map Detail provides `No anchor`, grouped `Map anchors` and `My anchors`, plus
  an accessible add/manage modal. A newly created lens becomes active locally;
  each page load starts from the owner default or `No anchor`. Personal choices
  are not persisted or encoded in the URL.
- Preserve each anchor's exact user-entered label and contextualize it once.
  Treat evaluation as a ranked color overlay over the fixed graph, never as an
  projection node: switching lenses cannot alter nodes, coordinates, edges, pair
  distances, clusters, or base node size.
- The create-map form has no anchor input. Landing cards, public API graph
  payloads, and social images may apply only the owner's public default; a
  personal anchor must never leak to a public surface.
- Keep persisted semantic coordinates immutable. Before label layout, apply
  only a deterministic local minimum-separation pass to dot glyphs that would
  physically overlap; retain each source coordinate and displacement as DOM
  diagnostics. Place measured text boxes around the resulting display nodes,
  treating other nodes and cluster-label pills as obstacles.
- Draw subtle dashed leader lines only for displaced labels. Use a white text
  halo without introducing new graph colors.
- Hide only labels that remain unresolved at compact/mobile widths. Every node
  remains keyboard/tap accessible through its full ARIA label, SVG title, and
  node-detail popover.
- Truncate visible node text by measured pixel width when necessary while
  preserving the full label in accessibility and detail surfaces.
- Require D3 v7, `ResizeObserver`, the exact
  `raw_cosine_weighted_smacof_v1` layout model, complete all-pair geometry, and
  finite persisted coordinates. Invalid or legacy payloads must produce a
  visible diagnostic instead of switching renderers or layout algorithms.
- The English UI should include:
  - Concept textarea.
  - Title input.
  - AI expansion toggle.
  - Generate button.
  - Graph view.
  - Node detail panel.
  - Recent atlas list.
  - Shareable map URL.
  - Fork action for maps owned by someone else.
  - Clear read-only state when viewing a non-owned map.
- Target v1 scale: 10-80 nodes per map.

## Test Plan

- Unit tests for concept parsing, normalization, dedupe, similarity calculation, all-pair distance generation, thresholding, and top-k edge generation.
- Service tests with mocked OpenAI embedding and expansion responses.
- API tests for creating maps, fetching maps, listing recent maps, invalid input, empty input, oversized input, missing API key, UUID public ids, owner-only graph mutations, read-only non-owner access, forking, and owner/viewer/guest anchor permissions.
- Anchor model/service tests cover visibility, one default, case-insensitive
  uniqueness, the 20-lens limit, cascade deletion, immutable graph geometry,
  draft cache invalidation, and per-version embedding models.
- Migration tests convert legacy embedded anchors and cached scores without
  rewriting immutable version JSON.
- Template/UI smoke tests for initial page rendering and graph payload hydration.
- Pure JavaScript tests for deterministic fixed-node label placement, collision
  removal, cluster-label obstacles, compact disclosure, and leader endpoints.
- Manual acceptance: enter 8-12 English or multilingual concepts, generate a graph, toggle expansion, reload the shared URL, verify that the persisted graph renders, verify that a non-owner sees it as read-only, and verify that forking creates an editable owned copy.
- Responsive graph acceptance: inspect dense and long-label sets at desktop and
  mobile widths; visible node labels must have zero label/label,
  label/foreign-node, and label/cluster-label overlaps, and a hidden label must
  open its full node-detail content on tap/focus.

## Assumptions

- All product UI, API-facing labels, and documentation prose are in English.
- The audience is international, so copy avoids Turkey-specific context, idioms, or culturally narrow framing.
- Public saved maps are visible by UUID URL and recent atlas list.
- Creating and forking maps require an authenticated user so ownership can be enforced.
- Non-owners can read public maps but cannot mutate the original map.
- Authenticated non-owners can attach private anchor lenses to a public map;
  these are user-specific overlays rather than map mutations.
- No background job queue in v1; requests run synchronously with clear loading and error states.
- OpenAI generation and the default embedding path use `OPENAI_API_KEY`.
  Cohere embeddings use `COHERE_API_KEY` only when explicitly selected; a
  missing Cohere key selects the full OpenAI path, while other provider errors
  remain visible.
- Provider behavior is based on official docs:
  - [OpenAI embeddings API](https://developers.openai.com/api/reference/resources/embeddings)
  - [Cohere Embed models](https://docs.cohere.com/docs/cohere-embed)
