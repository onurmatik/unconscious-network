# Unconscious Network Atlas Specification

## Summary

Unconscious Network Atlas is a web app that lets users enter a set of words or concepts, generates OpenAI embeddings, and visualizes their semantic relationships as a network graph.

The product language is English, written for an international audience with clear, non-localized terminology.

The default flow is input-only. Users can optionally enable AI expansion to add related concepts before the graph is generated. Generated maps are public, persistent, and shareable, but editable only by their owners.

Maps owned by other users are read-only. Any user who wants to build on an existing public map can fork it, creating a new owned version that preserves attribution to the source map.

## Key Changes

### Backend

- Use Django 6 and Django Ninja.
- Add the primary domain app named `maps`; `unconscious.network` remains the product/domain name.
- Add a separate `users` app for user profiles.
- Use Django auth plus `users` profiles for map ownership.
- Keep v1 synchronous; no background job queue is required for the first implementation.

### Data Model

- `ConceptMap`: title, UUID public id, owner, optional `forked_from` reference, raw input, expansion flag, model metadata, graph JSON, and `created_at`.
- `ConceptNode`: label, source type (`user` or `ai_expanded`), embedding vector, and projection metadata.
- `ConceptEdge`: source, target, similarity, and weight.
- `UserProfile`: one-to-one profile for Django `User`, used for public display metadata and future profile expansion.

### API

- `POST /api/maps/`: create a map from concepts, optional title, and `expand=false|true`.
- `GET /api/maps/{public_id}/`: fetch a persisted graph payload by UUID public id.
- `GET /api/maps/`: list recent public maps for the atlas index.
- `POST /api/maps/{public_id}/fork/`: create an owned copy of a public map for the current user.
- Any mutation endpoint for an existing map must require ownership. Non-owners can read and fork, but cannot edit the original map.

### Embeddings

- Default `OPENAI_EMBEDDING_MODEL=text-embedding-3-small`.
- Use cosine similarity.
- Persist sparse threshold/top-k edges for compatibility and semantic-region metadata.
- Include all unordered pairwise cosine distances in graph JSON for layout.
- Store embedding vectors in SQLite JSON for v1.
- Keep the service boundary open for pgvector later.

### AI Expansion

- Default `OPENAI_EXPANSION_MODEL=gpt-5-mini`.
- When enabled, generate 3-8 related concepts for the input set.
- Dedupe generated concepts against user-provided terms before embedding.
- Embed all final terms together before graph construction.

### Frontend

- Use Django templates, vanilla JavaScript, and Tailwind CSS.
- Use a D3 force graph driven by invisible all-pair distance constraints.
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
- API tests for creating maps, fetching maps, listing recent maps, invalid input, empty input, oversized input, missing API key, UUID public ids, owner-only mutations, read-only non-owner access, and forking.
- Template/UI smoke tests for initial page rendering and graph payload hydration.
- Manual acceptance: enter 8-12 English or multilingual concepts, generate a graph, toggle expansion, reload the shared URL, verify that the persisted graph renders, verify that a non-owner sees it as read-only, and verify that forking creates an editable owned copy.

## Assumptions

- All product UI, API-facing labels, and documentation prose are in English.
- The audience is international, so copy avoids Turkey-specific context, idioms, or culturally narrow framing.
- Public saved maps are visible by UUID URL and recent atlas list.
- Creating and forking maps require an authenticated user so ownership can be enforced.
- Non-owners can read public maps but cannot mutate the original map.
- No background job queue in v1; requests run synchronously with clear loading and error states.
- OpenAI API key comes from `OPENAI_API_KEY`; a missing key produces a visible setup error.
- OpenAI embedding defaults are based on official docs:
  - [Embeddings guide](https://platform.openai.com/docs/guides/embeddings)
  - [text-embedding-3-small](https://platform.openai.com/docs/models/text-embedding-3-small)
