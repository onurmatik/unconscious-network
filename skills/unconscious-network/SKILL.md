---
name: unconscious-network
description: Create, find, inspect, interpret, edit, publish, fork, and apply anchor lenses to Unconscious Network semantic concept maps through its connected MCP server. Use when the user names Unconscious Network or unconscious.network, provides an Unconscious Network map URL or ID, asks to manage their maps or drafts, or explicitly wants this service to build or analyze a semantic concept map. Do not use for generic brainstorming, standalone Jungian analysis, or unrelated diagramming unless the user explicitly requests Unconscious Network.
---

# Unconscious Network

Use the connected `unconscious-network` MCP tools to complete the user's map workflow.

## Keep the workflow boundary

- Treat current MCP tool descriptors and `structuredContent` as the source of truth for inputs, live data, authorization, account capabilities, errors, approval behavior, and side-effect controls.
- Let the native client perform account linking, authentication, permission step-up, and host approvals. Never request or handle credentials, construct direct HTTP requests, import the server's Python contract, or offer a token-based fallback.
- Stop and tell the user to connect or enable the `unconscious-network` MCP integration when the dependency is unavailable. Do not substitute browser automation or the public website API.
- Treat a map URL or ID supplied by the user as a candidate until `get_map` validates it. Use revisions, node IDs, anchor IDs, job IDs, versions, and web URLs exactly as returned by the tools; never invent or reconstruct an opaque value.
- Read the error envelope when a tool fails, report its current message and useful details, and follow only the retry or linking guidance present in that result. Do not maintain a separate error classification.

## Resolve the user's target

1. Identify whether the user wants to discover, read, create, edit, publish, fork, or work with an anchor lens.
2. Validate a user-provided map URL or ID with `get_map`. Call `search_maps` when a title, owner, or query must be resolved to a map, and preserve the returned cursor when the user requests more results.
3. If several maps or artifacts could satisfy a mutation, show concise candidates and ask the user to choose. Do not guess.
4. Call `get_map` for the selected artifact. Request summary detail for ordinary routing and graph detail only when the task needs nodes, distances, clusters, or an opaque node ID.
5. Keep the fixed base graph separate from any anchor overlay. Use `get_map_anchor_overlay` when the user asks to inspect an existing lens.

## Preserve idempotency

- Generate a new idempotency UUID v4 for every distinct mutation intent.
- Reuse the same UUID and identical arguments only when retrying that exact intent after an uncertain result or resuming it after a native client challenge.
- Generate a new UUID when the tool, target, revision, payload, or requested outcome changes. Never repeat a completed action with its old UUID.

## Create a map

1. Call `get_account_capabilities` immediately before planning a new owned map. Treat the result as a live snapshot, not as local enforcement or a promise that creation will succeed.
2. Treat each requested map as a separate sequential intent. For multiple maps, repeat capability check, mutation, and terminal job handling one map at a time; never project batch capacity from one snapshot.
3. Select the source form from the user's input:
   - Use a brief source for a prose topic or generation brief.
   - Use a concepts source for an explicit flat concept list.
   - Use a sets source for explicitly named comparison groups.
4. Preserve user-provided labels and group membership. Do not add concepts, enable expansion, choose a title, or override relationship settings unless the user requested it; otherwise omit optional controls and let the live tool schema apply its defaults.
5. Apply the idempotency rule and call `create_map`.
6. Follow the returned generation job with the job workflow below before starting another owned-map intent.

## Follow generation jobs

1. Use the job ID returned by `create_map` or `replace_map_draft`.
2. Call `get_map_generation_job` no sooner than the returned `poll_after_ms` while the job remains non-terminal.
3. Stop polling when the tool reports a terminal result. On success, use the returned map ID to fetch the completed draft with `get_map` before interpreting it or reporting completion. On failure, report the job's error without reclassifying it.
4. If the execution window ends first, return the job ID, current status, progress, and message so the workflow can resume safely.

## Edit a draft

1. Call `get_map` for the current draft immediately before every draft mutation. Use its latest revision; request graph detail when resolving an item to an opaque node ID.
2. Ask the user to choose when a requested item matches more than one node. Never reuse a node ID from another revision.
3. Use the tool matching the requested change:
   - Call `replace_map_draft` to regenerate the complete draft from a new source, then follow its generation job.
   - Call `rename_map_draft` to change only the draft title.
   - Call `remove_map_draft_item` to remove the resolved item from the current revision.
4. Apply the idempotency rule to the requested mutation.
5. If the server says the draft changed, fetch it again and proceed only when the user's intended target is still unambiguous.

## Publish or fork

- To publish, fetch the current draft with `get_map`, use its returned revision, apply the idempotency rule, and call `publish_map`. Let the native client apply the tool's current approval behavior.
- To fork, resolve the exact immutable public version with `get_map`, call `get_account_capabilities` immediately before the fork, apply the idempotency rule, and call `fork_map_version`. Treat the fork as a separate sequential owned-map intent, never infer batch capacity from an earlier snapshot, and never imply that the source version changed.

## Work with anchor lenses

1. Call `get_map` to resolve the exact draft revision or published version and the visible anchor IDs.
2. Call `create_map_anchor` with that returned target when the user asks for a new lens. Use the returned overlay for the immediate interpretation.
3. Call `get_map_anchor_overlay` to inspect an existing anchor on the selected target.
4. Call `set_default_map_anchor` only when the user explicitly asks to choose or clear a default.
5. Call `delete_map_anchor` only for the exact anchor the user identified. Let the native client apply the tool's current safeguards.
6. Describe an anchor as an overlay on the fixed graph; never claim that it changed node geometry, clusters, or pair distances.

## Report the outcome

- Lead with what was found, created, changed, or left unchanged.
- Include returned titles, stable identifiers, artifact or job status, and the server-provided web URL when useful.
- Ground graph interpretations in returned nodes, clusters, distances, and overlays. Distinguish observed tool data from interpretation.
- Never claim a mutation succeeded when the tool returned an error or an unresolved job.
- Respond in the user's language while preserving product labels and identifiers exactly.
