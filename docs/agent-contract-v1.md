# Unconscious Network Agent Contract v1

The application exposes a transport-neutral agent contract at
`maps.agent_contract`. MCP and OAuth adapters should depend on this module
rather than calling the browser/session API directly.

## Runtime interface

- `get_tool_manifest()` returns the 13 tool definitions, JSON Schemas,
  model-facing descriptions, safety annotations, and confirmation metadata.
- `invoke_tool(name, arguments, actor=...)` validates input, applies
  resource-level authorization, executes the tool, and returns the canonical
  success or error envelope.
- Contract identifier: `unconscious-network.agent.v1`.

Every success has the shape:

```json
{
  "contract_version": "unconscious-network.agent.v1",
  "data": {},
  "request_id": "uuid"
}
```

Every failure has the shape:

```json
{
  "contract_version": "unconscious-network.agent.v1",
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Tool input is invalid.",
    "retryable": false,
    "details": {}
  },
  "request_id": "uuid"
}
```

## Tool surface

Read tools:

- `search_maps`
- `get_map`
- `get_map_generation_job`
- `get_map_anchor_overlay`

Map mutation tools:

- `create_map`
- `replace_map_draft`
- `rename_map_draft`
- `remove_map_draft_item`
- `publish_map`
- `fork_map_version`

Anchor mutation tools:

- `create_map_anchor`
- `set_default_map_anchor`
- `delete_map_anchor`

Only `publish_map`, `remove_map_draft_item`, and `delete_map_anchor` carry
`requiresConfirmation=true`. MCP adapters must preserve this metadata and must
not invent a `confirmed` input parameter.

## Consistency and privacy

- Draft mutations require the opaque revision returned by `get_map`.
- Draft node IDs are opaque and valid only for that revision.
- Every mutation requires a UUID idempotency key. Completed results are replayed
  for 24 hours; reuse with different input returns `IDEMPOTENCY_CONFLICT`.
- Map generation is asynchronous. Poll `get_map_generation_job` until the job
  reaches `succeeded` or `failed`.
- Public map reads never expose a private draft or private viewer anchor.
- Results omit raw embeddings, tokens, email addresses, secrets, and internal
  Django usernames.
- `get_map(detail="graph")` returns the fixed base graph. Anchor rankings are a
  separate overlay returned by `get_map_anchor_overlay`.

OAuth scope names and the MCP transport are intentionally not defined here;
they are the next integration layer over these resource-level rules.
