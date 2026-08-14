from __future__ import annotations

from collections.abc import Sequence


OPTIONAL_READ_TOOLS = frozenset(
    {
        'search_maps',
        'get_map',
        'get_map_anchor_overlay',
    }
)

PROTECTED_READ_TOOLS = frozenset(
    {
        'get_account_capabilities',
        'get_map_generation_job',
    }
)

WRITE_TOOLS = frozenset(
    {
        'create_map',
        'replace_map_draft',
        'rename_map_draft',
        'remove_map_draft_item',
        'publish_map',
        'fork_map_version',
        'create_map_anchor',
        'set_default_map_anchor',
        'delete_map_anchor',
    }
)


def security_schemes(tool_name: str) -> list[dict[str, object]]:
    if tool_name in OPTIONAL_READ_TOOLS:
        return [
            {'type': 'noauth'},
            {'type': 'oauth2', 'scopes': ['read']},
        ]
    if tool_name in PROTECTED_READ_TOOLS:
        return [{'type': 'oauth2', 'scopes': ['read']}]
    if tool_name in WRITE_TOOLS:
        return [{'type': 'oauth2', 'scopes': ['read', 'write']}]
    return []


def required_scopes(tool_name: str, *, credential_supplied: bool) -> Sequence[str]:
    if tool_name in OPTIONAL_READ_TOOLS:
        return ('read',) if credential_supplied else ()
    if tool_name in PROTECTED_READ_TOOLS:
        return ('read',)
    if tool_name in WRITE_TOOLS:
        return ('read', 'write')
    return ()
