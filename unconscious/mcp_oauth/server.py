from __future__ import annotations

import hashlib
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from asgiref.sync import sync_to_async
from django.conf import settings
from django.utils import timezone
from mcp import types
from mcp.server.auth.provider import AccessToken as MCPAccessToken
from mcp.server.caching import CacheHint
from mcp.server.mcpserver import MCPServer
from oauth2_provider.models import AbstractApplication, get_access_token_model

from maps.agent_contract import get_tool_manifest, invoke_tool
from unconscious.db import run_db_task

from .policy import security_schemes


_run_db_task = sync_to_async(run_db_task, thread_sensitive=True)
current_actor: ContextVar[Any | None] = ContextVar('mcp_current_actor', default=None)
current_access_token: ContextVar[MCPAccessToken | None] = ContextVar(
    'mcp_current_access_token', default=None
)


@dataclass(frozen=True)
class VerifiedPrincipal:
    actor: Any
    access_token: MCPAccessToken


class DjangoTokenVerifier:
    async def verify_token(self, raw_token: str) -> MCPAccessToken | None:
        principal = await self.verify_principal(raw_token)
        return principal.access_token if principal else None

    async def verify_principal(self, raw_token: str) -> VerifiedPrincipal | None:
        if not raw_token or len(raw_token) > 4096 or any(char.isspace() for char in raw_token):
            return None
        checksum = hashlib.sha256(raw_token.encode('utf-8')).hexdigest()

        def load_principal():
            token = (
                get_access_token_model()
                .objects.select_related('user', 'application')
                .filter(token_checksum=checksum)
                .first()
            )
            if (
                token is None
                or token.expires <= timezone.now()
                or token.user_id is None
                or token.application_id is None
                or not token.user.is_active
                or token.application.client_type != AbstractApplication.CLIENT_PUBLIC
                or list(token.resource or []) != [settings.MCP_RESOURCE_URL]
            ):
                return None

            scopes = token.scope.split()
            access_token = MCPAccessToken(
                token='',
                client_id=token.application.client_id,
                scopes=scopes,
                expires_at=int(token.expires.timestamp()),
                resource=settings.MCP_RESOURCE_URL,
                subject=str(token.user_id),
                claims={
                    'iss': settings.MCP_OAUTH_ISSUER,
                    'user_id': token.user_id,
                },
            )
            return VerifiedPrincipal(actor=token.user, access_token=access_token)

        return await _run_db_task(load_principal)


class UnconsciousMCPServer(MCPServer):
    async def list_tools(self) -> list[types.Tool]:
        manifest = get_tool_manifest()
        tools: list[types.Tool] = []
        for descriptor in manifest['tools']:
            schemes = security_schemes(descriptor['name'])
            meta = {
                'securitySchemes': schemes,
                'requiresConfirmation': descriptor['requiresConfirmation'],
                'contractVersion': manifest['contract_version'],
            }
            tools.append(
                types.Tool(
                    name=descriptor['name'],
                    title=descriptor['title'],
                    description=descriptor['description'],
                    input_schema=descriptor['inputSchema'],
                    output_schema=descriptor['outputSchema'],
                    annotations=types.ToolAnnotations.model_validate(descriptor['annotations']),
                    meta=meta,
                )
            )
        return tools

    async def call_tool(self, name, arguments, context=None):
        actor = current_actor.get()
        result = await _run_db_task(
            invoke_tool,
            name,
            arguments,
            actor=actor,
        )
        error = result.get('error')
        if error:
            text = error.get('message') or 'The tool call failed.'
        else:
            text = f'{name} completed successfully.'
        return types.CallToolResult(
            content=[types.TextContent(type='text', text=text)],
            structured_content=result,
            is_error=bool(error),
        )


token_verifier = DjangoTokenVerifier()


def create_mcp_server():
    # StreamableHTTPSessionManager instances are single-lifespan objects. A factory
    # also makes isolated ASGI integration tests possible without reusing a manager.
    return UnconsciousMCPServer(
        name='unconscious-network',
        title='Unconscious Network',
        description='Create, inspect, publish, and anchor semantic concept maps.',
        version='1.0.0',
        cache_hints={
            'tools/list': CacheHint(ttl_ms=300_000, scope='public'),
        },
    )
