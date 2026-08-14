from __future__ import annotations

from contextlib import asynccontextmanager
from urllib.parse import urlparse

from django.conf import settings
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.routing import Mount, Route

from .middleware import MCPHTTPMiddleware
from .server import create_mcp_server


def create_application(django_application):
    mcp_server = create_mcp_server()
    resource = urlparse(settings.MCP_RESOURCE_URL)
    issuer = urlparse(settings.MCP_OAUTH_ISSUER)
    allowed_hosts = [resource.netloc]
    allowed_origins = [f'{issuer.scheme}://{issuer.netloc}']
    if settings.DEBUG:
        allowed_hosts += ['testserver', 'localhost:*', '127.0.0.1:*', '[::1]:*']
        allowed_origins += [
            'http://testserver',
            'http://localhost:*',
            'http://127.0.0.1:*',
            'http://[::1]:*',
        ]

    mcp_http_application = mcp_server.streamable_http_app(
        streamable_http_path='/mcp',
        json_response=True,
        stateless_http=True,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=allowed_hosts,
            allowed_origins=allowed_origins,
        ),
        host=resource.hostname or '127.0.0.1',
    )
    protected_mcp_application = MCPHTTPMiddleware(mcp_http_application)

    @asynccontextmanager
    async def lifespan(_application):
        # Mounted ASGI applications do not receive lifespan events from Starlette.
        async with mcp_http_application.router.lifespan_context(mcp_http_application):
            yield

    return Starlette(
        debug=settings.DEBUG,
        routes=[
            Route('/mcp', protected_mcp_application),
            Mount('/', app=django_application),
        ],
        lifespan=lifespan,
    )
