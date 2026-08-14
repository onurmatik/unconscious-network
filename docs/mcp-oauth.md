# MCP 2026-07-28 and OAuth 2.1

The Django deployment exposes the official Python MCP SDK's stateless
Streamable HTTP transport and Django OAuth Toolkit from one ASGI process.

## Canonical production identity

- Issuer: `https://unconscious.network`
- MCP resource: `https://unconscious.network/mcp`
- Protected Resource Metadata:
  `https://unconscious.network/.well-known/oauth-protected-resource/mcp`

These values come from settings, never from an inbound `Host` header. The
reverse proxy must forward all of the following paths to the same ASGI process:

- `POST /mcp`
- `GET /.well-known/oauth-protected-resource/mcp`
- `GET /.well-known/oauth-authorization-server`
- `GET|POST /o/authorize/`
- `POST /o/token/`
- `POST /o/revoke_token/`
- `POST /o/register/` when DCR is explicitly enabled

## Install, migrate, and run

```shell
python -m pip install -r requirements.txt
python manage.py migrate
uvicorn unconscious.asgi:application \
  --host 127.0.0.1 \
  --port 8000 \
  --proxy-headers \
  --forwarded-allow-ips 127.0.0.1 \
  --no-access-log
```

`--no-access-log` is the production-safe default because an invalid client can
place a credential in a query string before the application rejects it. If
access logging is enabled, Django installs the OAuth redaction filter on the
`uvicorn.access` logger as a second line of defense.

Before updating production, inspect the database work and run deployment
checks:

```shell
python manage.py migrate --plan
python manage.py check --deploy
python manage.py test
```

DOT migrations `0001` through `0020` are supplied by
`django-oauth-toolkit==3.4.0`; the application does not fork or copy them.

## Client registration

CIMD is the preferred path. Its HTTPS fetcher is SSRF-hardened and the allowed
hosts default to `chatgpt.com`:

```dotenv
MCP_CIMD_ALLOWED_HOSTS=chatgpt.com
```

Pre-registered clients are Django OAuth Toolkit `Application` rows with:

- client type `public`
- grant type `authorization-code`
- exact HTTPS redirect URIs
- no required client secret

DCR is a compatibility fallback and is disabled by default. Enable it only for
a controlled rollout:

```dotenv
MCP_DCR_ENABLED=true
```

The registration endpoint then accepts only public clients using
`token_endpoint_auth_method=none`, authorization code (and optional refresh
token) grants, and unique redirect URIs. Registration access tokens are stored
only by SHA-256 checksum.

## MCP Inspector in DEBUG

HTTP redirect URIs remain disabled unless both the DEBUG-only gate and an exact
loopback allowlist are configured. Register the identical URI on the DOT
`Application`; changing the port, host spelling, path, trailing slash, or query
string makes it a different redirect URI.

```dotenv
DEBUG=true
MCP_OAUTH_ISSUER=http://127.0.0.1:8000
MCP_RESOURCE_URL=http://127.0.0.1:8000/mcp
MCP_RESOURCE_METADATA_URL=http://127.0.0.1:8000/.well-known/oauth-protected-resource/mcp
MCP_ALLOW_INSECURE_LOOPBACK_REDIRECTS=true
MCP_DEBUG_LOOPBACK_REDIRECT_URIS=http://localhost:6274/oauth/callback
```

Run the Inspector against `http://127.0.0.1:8000/mcp`. Do not paste an
authorization code, PKCE verifier, access token, or refresh token into chat,
configuration files, or logs.

The value above is the web Inspector's default callback. Its CLI/TUI default is
`http://127.0.0.1:6276/oauth/callback`; add that exact URI to both the environment
allowlist and the pre-registered application only when using those surfaces.

## Authorization contract

`tools/list` is public and deterministic: all 14 tools are returned in manifest
order with a public five-minute cache hint. Each descriptor mirrors its
`securitySchemes` under `_meta`, and the narrow ASGI compatibility layer also
adds the same field at the descriptor's top level for OpenAI clients.

MCP accepts credentials only as `Authorization: Bearer ...`. Session cookies do
not authenticate MCP calls. Missing credentials return `401`, invalid or
resource-mismatched tokens return `401 invalid_token`, and missing scopes return
`403 insufficient_scope`. Tool-call authorization errors mirror the HTTP
challenge under `_meta["mcp/www_authenticate"]` for linking and write-scope
step-up.
