from __future__ import annotations

import json
from urllib.parse import parse_qs

from django.conf import settings

from .policy import required_scopes
from .server import current_access_token, current_actor, token_verifier


def _headers(scope, name: bytes) -> list[str]:
    return [
        value.decode('latin-1')
        for key, value in scope.get('headers', [])
        if key.lower() == name
    ]


def _escape_challenge_value(value: str) -> str:
    return value.replace('\\', '\\\\').replace('"', '\\"')


def build_challenge(
    scopes=(),
    *,
    error: str | None = None,
    description: str | None = None,
) -> str:
    parts = [f'resource_metadata="{_escape_challenge_value(settings.MCP_RESOURCE_METADATA_URL)}"']
    if scopes:
        parts.append(f'scope="{_escape_challenge_value(" ".join(scopes))}"')
    if error:
        parts.append(f'error="{_escape_challenge_value(error)}"')
    if description:
        parts.append(f'error_description="{_escape_challenge_value(description)}"')
    return f'Bearer {", ".join(parts)}'


async def _read_request_body(receive, *, limit=1_048_576):
    chunks = []
    size = 0
    more = True
    while more:
        message = await receive()
        if message['type'] != 'http.request':
            continue
        chunk = message.get('body', b'')
        size += len(chunk)
        if size > limit:
            return b''
        chunks.append(chunk)
        more = message.get('more_body', False)
    return b''.join(chunks)


def _request_id(body: bytes):
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
        return None
    return payload.get('id') if isinstance(payload, dict) else None


def _auth_result_body(request_id, *, challenge, message, code):
    return {
        'jsonrpc': '2.0',
        'id': request_id,
        'result': {
            'content': [{'type': 'text', 'text': message}],
            'structuredContent': {
                'error': {
                    'code': code,
                    'message': message,
                }
            },
            '_meta': {'mcp/www_authenticate': [challenge]},
            'isError': True,
            'resultType': 'complete',
        },
    }


async def _send_json(send, status, payload, *, challenge=None):
    body = json.dumps(payload, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
    headers = [
        (b'content-type', b'application/json'),
        (b'content-length', str(len(body)).encode('ascii')),
        (b'cache-control', b'no-store'),
        (b'pragma', b'no-cache'),
    ]
    if challenge:
        headers.append((b'www-authenticate', challenge.encode('latin-1')))
    await send({'type': 'http.response.start', 'status': status, 'headers': headers})
    await send({'type': 'http.response.body', 'body': body})


class MCPHTTPMiddleware:
    """Per-tool Bearer authorization plus the narrow OpenAI descriptor extension."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            await self.app(scope, receive, send)
            return

        method_headers = _headers(scope, b'mcp-method')
        name_headers = _headers(scope, b'mcp-name')
        mcp_method = method_headers[0] if len(method_headers) == 1 else None
        tool_name = name_headers[0] if len(name_headers) == 1 else ''

        if scope.get('method') == 'POST' and not mcp_method:
            await _send_json(
                send,
                400,
                {'error': 'invalid_request', 'error_description': 'Mcp-Method is required.'},
            )
            return
        if mcp_method == 'tools/call' and not tool_name:
            await _send_json(
                send,
                400,
                {'error': 'invalid_request', 'error_description': 'Mcp-Name is required.'},
            )
            return

        query = parse_qs(scope.get('query_string', b'').decode('latin-1'), keep_blank_values=True)
        if 'access_token' in query:
            await _send_json(
                send,
                400,
                {
                    'error': 'invalid_request',
                    'error_description': 'Access tokens are accepted only in Authorization headers.',
                },
            )
            return

        content_types = _headers(scope, b'content-type')
        if content_types and content_types[0].split(';', 1)[0].strip().lower() == (
            'application/x-www-form-urlencoded'
        ):
            form_body = await _read_request_body(receive)
            form = parse_qs(form_body.decode('latin-1'), keep_blank_values=True)
            if 'access_token' in form:
                await _send_json(
                    send,
                    400,
                    {
                        'error': 'invalid_request',
                        'error_description': (
                            'Access tokens are accepted only in Authorization headers.'
                        ),
                    },
                )
                return

            sent = False

            async def replay_form_body():
                nonlocal sent
                if sent:
                    return {'type': 'http.disconnect'}
                sent = True
                return {'type': 'http.request', 'body': form_body, 'more_body': False}

            receive = replay_form_body

        authorization_headers = _headers(scope, b'authorization')
        if len(authorization_headers) > 1:
            await _send_json(
                send,
                400,
                {'error': 'invalid_request', 'error_description': 'Multiple credentials are not allowed.'},
            )
            return

        raw_token = None
        if authorization_headers:
            scheme, separator, credential = authorization_headers[0].partition(' ')
            if not separator or scheme.lower() != 'bearer' or not credential:
                await _send_json(
                    send,
                    400,
                    {'error': 'invalid_request', 'error_description': 'A Bearer credential is required.'},
                )
                return
            raw_token = credential

        principal = await token_verifier.verify_principal(raw_token) if raw_token else None
        scopes = required_scopes(tool_name, credential_supplied=raw_token is not None)
        if raw_token and principal is None:
            header_challenge = build_challenge(
                scopes,
                error='invalid_token',
                description='The access token is invalid or expired.',
            )
            meta_challenge = header_challenge
            await self._send_auth_result(
                scope,
                receive,
                send,
                status=401,
                header_challenge=header_challenge,
                meta_challenge=meta_challenge,
                message='The access token is invalid or expired.',
                code='INVALID_TOKEN',
            )
            return

        if scopes and principal is None:
            header_challenge = build_challenge(scopes)
            meta_challenge = build_challenge(
                scopes,
                error='invalid_token',
                description='Authentication is required.',
            )
            await self._send_auth_result(
                scope,
                receive,
                send,
                status=401,
                header_challenge=header_challenge,
                meta_challenge=meta_challenge,
                message='Authentication is required.',
                code='AUTHENTICATION_REQUIRED',
            )
            return

        if principal and any(scope_name not in principal.access_token.scopes for scope_name in scopes):
            challenge = build_challenge(
                scopes,
                error='insufficient_scope',
                description='The access token does not contain the required scope.',
            )
            await self._send_auth_result(
                scope,
                receive,
                send,
                status=403,
                header_challenge=challenge,
                meta_challenge=challenge,
                message='The access token does not contain the required scope.',
                code='INSUFFICIENT_SCOPE',
            )
            return

        actor_token = current_actor.set(principal.actor if principal else None)
        access_token_token = current_access_token.set(principal.access_token if principal else None)
        try:
            await self._call_and_rewrite(scope, receive, send, mcp_method, tool_name, principal)
        finally:
            current_access_token.reset(access_token_token)
            current_actor.reset(actor_token)

    async def _send_auth_result(
        self,
        scope,
        receive,
        send,
        *,
        status,
        header_challenge,
        meta_challenge,
        message,
        code,
    ):
        if _headers(scope, b'mcp-method') == ['tools/call']:
            request_id = _request_id(await _read_request_body(receive))
            payload = _auth_result_body(
                request_id,
                challenge=meta_challenge,
                message=message,
                code=code,
            )
        else:
            payload = {'error': code.lower(), 'error_description': message}
        await _send_json(send, status, payload, challenge=header_challenge)

    async def _call_and_rewrite(self, scope, receive, send, mcp_method, tool_name, principal):
        messages = []

        async def capture(message):
            messages.append(message)

        await self.app(scope, receive, capture)
        if not messages:
            return

        start = next((item for item in messages if item['type'] == 'http.response.start'), None)
        bodies = [item for item in messages if item['type'] == 'http.response.body']
        if start is None or not bodies or any(item.get('more_body') for item in bodies):
            for message in messages:
                await send(message)
            return

        raw_body = b''.join(item.get('body', b'') for item in bodies)
        try:
            payload = json.loads(raw_body)
        except (json.JSONDecodeError, UnicodeDecodeError):
            for message in messages:
                await send(message)
            return

        status = start['status']
        challenge = None
        if mcp_method == 'tools/list':
            for tool in payload.get('result', {}).get('tools', []):
                schemes = tool.get('_meta', {}).get('securitySchemes')
                if schemes is not None:
                    tool['securitySchemes'] = schemes
        elif mcp_method == 'tools/call' and principal is None:
            structured = payload.get('result', {}).get('structuredContent') or {}
            if structured.get('error', {}).get('code') == 'AUTHENTICATION_REQUIRED':
                scopes = required_scopes(tool_name, credential_supplied=True) or ('read',)
                header_challenge = build_challenge(scopes)
                meta_challenge = build_challenge(
                    scopes,
                    error='invalid_token',
                    description='Authentication is required.',
                )
                payload['result'].setdefault('_meta', {})['mcp/www_authenticate'] = [meta_challenge]
                payload['result']['isError'] = True
                status = 401
                challenge = header_challenge

        body = json.dumps(payload, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
        headers = [
            (key, value)
            for key, value in start.get('headers', [])
            if key.lower() not in {b'content-length', b'www-authenticate'}
        ]
        headers.append((b'content-length', str(len(body)).encode('ascii')))
        if challenge:
            headers.extend(
                [
                    (b'www-authenticate', challenge.encode('latin-1')),
                    (b'cache-control', b'no-store'),
                    (b'pragma', b'no-cache'),
                ]
            )
        await send({'type': 'http.response.start', 'status': status, 'headers': headers})
        await send({'type': 'http.response.body', 'body': body})
