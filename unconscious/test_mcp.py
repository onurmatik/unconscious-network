import hashlib
import socket
import threading
import time
from datetime import timedelta

import anyio
import uvicorn
from asgiref.sync import async_to_sync
from django.conf import settings
from django.contrib.auth.models import User
from django.core.asgi import get_asgi_application
from django.db import connection
from django.test import TestCase, TransactionTestCase, override_settings
from django.utils import timezone
from mcp.client.client import Client as OfficialMCPClient
from oauth2_provider.models import AbstractApplication, get_access_token_model
from oauth2_provider.models import get_application_model
from starlette.testclient import TestClient

from maps.agent_contract import get_tool_manifest
from .mcp_oauth.asgi import create_application
from .mcp_oauth.server import token_verifier


TOOL_ORDER = [tool['name'] for tool in get_tool_manifest()['tools']]


def fresh_application():
    return create_application(get_asgi_application())


def modern_request(method, *, request_id=1, name=None, arguments=None):
    params = {
        '_meta': {
            'io.modelcontextprotocol/protocolVersion': '2026-07-28',
            'io.modelcontextprotocol/clientInfo': {
                'name': 'unconscious-network-tests',
                'version': '1',
            },
            'io.modelcontextprotocol/clientCapabilities': {},
        }
    }
    if name is not None:
        params['name'] = name
        params['arguments'] = arguments or {}
    return {
        'jsonrpc': '2.0',
        'id': request_id,
        'method': method,
        'params': params,
    }


def mcp_headers(method, *, name=None, token=None):
    headers = {
        'Accept': 'application/json',
        'Content-Type': 'application/json',
        'Mcp-Protocol-Version': '2026-07-28',
        'Mcp-Method': method,
    }
    if name is not None:
        headers['Mcp-Name'] = name
    if token is not None:
        headers['Authorization'] = f'Bearer {token}'
    return headers


class MCPDatabaseTests(TestCase):
    def test_token_lookup_preserves_the_callers_transaction(self):
        principal = async_to_sync(token_verifier.verify_principal)('unknown-token')

        self.assertIsNone(principal)
        self.assertTrue(connection.is_usable())


@override_settings(DEBUG=True)
class MCPHTTPIntegrationTests(TransactionTestCase):
    reset_sequences = True

    def setUp(self):
        self.user = User.objects.create_user(
            username='mcp-user',
            email='mcp@example.com',
        )
        self.user.profile.handle = 'mcp-user'
        self.user.profile.save(update_fields=['handle', 'updated_at'])
        self.oauth_application = get_application_model().objects.create(
            name='MCP test client',
            user=self.user,
            client_id='mcp-test-client',
            client_secret='',
            hash_client_secret=False,
            client_type=AbstractApplication.CLIENT_PUBLIC,
            authorization_grant_type=AbstractApplication.GRANT_AUTHORIZATION_CODE,
            redirect_uris='https://client.example/callback',
        )
        self.asgi_application = fresh_application()
        self.http = TestClient(self.asgi_application)
        self.http.__enter__()

    def tearDown(self):
        if self.http is not None:
            self.http.__exit__(None, None, None)
        super().tearDown()

    def issue_access_token(
        self,
        raw_token,
        *,
        scope='read',
        resource=None,
        expires=None,
    ):
        return get_access_token_model().objects.create(
            user=self.user,
            application=self.oauth_application,
            token='',
            token_checksum=hashlib.sha256(raw_token.encode()).hexdigest(),
            scope=scope,
            resource=[settings.MCP_RESOURCE_URL] if resource is None else resource,
            expires=expires or timezone.now() + timedelta(hours=1),
        )

    def call_tool(self, name, *, token=None, arguments=None, extra_headers=None):
        headers = mcp_headers('tools/call', name=name, token=token)
        headers.update(extra_headers or {})
        return self.http.post(
            '/mcp',
            headers=headers,
            json=modern_request(
                'tools/call',
                request_id=2,
                name=name,
                arguments=arguments,
            ),
        )

    def test_tools_list_is_deterministic_and_carries_both_security_scheme_views(self):
        response = self.http.post(
            '/mcp',
            headers=mcp_headers('tools/list'),
            json=modern_request('tools/list'),
        )

        self.assertEqual(response.status_code, 200)
        result = response.json()['result']
        self.assertEqual(result['cacheScope'], 'public')
        self.assertEqual(result['ttlMs'], 300_000)
        self.assertEqual([tool['name'] for tool in result['tools']], TOOL_ORDER)
        self.assertEqual(len(result['tools']), 14)

        manifest = {tool['name']: tool for tool in get_tool_manifest()['tools']}
        for tool in result['tools']:
            with self.subTest(tool=tool['name']):
                source = manifest[tool['name']]
                self.assertEqual(tool['inputSchema'], source['inputSchema'])
                self.assertEqual(tool['outputSchema'], source['outputSchema'])
                self.assertEqual(tool['annotations'], source['annotations'])
                self.assertEqual(
                    tool['_meta']['requiresConfirmation'],
                    source['requiresConfirmation'],
                )
                self.assertEqual(
                    tool['securitySchemes'],
                    tool['_meta']['securitySchemes'],
                )

    def test_public_tool_without_token_returns_normal_mcp_result(self):
        response = self.call_tool('search_maps', arguments={'scope': 'public'})

        self.assertEqual(response.status_code, 200)
        result = response.json()['result']
        self.assertFalse(result['isError'])
        self.assertIn('data', result['structuredContent'])

    def test_dual_mode_tool_promotes_contract_authentication_error_to_401(self):
        response = self.call_tool('search_maps', arguments={'scope': 'mine'})

        self.assertEqual(response.status_code, 401)
        self.assertIn('scope="read"', response.headers['www-authenticate'])
        result = response.json()['result']
        self.assertTrue(result['isError'])
        self.assertEqual(
            result['structuredContent']['error']['code'],
            'AUTHENTICATION_REQUIRED',
        )
        self.assertIn('mcp/www_authenticate', result['_meta'])

    def test_protected_tool_without_token_returns_http_and_mcp_challenge(self):
        response = self.call_tool('get_account_capabilities')

        self.assertEqual(response.status_code, 401)
        header_challenge = response.headers['www-authenticate']
        self.assertIn(f'resource_metadata="{settings.MCP_RESOURCE_METADATA_URL}"', header_challenge)
        self.assertIn('scope="read"', header_challenge)
        meta_challenge = response.json()['result']['_meta']['mcp/www_authenticate'][0]
        self.assertIn(f'resource_metadata="{settings.MCP_RESOURCE_METADATA_URL}"', meta_challenge)
        self.assertIn('scope="read"', meta_challenge)

    def test_session_cookie_is_not_mcp_authentication(self):
        self.client.force_login(self.user)
        session_cookie = self.client.cookies[settings.SESSION_COOKIE_NAME].value

        response = self.call_tool(
            'get_account_capabilities',
            extra_headers={'Cookie': f'{settings.SESSION_COOKIE_NAME}={session_cookie}'},
        )

        self.assertEqual(response.status_code, 401)

    def test_invalid_expired_revoked_and_wrong_resource_tokens_are_invalid(self):
        expired = 'expired-token'
        self.issue_access_token(
            expired,
            expires=timezone.now() - timedelta(seconds=1),
        )
        wrong_resource = 'wrong-resource-token'
        self.issue_access_token(
            wrong_resource,
            resource=[f'{settings.MCP_RESOURCE_URL}/'],
        )
        revoked = 'revoked-token'
        revoked_row = self.issue_access_token(revoked)
        revoked_row.delete()

        for raw_token in ('not-in-database', expired, wrong_resource, revoked):
            with self.subTest(raw_token=raw_token):
                response = self.call_tool('search_maps', token=raw_token)
                self.assertEqual(response.status_code, 401)
                self.assertIn('error="invalid_token"', response.headers['www-authenticate'])
                self.assertEqual(
                    response.json()['result']['structuredContent']['error']['code'],
                    'INVALID_TOKEN',
                )

    def test_read_token_cannot_mutate_and_gets_step_up_challenge(self):
        raw_token = 'read-only-token'
        self.issue_access_token(raw_token, scope='read')

        response = self.call_tool('create_map', token=raw_token)

        self.assertEqual(response.status_code, 403)
        challenge = response.headers['www-authenticate']
        self.assertIn('scope="read write"', challenge)
        self.assertIn('error="insufficient_scope"', challenge)
        self.assertEqual(
            response.json()['result']['_meta']['mcp/www_authenticate'][0],
            challenge,
        )

    def test_valid_read_token_resolves_django_actor(self):
        raw_token = 'valid-read-token'
        row = self.issue_access_token(raw_token, scope='read')

        response = self.call_tool('get_account_capabilities', token=raw_token)

        self.assertEqual(response.status_code, 200)
        result = response.json()['result']
        self.assertFalse(result['isError'])
        self.assertEqual(result['structuredContent']['data']['plan'], 'free')
        row.refresh_from_db()
        self.assertEqual(row.token, '')
        self.assertNotEqual(row.token_checksum, raw_token)

    def test_tokens_in_query_or_form_are_rejected(self):
        query_response = self.http.post(
            '/mcp?access_token=leak',
            headers=mcp_headers('tools/list'),
            json=modern_request('tools/list'),
        )
        form_response = self.http.post(
            '/mcp',
            headers={
                'Accept': 'application/json',
                'Content-Type': 'application/x-www-form-urlencoded',
                'Mcp-Protocol-Version': '2026-07-28',
                'Mcp-Method': 'tools/list',
            },
            data={'access_token': 'leak'},
        )

        self.assertEqual(query_response.status_code, 400)
        self.assertEqual(form_response.status_code, 400)
        self.assertEqual(query_response.json()['error'], 'invalid_request')
        self.assertEqual(form_response.json()['error'], 'invalid_request')

    def test_official_client_lists_and_calls_over_live_uvicorn(self):
        self.http.__exit__(None, None, None)
        self.http = None
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(('127.0.0.1', 0))
        listener.listen()
        port = listener.getsockname()[1]
        server = uvicorn.Server(
            uvicorn.Config(
                fresh_application(),
                host='127.0.0.1',
                port=port,
                log_level='warning',
                lifespan='on',
            )
        )
        thread = threading.Thread(
            target=server.run,
            kwargs={'sockets': [listener]},
            daemon=True,
        )
        thread.start()
        deadline = time.monotonic() + 5
        while not server.started and thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.01)

        async def exercise_client():
            async with OfficialMCPClient(
                f'http://127.0.0.1:{port}/mcp',
                mode='2026-07-28',
            ) as client:
                listed = await client.list_tools()
                called = await client.call_tool('search_maps', {'scope': 'public'})
                return listed, called

        try:
            self.assertTrue(server.started)
            listed, called = anyio.run(exercise_client)
            self.assertEqual([tool.name for tool in listed.tools], TOOL_ORDER)
            self.assertFalse(called.is_error)
        finally:
            server.should_exit = True
            thread.join(timeout=5)
            listener.close()


@override_settings(DEBUG=True)
class MCPHeaderConsistencyTests(TransactionTestCase):
    def test_official_server_rejects_header_and_body_method_mismatch(self):
        with TestClient(fresh_application()) as http:
            response = http.post(
                '/mcp',
                headers=mcp_headers('tools/list'),
                json=modern_request(
                    'tools/call',
                    name='get_account_capabilities',
                ),
            )

        self.assertEqual(response.status_code, 400)
        self.assertIn('does not match', response.json()['error']['message'])

    def test_official_server_rejects_header_and_body_tool_name_mismatch(self):
        with TestClient(fresh_application()) as http:
            response = http.post(
                '/mcp',
                headers=mcp_headers('tools/call', name='search_maps'),
                json=modern_request(
                    'tools/call',
                    name='create_map',
                ),
            )

        self.assertEqual(response.status_code, 400)
        self.assertIn('does not match', response.json()['error']['message'])
