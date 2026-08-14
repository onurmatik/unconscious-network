import base64
import hashlib
import logging
from datetime import timedelta
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from django.conf import settings
from django.contrib.auth.models import User
from django.test import TestCase
from django.utils import timezone
from oauth2_provider.cimd import CIMDError, SafeMetadataFetcher
from oauth2_provider.models import (
    AbstractApplication,
    get_access_token_model,
    get_application_model,
    get_refresh_token_model,
)

from .mcp_oauth.cimd import PublicClientMetadataFetcher
from .mcp_oauth.logging import OAuthCredentialRedactionFilter


class OAuthAuthorizationCodeTests(TestCase):
    redirect_uri = 'https://client.example/oauth/callback'
    verifier = 'mcp-oauth-verifier-' + ('v' * 48)

    def setUp(self):
        self.user = User.objects.create_user(
            username='oauth-user',
            email='oauth@example.com',
            password='oauth-password',
        )
        self.user.profile.handle = 'oauth-user'
        self.user.profile.save(update_fields=['handle', 'updated_at'])
        self.application = get_application_model().objects.create(
            name='OAuth public client',
            user=self.user,
            client_id='oauth-public-client',
            client_secret='',
            hash_client_secret=False,
            client_type=AbstractApplication.CLIENT_PUBLIC,
            authorization_grant_type=AbstractApplication.GRANT_AUTHORIZATION_CODE,
            redirect_uris=self.redirect_uri,
        )
        self.client.force_login(self.user)

    @classmethod
    def challenge(cls, verifier=None):
        digest = hashlib.sha256((verifier or cls.verifier).encode()).digest()
        return base64.urlsafe_b64encode(digest).rstrip(b'=').decode()

    def authorization_data(self, **overrides):
        data = {
            'client_id': self.application.client_id,
            'response_type': 'code',
            'redirect_uri': self.redirect_uri,
            'scope': 'read',
            'state': 'test-state',
            'code_challenge': self.challenge(),
            'code_challenge_method': 'S256',
            'resource': settings.MCP_RESOURCE_URL,
            'allow': 'Authorize',
        }
        data.update(overrides)
        return data

    def issue_code(self, **overrides):
        response = self.client.post('/o/authorize/', self.authorization_data(**overrides))
        self.assertEqual(response.status_code, 302, response.content)
        query = parse_qs(urlsplit(response['Location']).query)
        self.assertNotIn('error', query, query)
        return query['code'][0], query

    def exchange_code(self, code, **overrides):
        data = {
            'grant_type': 'authorization_code',
            'client_id': self.application.client_id,
            'redirect_uri': self.redirect_uri,
            'code': code,
            'code_verifier': self.verifier,
            'resource': settings.MCP_RESOURCE_URL,
        }
        data.update(overrides)
        return self.client.post('/o/token/', data)

    def issue_tokens(self, *, scope='read'):
        code, _ = self.issue_code(scope=scope)
        response = self.exchange_code(code)
        self.assertEqual(response.status_code, 200, response.content)
        return response.json()

    def test_public_client_authorization_code_pkce_and_issuer(self):
        code, authorization_query = self.issue_code()

        response = self.exchange_code(code)

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(authorization_query['iss'], [settings.MCP_OAUTH_ISSUER])
        self.assertEqual(payload['token_type'], 'Bearer')
        self.assertEqual(payload['scope'], 'read')
        self.assertNotIn('client_secret', payload)
        self.assertEqual(payload['expires_in'], 3600)

        access = get_access_token_model().objects.get(application=self.application)
        refresh = get_refresh_token_model().objects.get(application=self.application)
        self.assertEqual(access.token, '')
        self.assertEqual(refresh.token, '')
        self.assertEqual(access.resource, [settings.MCP_RESOURCE_URL])
        self.assertEqual(refresh.resource, [settings.MCP_RESOURCE_URL])
        self.assertEqual(
            access.token_checksum,
            hashlib.sha256(payload['access_token'].encode()).hexdigest(),
        )
        self.assertEqual(
            refresh.token_checksum,
            hashlib.sha256(payload['refresh_token'].encode()).hexdigest(),
        )

    def test_plain_pkce_is_rejected(self):
        response = self.client.post(
            '/o/authorize/',
            self.authorization_data(
                code_challenge=self.verifier,
                code_challenge_method='plain',
            ),
        )

        self.assertEqual(response.status_code, 302)
        query = parse_qs(urlsplit(response['Location']).query)
        self.assertNotIn('code', query)
        self.assertEqual(query['error'], ['invalid_request'])

    def test_other_grants_and_response_types_are_rejected(self):
        client_credentials = self.client.post(
            '/o/token/',
            {
                'grant_type': 'client_credentials',
                'client_id': self.application.client_id,
                'scope': 'read',
                'resource': settings.MCP_RESOURCE_URL,
            },
        )
        password = self.client.post(
            '/o/token/',
            {
                'grant_type': 'password',
                'client_id': self.application.client_id,
                'username': self.user.username,
                'password': 'oauth-password',
                'resource': settings.MCP_RESOURCE_URL,
            },
        )
        implicit = self.client.post(
            '/o/authorize/',
            self.authorization_data(response_type='token'),
        )

        self.assertIn(client_credentials.status_code, {400, 401})
        self.assertEqual(password.status_code, 400)
        self.assertIn(
            client_credentials.json()['error'],
            {'invalid_client', 'unauthorized_client'},
        )
        self.assertIn(
            password.json()['error'],
            {'invalid_client', 'unauthorized_client'},
        )
        self.assertEqual(implicit.status_code, 302)
        implicit_location = urlsplit(implicit['Location'])
        implicit_parameters = {
            **parse_qs(implicit_location.query),
            **parse_qs(implicit_location.fragment),
        }
        self.assertNotIn('access_token', implicit_parameters)
        self.assertIn(
            implicit_parameters['error'][0],
            {'unsupported_response_type', 'unauthorized_client'},
        )

    def test_wrong_verifier_code_replay_and_wrong_redirect_are_rejected(self):
        wrong_verifier_code, _ = self.issue_code()
        wrong_verifier = self.exchange_code(
            wrong_verifier_code,
            code_verifier='wrong-' + self.verifier,
        )
        self.assertEqual(wrong_verifier.status_code, 400)
        self.assertEqual(wrong_verifier.json()['error'], 'invalid_grant')

        replay_code, _ = self.issue_code()
        accepted = self.exchange_code(replay_code)
        replayed = self.exchange_code(replay_code)
        self.assertEqual(accepted.status_code, 200)
        self.assertEqual(replayed.status_code, 400)
        self.assertEqual(replayed.json()['error'], 'invalid_grant')

        wrong_redirect_code, _ = self.issue_code()
        wrong_redirect = self.exchange_code(
            wrong_redirect_code,
            redirect_uri=f'{self.redirect_uri}?extra=1',
        )
        self.assertEqual(wrong_redirect.status_code, 400)
        self.assertEqual(wrong_redirect.json()['error'], 'invalid_request')

    def test_unregistered_authorization_redirect_is_not_used(self):
        response = self.client.post(
            '/o/authorize/',
            self.authorization_data(redirect_uri=f'{self.redirect_uri}?extra=1'),
        )

        self.assertEqual(response.status_code, 400)
        self.assertNotIn('Location', response)

    def test_missing_wrong_and_multiple_authorization_resources_are_invalid_target(self):
        requests = []
        missing = self.authorization_data()
        missing.pop('resource')
        requests.append(missing)
        requests.append(self.authorization_data(resource=f'{settings.MCP_RESOURCE_URL}/'))
        multiple = self.authorization_data()
        multiple['resource'] = [settings.MCP_RESOURCE_URL, settings.MCP_RESOURCE_URL]
        requests.append(multiple)

        for data in requests:
            with self.subTest(resources=data.get('resource')):
                response = self.client.post('/o/authorize/', data)
                self.assertEqual(response.status_code, 302)
                query = parse_qs(urlsplit(response['Location']).query)
                self.assertNotIn('code', query)
                self.assertEqual(query['error'], ['invalid_target'])

    def test_missing_wrong_and_multiple_token_resources_are_invalid_target(self):
        resource_values = (
            [],
            [f'{settings.MCP_RESOURCE_URL}/'],
            [settings.MCP_RESOURCE_URL, settings.MCP_RESOURCE_URL],
        )
        for resources in resource_values:
            with self.subTest(resources=resources):
                code, _ = self.issue_code()
                data = {
                    'grant_type': 'authorization_code',
                    'client_id': self.application.client_id,
                    'redirect_uri': self.redirect_uri,
                    'code': code,
                    'code_verifier': self.verifier,
                    'resource': resources,
                }
                response = self.client.post('/o/token/', data)
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.json()['error'], 'invalid_target')

    def test_refresh_rotation_replay_revokes_the_token_family(self):
        initial = self.issue_tokens()

        rotated = self.client.post(
            '/o/token/',
            {
                'grant_type': 'refresh_token',
                'client_id': self.application.client_id,
                'refresh_token': initial['refresh_token'],
                'resource': settings.MCP_RESOURCE_URL,
            },
        )
        self.assertEqual(rotated.status_code, 200, rotated.content)
        rotated_payload = rotated.json()
        self.assertNotEqual(rotated_payload['refresh_token'], initial['refresh_token'])

        replay = self.client.post(
            '/o/token/',
            {
                'grant_type': 'refresh_token',
                'client_id': self.application.client_id,
                'refresh_token': initial['refresh_token'],
                'resource': settings.MCP_RESOURCE_URL,
            },
        )
        self.assertEqual(replay.status_code, 400)
        self.assertEqual(replay.json()['error'], 'invalid_grant')

        family = get_refresh_token_model().objects.first().token_family
        refresh_rows = get_refresh_token_model().objects.filter(token_family=family)
        self.assertTrue(refresh_rows.exists())
        self.assertTrue(all(row.revoked is not None for row in refresh_rows))

        rotated_reuse = self.client.post(
            '/o/token/',
            {
                'grant_type': 'refresh_token',
                'client_id': self.application.client_id,
                'refresh_token': rotated_payload['refresh_token'],
                'resource': settings.MCP_RESOURCE_URL,
            },
        )
        self.assertEqual(rotated_reuse.status_code, 400)
        self.assertEqual(rotated_reuse.json()['error'], 'invalid_grant')

    def test_public_client_can_revoke_hashed_access_token_without_secret(self):
        issued = self.issue_tokens()
        checksum = hashlib.sha256(issued['access_token'].encode()).hexdigest()

        response = self.client.post(
            '/o/revoke_token/',
            {
                'client_id': self.application.client_id,
                'token': issued['access_token'],
                'token_type_hint': 'access_token',
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertFalse(
            get_access_token_model().objects.filter(token_checksum=checksum).exists()
        )

    def test_refresh_token_absolute_lifetime_is_enforced(self):
        initial = self.issue_tokens()
        rotated = self.client.post(
            '/o/token/',
            {
                'grant_type': 'refresh_token',
                'client_id': self.application.client_id,
                'refresh_token': initial['refresh_token'],
                'resource': settings.MCP_RESOURCE_URL,
            },
        )
        self.assertEqual(rotated.status_code, 200)
        family = get_refresh_token_model().objects.order_by('created').first().token_family
        oldest = (
            get_refresh_token_model()
            .objects.filter(token_family=family)
            .order_by('created')
            .first()
        )
        get_refresh_token_model().objects.filter(pk=oldest.pk).update(
            created=timezone.now() - timedelta(days=31)
        )

        response = self.client.post(
            '/o/token/',
            {
                'grant_type': 'refresh_token',
                'client_id': self.application.client_id,
                'refresh_token': rotated.json()['refresh_token'],
                'resource': settings.MCP_RESOURCE_URL,
            },
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()['error'], 'invalid_grant')
        self.assertTrue(
            all(
                token.revoked is not None
                for token in get_refresh_token_model().objects.filter(token_family=family)
            )
        )

    def test_metadata_is_exact_and_dcr_is_disabled_by_default(self):
        protected = self.client.get('/.well-known/oauth-protected-resource/mcp')
        authorization = self.client.get('/.well-known/oauth-authorization-server')

        self.assertEqual(protected.status_code, 200)
        self.assertEqual(
            protected.json(),
            {
                'resource': settings.MCP_RESOURCE_URL,
                'authorization_servers': [settings.MCP_OAUTH_ISSUER],
                'scopes_supported': ['read', 'write'],
                'bearer_methods_supported': ['header'],
                'resource_name': 'Unconscious Network MCP',
            },
        )
        metadata = authorization.json()
        self.assertEqual(metadata['issuer'], settings.MCP_OAUTH_ISSUER)
        self.assertEqual(metadata['response_types_supported'], ['code'])
        self.assertEqual(
            metadata['grant_types_supported'],
            ['authorization_code', 'refresh_token'],
        )
        self.assertEqual(metadata['code_challenge_methods_supported'], ['S256'])
        self.assertEqual(metadata['token_endpoint_auth_methods_supported'], ['none'])
        self.assertTrue(metadata['client_id_metadata_document_supported'])
        self.assertNotIn('registration_endpoint', metadata)
        self.assertEqual(self.client.post('/o/register/', data={}).status_code, 404)


class OAuthCredentialSafetyTests(TestCase):
    def test_log_filter_redacts_bearer_codes_verifiers_and_tokens(self):
        record = logging.LogRecord(
            name='oauth-test',
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg=(
                'Authorization: Bearer access-secret '
                'code=code-secret&code_verifier=verifier-secret&refresh_token=refresh-secret '
                '{"registration_access_token":"registration-secret"}'
            ),
            args=(),
            exc_info=None,
        )

        accepted = OAuthCredentialRedactionFilter().filter(record)
        rendered = record.getMessage()

        self.assertTrue(accepted)
        for secret in (
            'access-secret',
            'code-secret',
            'verifier-secret',
            'refresh-secret',
            'registration-secret',
        ):
            self.assertNotIn(secret, rendered)
        self.assertIn('[REDACTED]', rendered)


class CIMDCompatibilityTests(TestCase):
    def test_plural_public_auth_method_is_safely_normalized(self):
        metadata = {
            'client_id': 'https://chatgpt.com/.well-known/oauth-client',
            'redirect_uris': ['https://chatgpt.com/connector/oauth/callback'],
            'token_endpoint_auth_methods_supported': ['client_secret_basic', 'none'],
        }
        with patch.object(SafeMetadataFetcher, 'fetch', return_value=(metadata, 300)):
            normalized, max_age = PublicClientMetadataFetcher().fetch(metadata['client_id'])

        self.assertEqual(normalized['token_endpoint_auth_method'], 'none')
        self.assertEqual(max_age, 300)

    def test_cimd_without_public_auth_is_rejected(self):
        metadata = {'token_endpoint_auth_methods_supported': ['client_secret_basic']}
        with patch.object(SafeMetadataFetcher, 'fetch', return_value=(metadata, 300)):
            with self.assertRaises(CIMDError):
                PublicClientMetadataFetcher().fetch(
                    'https://chatgpt.com/.well-known/oauth-client'
                )
