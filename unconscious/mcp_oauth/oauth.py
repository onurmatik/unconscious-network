from __future__ import annotations

from datetime import timedelta
from urllib.parse import urlsplit

from django.conf import settings
from django.utils import timezone
from oauth2_provider.models import AbstractApplication, Grant, get_refresh_token_model
from oauth2_provider.oauth2_validators import OAuth2Validator
from oauth2_provider.settings import oauth2_settings
from oauthlib.oauth2.rfc6749 import errors


class InvalidTargetError(errors.CustomOAuth2Error):
    @property
    def headers(self):
        return {
            'Content-Type': 'application/json',
            'Cache-Control': 'no-store',
            'Pragma': 'no-cache',
        }


def validate_exact_resource(request_uri, audiences) -> bool:
    """DOT resource-server hook: accept only this deployment's canonical MCP resource."""
    return request_uri == settings.MCP_RESOURCE_URL and list(audiences or []) == [
        settings.MCP_RESOURCE_URL
    ]


class StrictOAuth2Validator(OAuth2Validator):
    """OAuth 2.1 policy for public, PKCE-bound, resource-specific clients."""

    @staticmethod
    def _registered_redirect_uris(client) -> tuple[str, ...]:
        return tuple(client.redirect_uris.split()) if client and client.redirect_uris else ()

    @staticmethod
    def _invalid_target(request, description: str):
        raise InvalidTargetError(
            error='invalid_target',
            description=description,
            request=request,
        )

    @staticmethod
    def _redirect_scheme_allowed(redirect_uri: str) -> bool:
        parsed = urlsplit(redirect_uri)
        if parsed.scheme == 'https':
            return True
        return bool(
            settings.DEBUG
            and settings.MCP_ALLOW_INSECURE_LOOPBACK_REDIRECTS
            and parsed.scheme == 'http'
            and parsed.hostname in {'127.0.0.1', '::1', 'localhost'}
            and redirect_uri in settings.MCP_DEBUG_LOOPBACK_REDIRECT_URIS
        )

    def validate_client_id(self, client_id, request, *args, **kwargs):
        if not super().validate_client_id(client_id, request, *args, **kwargs):
            return False
        return (
            request.client.client_type == AbstractApplication.CLIENT_PUBLIC
            and request.client.authorization_grant_type
            == AbstractApplication.GRANT_AUTHORIZATION_CODE
        )

    def validate_grant_type(self, client_id, grant_type, client, request, *args, **kwargs):
        if grant_type not in {'authorization_code', 'refresh_token'}:
            return False
        return super().validate_grant_type(
            client_id,
            grant_type,
            client,
            request,
            *args,
            **kwargs,
        )

    def validate_response_type(self, client_id, response_type, client, request, *args, **kwargs):
        if response_type != 'code':
            return False
        return super().validate_response_type(
            client_id,
            response_type,
            client,
            request,
            *args,
            **kwargs,
        )

    def authenticate_client(self, request, *args, **kwargs):
        # This authorization server intentionally supports public clients only.
        return False

    def client_authentication_required(self, request, *args, **kwargs):
        return False

    def authenticate_client_id(self, client_id, request, *args, **kwargs):
        application = self._load_application(client_id, request)
        return bool(
            application
            and application.client_type == AbstractApplication.CLIENT_PUBLIC
            and application.authorization_grant_type
            == AbstractApplication.GRANT_AUTHORIZATION_CODE
        )

    def validate_redirect_uri(self, client_id, redirect_uri, request, *args, **kwargs):
        # DOT 3.4 permits a registered query to be a subset. MCP requires exact matching.
        return bool(
            self._redirect_scheme_allowed(redirect_uri)
            and redirect_uri in self._registered_redirect_uris(request.client)
        )

    def confirm_redirect_uri(self, client_id, code, redirect_uri, client, *args, **kwargs):
        try:
            grant = Grant.objects.get(code=code, application=client)
        except Grant.DoesNotExist:
            return False
        return bool(
            self._redirect_scheme_allowed(redirect_uri)
            and redirect_uri == grant.redirect_uri
        )

    def _validate_resource_uris(self, request, resources):
        super()._validate_resource_uris(request, resources)
        if list(resources or []) != [settings.MCP_RESOURCE_URL]:
            self._invalid_target(
                request,
                'The request must contain exactly the canonical MCP resource.',
            )

    def save_authorization_code(self, client_id, code, request, *args, **kwargs):
        self._validate_resource_uris(request, getattr(request, 'resource', []))
        return super().save_authorization_code(client_id, code, request, *args, **kwargs)

    def _check_and_set_request_resource(self, request):
        if request.grant_type in {'authorization_code', 'refresh_token'}:
            body_resources = [
                value
                for key, value in (getattr(request, 'decoded_body', None) or [])
                if key == 'resource'
            ]
            if body_resources != [settings.MCP_RESOURCE_URL]:
                self._invalid_target(
                    request,
                    'The token request must contain exactly the canonical MCP resource.',
                )
        super()._check_and_set_request_resource(request)
        self._validate_resource_uris(request, getattr(request, 'resource', []))

    def validate_refresh_token(self, refresh_token, client, request, *args, **kwargs):
        if not super().validate_refresh_token(refresh_token, client, request, *args, **kwargs):
            return False

        token = request.refresh_token_instance
        lifetime = oauth2_settings.REFRESH_TOKEN_EXPIRE_SECONDS
        if lifetime is not None:
            family = get_refresh_token_model().objects.filter(pk=token.pk)
            if token.token_family:
                family = get_refresh_token_model().objects.filter(
                    token_family=token.token_family
                )
            family_created = family.order_by('created').values_list('created', flat=True).first()
            if family_created and family_created <= timezone.now() - timedelta(seconds=lifetime):
                for related_token in family:
                    related_token.revoke()
                return False
        if list(token.resource or []) != [settings.MCP_RESOURCE_URL]:
            token.revoke()
            return False
        return True
