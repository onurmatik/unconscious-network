from __future__ import annotations

import hashlib
import json
from urllib.parse import quote

from django.conf import settings
from django.http import JsonResponse
from oauth2_provider.exceptions import OAuthToolkitError
from oauth2_provider.models import get_access_token_model, get_application_model
from oauth2_provider.views import (
    AuthorizationView,
    DynamicClientRegistrationManagementView,
    DynamicClientRegistrationView,
    OAuthProtectedResourceMetadataView,
    OAuthServerMetadataView,
)
from oauthlib.oauth2.rfc6749.errors import CustomOAuth2Error


def _invalid_target(credentials, description):
    return OAuthToolkitError(
        error=CustomOAuth2Error(
            error='invalid_target',
            description=description,
            state=credentials.get('state'),
        ),
        redirect_uri=credentials.get('redirect_uri'),
    )


class StrictAuthorizationView(AuthorizationView):
    def post(self, request, *args, **kwargs):
        if request.POST.getlist('resource') != [settings.MCP_RESOURCE_URL]:
            credentials = {
                'redirect_uri': request.POST.get('redirect_uri'),
                'state': request.POST.get('state'),
            }
            application = get_application_model().objects.filter(
                client_id=request.POST.get('client_id')
            ).first()
            return self.error_response(
                _invalid_target(
                    credentials,
                    'The authorization request must contain exactly the canonical MCP resource.',
                ),
                application,
            )
        return super().post(request, *args, **kwargs)

    def validate_authorization_request(self, request):
        scopes, credentials = super().validate_authorization_request(request)
        if request.GET.getlist('resource') != [settings.MCP_RESOURCE_URL]:
            raise _invalid_target(
                credentials,
                'The authorization request must contain exactly the canonical MCP resource.',
            )
        return scopes, credentials

    def form_valid(self, form):
        resources = (form.cleaned_data.get('resource') or '').split()
        if resources != [settings.MCP_RESOURCE_URL]:
            application = get_application_model().objects.get(
                client_id=form.cleaned_data['client_id']
            )
            credentials = {
                'redirect_uri': form.cleaned_data.get('redirect_uri'),
                'state': form.cleaned_data.get('state'),
            }
            return self.error_response(
                _invalid_target(
                    credentials,
                    'The approved resource must equal the canonical MCP resource.',
                ),
                application,
            )
        return super().form_valid(form)


class MCPProtectedResourceMetadataView(OAuthProtectedResourceMetadataView):
    def get_resource(self, request):
        return settings.MCP_RESOURCE_URL

    def get_authorization_servers(self, request):
        return [settings.MCP_OAUTH_ISSUER]

    def get_scopes_supported(self):
        return ['read', 'write']

    def get_bearer_methods_supported(self):
        return ['header']


class MCPAuthorizationServerMetadataView(OAuthServerMetadataView):
    """The parent view uses fixed settings and registered routes for every URL."""


def _dcr_metadata_error(description):
    return JsonResponse(
        {'error': 'invalid_client_metadata', 'error_description': description},
        status=400,
    )


def _validate_public_dcr_request(request):
    try:
        data = json.loads(request.body)
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None

    if data.get('token_endpoint_auth_method') != 'none':
        return _dcr_metadata_error('token_endpoint_auth_method must be "none"')

    grant_types = data.get('grant_types', ['authorization_code'])
    if (
        not isinstance(grant_types, list)
        or 'authorization_code' not in grant_types
        or any(item not in {'authorization_code', 'refresh_token'} for item in grant_types)
    ):
        return _dcr_metadata_error(
            'grant_types may contain only authorization_code and refresh_token'
        )

    response_types = data.get('response_types', ['code'])
    if response_types != ['code']:
        return _dcr_metadata_error('response_types must contain only "code"')

    redirect_uris = data.get('redirect_uris')
    if (
        not isinstance(redirect_uris, list)
        or not redirect_uris
        or not all(isinstance(uri, str) for uri in redirect_uris)
        or len(set(redirect_uris)) != len(redirect_uris)
    ):
        return _dcr_metadata_error('redirect_uris must be a non-empty array of unique strings')
    return None


def _redact_registration_token(response):
    if response.status_code not in {200, 201}:
        return response
    try:
        data = json.loads(response.content)
        raw_token = data.get('registration_access_token')
    except (json.JSONDecodeError, AttributeError, TypeError):
        return response
    if raw_token:
        checksum = hashlib.sha256(raw_token.encode('utf-8')).hexdigest()
        get_access_token_model().objects.filter(token_checksum=checksum).update(token='')
    client_id = data.get('client_id')
    if client_id and data.get('registration_client_uri'):
        data['registration_client_uri'] = (
            f'{settings.MCP_OAUTH_ISSUER}/o/register/{quote(client_id, safe="")}/'
        )
        response.content = json.dumps(data).encode('utf-8')
        response['Content-Length'] = str(len(response.content))
    return response


class PublicDynamicClientRegistrationView(DynamicClientRegistrationView):
    def post(self, request, *args, **kwargs):
        if error := _validate_public_dcr_request(request):
            return error
        return _redact_registration_token(super().post(request, *args, **kwargs))


class PublicDynamicClientRegistrationManagementView(
    DynamicClientRegistrationManagementView
):
    def put(self, request, *args, **kwargs):
        if error := _validate_public_dcr_request(request):
            return error
        return _redact_registration_token(super().put(request, *args, **kwargs))
