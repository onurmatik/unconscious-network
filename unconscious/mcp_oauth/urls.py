from django.conf import settings
from django.urls import path
from oauth2_provider.views import RevokeTokenView, TokenView

from .views import (
    MCPAuthorizationServerMetadataView,
    MCPProtectedResourceMetadataView,
    PublicDynamicClientRegistrationManagementView,
    PublicDynamicClientRegistrationView,
    StrictAuthorizationView,
)


app_name = 'oauth2_provider'

urlpatterns = [
    path(
        '.well-known/oauth-authorization-server',
        MCPAuthorizationServerMetadataView.as_view(),
        name='oauth-server-metadata',
    ),
    path(
        '.well-known/oauth-protected-resource/mcp',
        MCPProtectedResourceMetadataView.as_view(),
        name='oauth-resource-metadata',
    ),
    path('o/authorize/', StrictAuthorizationView.as_view(), name='authorize'),
    path('o/token/', TokenView.as_view(), name='token'),
    path('o/revoke_token/', RevokeTokenView.as_view(), name='revoke-token'),
]

if settings.MCP_DCR_ENABLED:
    urlpatterns += [
        path(
            'o/register/',
            PublicDynamicClientRegistrationView.as_view(),
            name='dcr-register',
        ),
        path(
            'o/register/<str:client_id>/',
            PublicDynamicClientRegistrationManagementView.as_view(),
            name='dcr-register-management',
        ),
    ]

