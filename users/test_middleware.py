from types import SimpleNamespace
from unittest.mock import Mock

from django.http import HttpResponse
from django.test import RequestFactory, SimpleTestCase, override_settings

from .middleware import UserHandleMiddleware


class UserHandleMiddlewareTests(SimpleTestCase):
    @override_settings(ADMIN_URL="un-admin/")
    def test_configured_admin_path_is_exempt_from_handle_setup(self):
        request = RequestFactory().get("/un-admin/")
        request.user = SimpleNamespace(
            is_authenticated=True,
            has_usable_password=lambda: False,
            profile=SimpleNamespace(handle=""),
        )
        get_response = Mock(return_value=HttpResponse("admin"))

        response = UserHandleMiddleware(get_response)(request)

        self.assertEqual(response.content, b"admin")
        get_response.assert_called_once_with(request)
