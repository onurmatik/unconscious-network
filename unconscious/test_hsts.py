import os
from runpy import run_path
from unittest.mock import patch

from django.http import HttpResponse
from django.middleware.security import SecurityMiddleware
from django.test import RequestFactory, SimpleTestCase

from . import settings as project_settings


class HSTSSettingsTests(SimpleTestCase):
    def response(self, *, scheme="https", **overrides):
        env = {
            "DEBUG": "false",
            "DJANGO_SECRET_KEY": "test-only",
            "DJANGO_EMAIL_BACKEND": "django.core.mail.backends.locmem.EmailBackend",
            **overrides,
        }
        with patch.dict(os.environ, env, clear=True), patch("dotenv.load_dotenv"):
            config = run_path(project_settings.__file__)

        security = {k: v for k, v in config.items() if k.startswith("SECURE_")}
        with self.settings(**security):
            request = RequestFactory().get("/", HTTP_X_FORWARDED_PROTO=scheme)
            return SecurityMiddleware(lambda request: HttpResponse())(request)

    def test_production_https_behind_proxy(self):
        response = self.response()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response["Strict-Transport-Security"],
            "max-age=31536000; includeSubDomains; preload",
        )

    def test_http_redirect_has_no_hsts_header(self):
        response = self.response(scheme="http")
        self.assertEqual(response.status_code, 301)
        self.assertNotIn("Strict-Transport-Security", response)

    def test_debug_and_disabled_hsts_send_no_header(self):
        for env in ({"DEBUG": "true"}, {"DJANGO_SECURE_HSTS_SECONDS": "0"}):
            with self.subTest(env=env):
                self.assertNotIn("Strict-Transport-Security", self.response(**env))

    def test_preload_requires_subdomains_and_at_least_one_year(self):
        for env, expected in (
            ({"DJANGO_SECURE_HSTS_SECONDS": "300"}, "max-age=300; includeSubDomains"),
            ({"DJANGO_SECURE_HSTS_INCLUDE_SUBDOMAINS": "false"}, "max-age=31536000"),
            ({"DJANGO_SECURE_HSTS_PRELOAD": "false"}, "max-age=31536000; includeSubDomains"),
        ):
            with self.subTest(env=env):
                self.assertEqual(self.response(**env)["Strict-Transport-Security"], expected)
