from unittest.mock import Mock, patch

import requests
from django.http import HttpResponse
from django.test import RequestFactory, SimpleTestCase, override_settings

from .middleware import SiteHitsBotMiddleware, _send_bot_event


@override_settings(SITEHITS_BOT_TRACKING_ENABLED=True)
class SiteHitsBotMiddlewareTests(SimpleTestCase):
    def setUp(self):
        self.request_factory = RequestFactory()

    def run_middleware(self, path, *, method="get", content_type="text/html"):
        request = getattr(self.request_factory, method)(
            path,
            HTTP_USER_AGENT="ExampleBot/1.0",
        )
        get_response = Mock(
            return_value=HttpResponse("ok", content_type=content_type, status=201)
        )
        middleware = SiteHitsBotMiddleware(get_response)

        with patch("unconscious.middleware._schedule_bot_event") as schedule:
            response = middleware(request)

        return response, get_response, schedule

    def test_schedules_document_after_response_is_known(self):
        response, get_response, schedule = self.run_middleware("/maps/example/?source=crawler")

        get_response.assert_called_once()
        schedule.assert_called_once()
        event, request_path = schedule.call_args.args
        self.assertIsInstance(response, HttpResponse)
        self.assertEqual(request_path, "/maps/example/")
        self.assertEqual(event["url"], "http://testserver/maps/example/?source=crawler")
        self.assertEqual(event["user_agent"], "ExampleBot/1.0")
        self.assertEqual(event["status_code"], 201)
        self.assertIn("T", event["timestamp"])

    def test_excludes_apis_framework_internals_and_static_assets(self):
        for path in (
            "/accounts/login/",
            "/accounts/signup/",
            "/accounts/magic-link/?sesame=example",
            "/accounts/profile/handle/",
            "/o/authorize/?code=example",
            "/maps/example/?token=example",
            "/maps/example/?next=%2Faccounts%2Fmagic-link%2F%3Fsesame%3Dexample",
            "/api/maps/",
            "/admin/login/",
            "/static/maps/graph.js",
            "/media/avatar.png",
            "/favicon.ico",
            "/data.json",
        ):
            with self.subTest(path=path):
                _, _, schedule = self.run_middleware(path)
                schedule.assert_not_called()

    @override_settings(ADMIN_URL="un-admin/")
    def test_excludes_configured_admin_path(self):
        _, _, schedule = self.run_middleware("/un-admin/login/")

        schedule.assert_not_called()

    def test_keeps_crawler_documents_trackable(self):
        for path, content_type in (
            ("/robots.txt", "application/octet-stream"),
            ("/llms.txt", "application/octet-stream"),
            ("/llms-full.txt", "application/octet-stream"),
            ("/sitemap.xml", "application/octet-stream"),
            ("/news-sitemap.xml", "application/octet-stream"),
            ("/guide.md", "application/octet-stream"),
            ("/guide.markdown", "application/octet-stream"),
        ):
            with self.subTest(path=path):
                _, _, schedule = self.run_middleware(path, content_type=content_type)
                schedule.assert_called_once()

    def test_excludes_non_document_responses_and_non_read_methods(self):
        _, _, schedule = self.run_middleware("/download", content_type="application/octet-stream")
        schedule.assert_not_called()

        _, _, schedule = self.run_middleware("/maps/example/", method="post")
        schedule.assert_not_called()


@override_settings(
    SITEHITS_BOT_EVENTS_URL="https://sitehits.io/api/bot-events",
    SITEHITS_BOT_KEY="shb_test_secret",
)
class SiteHitsBotSenderTests(SimpleTestCase):
    def setUp(self):
        self.event = {
            "url": "https://unconscious.network/maps/example/?secret=query",
            "user_agent": "SecretCrawler/1.0",
            "status_code": 200,
            "timestamp": "2026-07-17T12:00:00+00:00",
        }

    @patch("unconscious.middleware.requests.post")
    def test_posts_required_headers_and_treats_accepted_false_as_healthy(self, post):
        post.return_value = Mock(status_code=202)
        post.return_value.json.return_value = {"accepted": False}

        with self.assertNoLogs("unconscious.middleware", level="WARNING"):
            _send_bot_event(self.event, "/maps/example/")

        post.assert_called_once_with(
            "https://sitehits.io/api/bot-events",
            headers={
                "Authorization": "Bearer shb_test_secret",
                "Content-Type": "application/json",
            },
            json=self.event,
            timeout=(2, 4),
        )
        post.return_value.json.assert_not_called()

    @patch("unconscious.middleware.requests.post")
    def test_logs_non_2xx_without_sensitive_request_data(self, post):
        response = Mock(status_code=503)
        response.json.return_value = {
            "error": (
                "failed for https://unconscious.network/maps/example/?secret=query "
                "using SecretCrawler/1.0 and shb_test_secret"
            )
        }
        response.text = ""
        post.return_value = response

        with self.assertLogs("unconscious.middleware", level="WARNING") as logs:
            _send_bot_event(self.event, "/maps/example/")

        log_output = " ".join(logs.output)
        self.assertIn("status=503 path=/maps/example/", log_output)
        self.assertIn("error=failed for [redacted] using [redacted] and [redacted]", log_output)
        self.assertNotIn("shb_test_secret", log_output)
        self.assertNotIn("https://unconscious.network", log_output)
        self.assertNotIn("SecretCrawler/1.0", log_output)

    @patch("unconscious.middleware.requests.post")
    def test_logs_network_failure_without_exception_details(self, post):
        post.side_effect = requests.ConnectionError(
            "could not connect to https://sitehits.io/api/bot-events"
        )

        with self.assertLogs("unconscious.middleware", level="WARNING") as logs:
            _send_bot_event(self.event, "/maps/example/")

        log_output = " ".join(logs.output)
        self.assertIn(
            "status=network_error path=/maps/example/ error=ConnectionError",
            log_output,
        )
        self.assertNotIn("https://sitehits.io", log_output)
        self.assertNotIn("SecretCrawler/1.0", log_output)
