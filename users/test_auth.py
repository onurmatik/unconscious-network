from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Barrier
from unittest.mock import patch
from urllib.parse import urlsplit

import requests
from allauth.account.models import EmailAddress
from django.conf import settings
from django.contrib.auth.models import User
from django.core import mail
from django.db import connections
from django.test import Client, TestCase, TransactionTestCase, override_settings, skipUnlessDBFeature
from django.urls import reverse
from django.utils import timezone

from .magic_links import issue_link, redeem_link, retry_after, token_hash
from .models import MagicLink, MagicLinkThrottle, UserProfile


def emailed_url():
    return urlsplit(next(line for line in mail.outbox[-1].body.splitlines() if "magic-link" in line))


@override_settings(
    EMAIL_BACKEND="django.core.mail.backends.locmem.EmailBackend",
    TURNSTILE_REQUIRED=False,
)
class PasswordlessAuthTests(TestCase):
    def test_login_and_signup_share_magic_link_auth_and_keep_distinct_defaults(self):
        login_response = self.client.get(reverse("login"))
        signup_response = self.client.get(reverse("users:signup"))

        self.assertContains(login_response, "Send magic link")
        self.assertNotContains(login_response, "Google")
        self.assertNotContains(login_response, 'name="password"')
        self.assertContains(login_response, '<body class="flex min-h-screen flex-col antialiased">')
        self.assertContains(login_response, '<main class="flex-1">')
        self.assertEqual(login_response.context["next"], reverse("maps:index"))
        self.assertContains(signup_response, "Create your account")
        self.assertEqual(signup_response.context["next"], reverse("maps:new"))

    def test_only_confirmation_creates_verified_passwordless_user_then_requires_handle(self):
        sent = self.client.post(reverse("login"), {"email": "Owner@Example.com"})

        self.assertEqual(sent.status_code, 200)
        self.assertContains(sent, "Check your inbox")
        self.assertEqual(len(mail.outbox), 1)
        message = mail.outbox[0]
        self.assertEqual(message.subject, "Your Unconscious Network sign-in link")
        self.assertEqual(len(message.alternatives), 1)
        self.assertEqual(message.alternatives[0].mimetype, "text/html")
        self.assertIn("Sign in to Unconscious Network", message.alternatives[0].content)
        self.assertIn("http://testserver/static/maps/favicon.svg", message.alternatives[0].content)

        parsed = emailed_url()
        self.assertEqual(parsed.query, "")
        self.assertEqual(parsed.path, reverse("users:magic_login"))
        self.assertEqual(MagicLink.objects.get().token_hash, token_hash(parsed.fragment))
        self.assertIn("#" + parsed.fragment, message.alternatives[0].content)
        landing = self.client.get(parsed.path)
        self.assertContains(landing, "Confirm sign-in")
        self.assertNotContains(landing, "sitehits.io")
        self.assertEqual(landing["Referrer-Policy"], "same-origin")
        self.assertIn("no-store", landing["Cache-Control"])
        self.assertIn("default-src 'none'", landing["Content-Security-Policy"])
        self.assertEqual(self.client.head(parsed.path).status_code, 200)
        self.assertFalse(User.objects.exists())
        self.assertFalse(UserProfile.objects.exists())
        self.assertFalse(EmailAddress.objects.exists())

        logged_in = self.client.post(parsed.path, {"token": parsed.fragment})
        user = User.objects.get(email="owner@example.com")
        self.assertTrue(user.username.startswith("user-"))
        self.assertNotIn("owner", user.username)
        self.assertFalse(user.has_usable_password())
        address = EmailAddress.objects.get(user=user)
        self.assertTrue(address.primary)
        self.assertTrue(address.verified)
        self.assertIsNotNone(user.last_login)
        self.assertFalse(MagicLink.objects.exists())
        replay = Client().post(parsed.path, {"token": parsed.fragment})
        self.assertIn("auth_error=invalid-link", replay.url)

        self.assertEqual(logged_in.status_code, 302)
        self.assertTrue(logged_in.url.startswith(reverse("users:handle_setup")))
        session_cookie = logged_in.cookies[settings.SESSION_COOKIE_NAME]
        self.assertEqual(int(session_cookie["max-age"]), 10 * 365 * 24 * 60 * 60)

        setup = self.client.get(logged_in.url)
        self.assertContains(setup, "Choose your handle")
        completed = self.client.post(
            reverse("users:handle_setup"),
            {"handle": "Dream-Mapper", "next": reverse("maps:index")},
        )

        self.assertRedirects(completed, reverse("maps:index"))
        user.profile.refresh_from_db()
        self.assertEqual(user.profile.handle, "dream-mapper")

    def test_magic_link_reuses_existing_email_case_insensitively(self):
        user = User.objects.create_user(
            username="legacy-owner",
            email="Owner@Example.com",
            password="legacy-password",
        )
        user.profile.handle = "legacy-owner"
        user.profile.save(update_fields=["handle", "updated_at"])
        original_email = user.email

        response = self.client.post(reverse("login"), {"email": "owner@example.com"})

        self.assertEqual(response.status_code, 200)
        user.refresh_from_db()
        self.assertEqual(user.email, original_email)
        self.assertFalse(EmailAddress.objects.exists())
        self.assertIsNone(user.last_login)
        url = emailed_url()
        self.client.post(url.path, {"token": url.fragment})
        self.assertEqual(User.objects.filter(email__iexact="owner@example.com").count(), 1)
        user.refresh_from_db()
        self.assertTrue(user.has_usable_password())
        self.assertTrue(EmailAddress.objects.get(user=user).verified)
        self.assertEqual(int(self.client.session["_auth_user_id"]), user.pk)
        self.assertEqual(user.profile.handle, "legacy-owner")

    def test_duplicate_normalized_email_is_rejected_without_sending(self):
        User.objects.create_user(username="first", email="same@example.com")
        User.objects.create_user(username="second", email="SAME@example.com")

        response = self.client.post(reverse("login"), {"email": "same@example.com"})

        self.assertEqual(response.status_code, 503)
        self.assertContains(response, "could not send the link", status_code=503)
        self.assertEqual(len(mail.outbox), 0)

    def test_unsafe_next_is_replaced_with_local_default(self):
        response = self.client.get(reverse("login"), {"next": "https://evil.example/steal"})

        self.assertEqual(response.context["next"], reverse("maps:index"))

    def test_invalid_magic_link_returns_to_auth_with_error(self):
        response = self.client.get(reverse("users:magic_login") + "?sesame=old", follow=True)

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "invalid or has expired")
        self.assertNotContains(response, "sesame=")
        self.assertNotContains(response, "sitehits.io")

    def test_expired_replaced_or_wrong_link_does_not_create_user(self):
        email = "pending@example.com"
        first = issue_link(email, "/")
        latest = issue_link(email, "/")
        path = reverse("users:magic_login")
        for token in ("", "x" * 43, first):
            response = self.client.post(path, {"token": token})
            self.assertIn("auth_error=invalid-link", response.url)
        self.assertEqual(MagicLink.objects.count(), 1)
        MagicLink.objects.update(expires_at=timezone.now())
        self.assertIn("auth_error=invalid-link", self.client.post(path, {"token": latest}).url)
        self.assertFalse(User.objects.exists())
        self.assertFalse(MagicLink.objects.exists())

    def test_signup_requires_csrf_and_uses_stored_destination(self):
        self.client.post(reverse("users:signup"), {"email": "new@example.com"})
        link = emailed_url()
        self.assertEqual(MagicLink.objects.get().destination, reverse("maps:new"))
        browser = Client(enforce_csrf_checks=True)
        browser.get(link.path)
        form = {"token": link.fragment, "next": "https://outside.invalid/"}
        self.assertEqual(browser.post(link.path, form).status_code, 403)
        self.assertFalse(User.objects.exists())
        form["csrfmiddlewaretoken"] = browser.cookies["csrftoken"].value
        response = browser.post(link.path, form)
        self.assertNotIn("outside.invalid", response.url)
        self.assertEqual(browser.get(response.url).context["next"], reverse("maps:new"))

    def test_inactive_and_reassigned_accounts_do_not_sign_in(self):
        user = User.objects.create_user(username="other", email="test@example.com")
        path = reverse("users:magic_login")
        for change in ({"is_active": False}, {"email": "changed@example.com"}):
            token = issue_link("test@example.com", "/")
            User.objects.filter(pk=user.pk).update(**change)
            self.assertIn("auth_error=invalid-link", self.client.post(path, {"token": token}).url)
            User.objects.filter(pk=user.pk).update(is_active=True)
        self.assertEqual(User.objects.count(), 1)
        self.assertFalse(EmailAddress.objects.exists())
        self.assertNotIn("_auth_user_id", self.client.session)

    @patch("users.auth.EmailMultiAlternatives.send", side_effect=OSError("private"))
    def test_delivery_failure_leaves_no_user_or_token(self, send):
        with self.assertLogs("users.auth", level="ERROR") as logs:
            response = self.client.post(reverse("login"), {"email": "a@example.com"})
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("private", str(logs.output))
        self.assertFalse(MagicLink.objects.exists())
        self.assertFalse(User.objects.exists())

    def test_email_limits_are_shared_across_routes_and_ips(self):
        now = timezone.now()
        for index, (seconds, status) in enumerate(
            [(0, 200), (1, 429), (60, 200), (120, 200), (3599, 429), (3600, 200)]
        ):
            with patch("users.magic_links.timezone.now", return_value=now + timedelta(seconds=seconds)):
                response = self.client.post(
                    reverse("users:signup" if index % 2 else "login"),
                    {"email": "Owner@example.com" if index % 2 else "owner@example.com"},
                    REMOTE_ADDR=f"192.0.2.{index}",
                )
            self.assertEqual(response.status_code, status)
            if status == 429:
                self.assertGreater(int(response["Retry-After"]), 0)
        self.assertEqual(len(mail.outbox), 4)
        self.assertFalse(User.objects.exists())
        self.assertNotIn("owner", str(list(MagicLinkThrottle.objects.values())))

    def test_ip_limit_ignores_untrusted_forwarded_headers(self):
        for index in range(11):
            response = self.client.post(
                reverse("users:signup" if index % 2 else "login"),
                {"email": f"person{index}@example.com"},
                REMOTE_ADDR="192.0.2.99",
                HTTP_X_REAL_IP=f"192.0.2.{index}",
                HTTP_X_FORWARDED_FOR=f"192.0.2.{index}",
            )
            self.assertEqual(response.status_code, 200 if index < 10 else 429)
        self.assertEqual(len(mail.outbox), 10)
        self.assertGreater(int(response["Retry-After"]), 0)

    def test_expired_pending_rows_are_cleaned_up_without_removing_accounts(self):
        existing = User.objects.create_user("old", email="old@example.com")
        issue_link(existing.email, "/")
        retry_after("ip", "192.0.2.1", limit=1, window=600)
        future = timezone.now() + timedelta(minutes=11)
        with patch("users.magic_links.timezone.now", return_value=future):
            issue_link("other@example.com", "/")
            retry_after("ip", "192.0.2.2", limit=1, window=600)
        self.assertEqual(MagicLink.objects.get().email, "other@example.com")
        self.assertEqual(MagicLinkThrottle.objects.count(), 1)
        self.assertTrue(User.objects.filter(pk=existing.pk).exists())

    def test_google_auth_routes_are_not_available(self):
        self.assertEqual(self.client.get("/accounts/google/start/").status_code, 404)
        self.assertEqual(
            self.client.get("/accounts/google/login/callback/").status_code,
            404,
        )

    def test_passwordless_user_cannot_bypass_handle_setup(self):
        user = User.objects.create(username="user-pending", email="pending@example.com")
        user.set_unusable_password()
        user.save(update_fields=["password"])
        self.client.force_login(user)

        response = self.client.get(reverse("maps:new"))

        self.assertEqual(response.status_code, 302)
        self.assertTrue(response.url.startswith(reverse("users:handle_setup")))

    def test_handle_validation_and_uniqueness(self):
        taken = User.objects.create_user(username="taken-user")
        taken.profile.handle = "taken-name"
        taken.profile.save(update_fields=["handle", "updated_at"])
        pending = User.objects.create(username="user-pending")
        pending.set_unusable_password()
        pending.save(update_fields=["password"])
        self.client.force_login(pending)

        invalid = self.client.post(
            reverse("users:handle_setup"),
            {"handle": "-invalid", "next": reverse("maps:index")},
        )
        duplicate = self.client.post(
            reverse("users:handle_setup"),
            {"handle": "TAKEN-NAME", "next": reverse("maps:index")},
        )

        self.assertEqual(invalid.status_code, 400)
        self.assertContains(invalid, "Start and end", status_code=400)
        self.assertEqual(duplicate.status_code, 400)
        self.assertContains(duplicate, "already taken", status_code=400)


@override_settings(
    EMAIL_BACKEND="django.core.mail.backends.locmem.EmailBackend",
    TURNSTILE_REQUIRED=True,
    TURNSTILE_SITEKEY="public-key",
    TURNSTILE_SECRETKEY="private-key",
)
class TurnstileTests(TestCase):
    form = {"email": "test@example.com", "cf-turnstile-response": "challenge"}
    valid = {"success": True, "hostname": "testserver", "action": "magic_link"}

    @patch("users.magic_links.requests.post")
    def test_both_forms_require_the_widget_and_server_verification(self, verify):
        for route in ("login", "users:signup"):
            url = reverse(route)
            response = self.client.get(url)
            self.assertContains(response, 'data-sitekey="public-key"')
            self.assertContains(response, 'data-action="magic_link"')
            self.assertNotContains(response, "private-key")
            self.assertNotContains(response, "sitehits.io")
            for challenge in ("", "x" * 2049):
                response = self.client.post(url, {**self.form, "cf-turnstile-response": challenge})
                self.assertEqual(response.status_code, 400)
        verify.assert_not_called()
        self.assertEqual(mail.outbox, [])
        self.assertFalse(MagicLink.objects.exists())

    @patch("users.magic_links.requests.post")
    def test_matching_challenge_uses_nginx_real_ip_and_sends_once(self, verify):
        verify.return_value.status_code = 200
        verify.return_value.json.return_value = self.valid
        response = self.client.post(
            reverse("login"), self.form, REMOTE_ADDR="", HTTP_X_REAL_IP="192.0.2.23",
            HTTP_X_FORWARDED_FOR="192.0.2.1",
        )
        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, "challenges.cloudflare.com")
        verify.assert_called_once_with(
            "https://challenges.cloudflare.com/turnstile/v0/siteverify",
            data={"secret": "private-key", "response": "challenge", "remoteip": "192.0.2.23"},
            timeout=(2, 4), allow_redirects=False,
        )
        self.assertEqual(len(mail.outbox), 1)
        self.assertFalse(User.objects.exists())

    @patch("users.magic_links.requests.post")
    def test_rejects_wrong_hostname_action_timeout_or_malformed_response(self, verify):
        verify.return_value.status_code = 200
        for result in ({"success": False}, {"action": "other"}, {"hostname": "other.example"}):
            verify.return_value.json.return_value = {**self.valid, **result}
            self.assertEqual(self.client.post(reverse("login"), self.form).status_code, 400)
        verify.return_value.json.side_effect = ValueError()
        self.assertEqual(self.client.post(reverse("login"), self.form).status_code, 503)
        verify.side_effect = requests.Timeout()
        self.assertEqual(self.client.post(reverse("users:signup"), self.form).status_code, 503)
        self.assertFalse(MagicLink.objects.exists())
        self.assertFalse(User.objects.exists())
        self.assertEqual(mail.outbox, [])

    @override_settings(TURNSTILE_SECRETKEY="")
    def test_missing_secret_fails_closed(self):
        self.assertEqual(self.client.post(reverse("login"), self.form).status_code, 503)
        self.assertEqual(mail.outbox, [])


@skipUnlessDBFeature("has_select_for_update")
class MagicLinkConcurrencyTests(TransactionTestCase):
    def run_together(self, action):
        barrier = Barrier(2)

        def run():
            try:
                barrier.wait(timeout=5)
                return action()
            finally:
                connections.close_all()

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(run) for _ in range(2)]
            return [future.result(timeout=10) for future in futures]

    def test_one_account_and_session_authorization_per_link(self):
        token = issue_link("new@example.com", "/")
        results = self.run_together(lambda: redeem_link(token))
        self.assertEqual(sum(bool(result) for result in results), 1)
        self.assertEqual(User.objects.count(), 1)
        self.assertEqual(EmailAddress.objects.filter(verified=True).count(), 1)

    def test_concurrent_requests_share_the_same_cooldown(self):
        waits = self.run_together(
            lambda: retry_after("email", "new@example.com", limit=3, window=3600, cooldown=60)
        )
        self.assertEqual(waits.count(0), 1)
