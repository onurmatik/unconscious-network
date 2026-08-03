from urllib.parse import urlsplit

from allauth.account.models import EmailAddress
from django.conf import settings
from django.contrib.auth.models import User
from django.core import mail
from django.test import TestCase, override_settings
from django.urls import reverse


@override_settings(
    EMAIL_BACKEND="django.core.mail.backends.locmem.EmailBackend",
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

    def test_magic_link_creates_passwordless_user_then_requires_handle(self):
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

        user = User.objects.get(email="owner@example.com")
        self.assertTrue(user.username.startswith("user-"))
        self.assertNotIn("owner", user.username)
        self.assertFalse(user.has_usable_password())
        address = EmailAddress.objects.get(user=user)
        self.assertTrue(address.primary)
        self.assertFalse(address.verified)

        login_url = next(line for line in message.body.splitlines() if "magic-link" in line)
        parsed = urlsplit(login_url)
        logged_in = self.client.get(f"{parsed.path}?{parsed.query}")

        self.assertEqual(logged_in.status_code, 302)
        self.assertTrue(logged_in.url.startswith(reverse("users:handle_setup")))
        session_cookie = logged_in.cookies[settings.SESSION_COOKIE_NAME]
        self.assertEqual(int(session_cookie["max-age"]), 10 * 365 * 24 * 60 * 60)
        address.refresh_from_db()
        self.assertTrue(address.verified)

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

        response = self.client.post(reverse("login"), {"email": "owner@example.com"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(User.objects.filter(email__iexact="owner@example.com").count(), 1)
        user.refresh_from_db()
        self.assertTrue(user.has_usable_password())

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
        response = self.client.get(reverse("users:magic_login"), follow=True)

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "invalid or has expired")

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
