from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from allauth.account.models import EmailAddress
from django.contrib.auth.models import User
from django.core import mail
from django.test import RequestFactory, TestCase, override_settings
from django.urls import reverse

from .adapters import UnconsciousSocialAccountAdapter


@override_settings(
    EMAIL_BACKEND="django.core.mail.backends.locmem.EmailBackend",
    GOOGLE_OAUTH_CLIENT_ID="",
    GOOGLE_OAUTH_CLIENT_SECRET="",
)
class PasswordlessAuthTests(TestCase):
    def test_login_and_signup_share_passwordless_options_and_keep_distinct_defaults(self):
        login_response = self.client.get(reverse("login"))
        signup_response = self.client.get(reverse("users:signup"))

        self.assertContains(login_response, "Continue with Google")
        self.assertContains(login_response, "Send magic link")
        self.assertNotContains(login_response, 'name="password"')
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
        self.assertNotIn("evil.example", response.context["google_url"])

    def test_invalid_magic_link_returns_to_auth_with_error(self):
        response = self.client.get(reverse("users:magic_login"), follow=True)

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "invalid or has expired")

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

    def test_google_start_shows_branded_error_when_unconfigured(self):
        response = self.client.get(reverse("users:google_start"), {"next": reverse("maps:new")})

        self.assertEqual(response.status_code, 302)
        follow = self.client.get(response.url)
        self.assertContains(follow, "Google sign-in is not configured yet")
        self.assertEqual(follow.context["next"], reverse("maps:new"))

    @override_settings(
        GOOGLE_OAUTH_CLIENT_ID="client-id",
        GOOGLE_OAUTH_CLIENT_SECRET="client-secret",
        SOCIALACCOUNT_PROVIDERS={
            "google": {
                "APPS": [
                    {"client_id": "client-id", "secret": "client-secret", "key": ""}
                ],
                "SCOPE": ["profile", "email"],
                "AUTH_PARAMS": {"access_type": "online"},
                "OAUTH_PKCE_ENABLED": True,
            }
        },
    )
    def test_google_start_preserves_destination_and_starts_oauth(self):
        response = self.client.get(reverse("users:google_start"), {"next": reverse("maps:new")})

        self.assertEqual(response.status_code, 302)
        self.assertTrue(response.url.startswith(reverse("google_login")))
        params = parse_qs(urlsplit(response.url).query)
        self.assertEqual(params["process"], ["login"])
        self.assertIn(reverse("users:handle_setup"), params["next"][0])
        oauth = self.client.get(response.url)
        self.assertEqual(oauth.status_code, 302)
        self.assertTrue(oauth.url.startswith("https://accounts.google.com/"))


class SocialAccountAdapterTests(TestCase):
    def _sociallogin(self, email):
        return SimpleNamespace(
            email_addresses=[SimpleNamespace(email=email, verified=True)],
        )

    def test_verified_google_email_matches_one_existing_user(self):
        user = User.objects.create_user(username="existing", email="owner@example.com")
        sociallogin = self._sociallogin("OWNER@example.com")
        adapter = UnconsciousSocialAccountAdapter()

        with patch.object(adapter, "can_authenticate_by_email", return_value=True):
            matched = adapter.authenticate_by_email(sociallogin)

        self.assertEqual(matched, (user, "owner@example.com"))

    def test_verified_google_email_never_selects_from_duplicates(self):
        User.objects.create_user(username="first", email="owner@example.com")
        User.objects.create_user(username="second", email="OWNER@example.com")
        sociallogin = self._sociallogin("owner@example.com")
        adapter = UnconsciousSocialAccountAdapter()

        with patch.object(adapter, "can_authenticate_by_email", return_value=True):
            matched = adapter.authenticate_by_email(sociallogin)

        self.assertIsNone(matched)
        self.assertEqual(sociallogin._unconscious_duplicate_email, "owner@example.com")

    def test_google_verified_match_marks_email_before_allauth_accepts_login(self):
        user = User.objects.create_user(
            username="legacy",
            email="owner@example.com",
            password="legacy-password",
        )
        EmailAddress.objects.create(
            user=user,
            email="owner@example.com",
            primary=True,
            verified=False,
        )
        sociallogin = SimpleNamespace(
            user=user,
            _did_authenticate_by_email="owner@example.com",
        )

        UnconsciousSocialAccountAdapter().pre_social_login(
            RequestFactory().get("/accounts/google/login/callback/"),
            sociallogin,
        )

        address = EmailAddress.objects.get(user=user)
        self.assertTrue(address.verified)
        user.refresh_from_db()
        self.assertTrue(user.has_usable_password())
