from types import SimpleNamespace
from unittest.mock import patch

import stripe
from django.contrib.auth.models import User
from django.test import TestCase, override_settings
from django.urls import reverse

from .billing import (
    APP_TAG,
    PRO_PLAN_TAG,
    checkout_is_configured,
    portal_is_configured,
    process_stripe_event,
    sync_checkout_session,
    sync_checkout_session_id,
)
from .models import ProcessedStripeEvent


@override_settings(
    STRIPE_SECRET_KEY="sk_test_example",
    STRIPE_WEBHOOK_SECRET="whsec_example",
    STRIPE_PORTAL_CONFIGURATION_ID="bpc_example",
)
class BillingTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(
            username="billing-user",
            email="billing@example.com",
            password="test-pass",
        )

    def subscription(self, *, status="active", plan=PRO_PLAN_TAG):
        return {
            "id": "sub_unconscious",
            "customer": "cus_unconscious",
            "status": status,
            "cancel_at_period_end": False,
            "current_period_end": 1_800_000_000,
            "metadata": {
                "app": APP_TAG,
                "plan": plan,
                "user_id": str(self.user.pk),
            },
            "items": {
                "data": [
                    {
                        "price": {
                            "id": "price_unconscious_monthly",
                            "product": "prod_dynamic_pro",
                        }
                    }
                ]
            },
        }

    @patch("users.billing.stripe.checkout.Session.create")
    @patch("users.billing.stripe.Customer.create")
    def test_checkout_creates_customer_and_uses_dynamic_subscription_price(
        self,
        customer_create,
        session_create,
    ):
        customer_create.return_value = {"id": "cus_unconscious"}
        session_create.return_value = SimpleNamespace(url="https://checkout.stripe.test/session")
        self.client.force_login(self.user)

        response = self.client.post(reverse("users:checkout"))

        self.assertRedirects(
            response,
            "https://checkout.stripe.test/session",
            fetch_redirect_response=False,
        )
        kwargs = session_create.call_args.kwargs
        self.assertEqual(kwargs["mode"], "subscription")
        self.assertEqual(
            kwargs["line_items"],
            [
                {
                    "price_data": {
                        "currency": "usd",
                        "unit_amount": 500,
                        "recurring": {"interval": "month"},
                        "product_data": {
                            "name": "Unconscious Network Pro",
                            "metadata": {"app": APP_TAG, "plan": PRO_PLAN_TAG},
                        },
                    },
                    "quantity": 1,
                }
            ],
        )
        self.assertEqual(kwargs["metadata"]["user_id"], str(self.user.pk))
        self.assertEqual(kwargs["subscription_data"]["metadata"]["app"], APP_TAG)
        self.assertEqual(
            kwargs["subscription_data"]["metadata"]["plan"], PRO_PLAN_TAG
        )
        self.assertIn("{CHECKOUT_SESSION_ID}", kwargs["success_url"])
        self.user.profile.refresh_from_db()
        self.assertEqual(self.user.profile.stripe_customer_id, "cus_unconscious")

    @patch("users.billing.stripe.checkout.Session.create")
    @patch("users.billing.stripe.Customer.create")
    def test_checkout_reuses_existing_customer(self, customer_create, session_create):
        self.user.profile.stripe_customer_id = "cus_existing"
        self.user.profile.save(update_fields=["stripe_customer_id", "updated_at"])
        session_create.return_value = SimpleNamespace(url="https://checkout.stripe.test/session")
        self.client.force_login(self.user)

        self.client.post(reverse("users:checkout"))

        customer_create.assert_not_called()
        self.assertEqual(session_create.call_args.kwargs["customer"], "cus_existing")

    def test_checkout_is_configured_with_only_secret_key(self):
        self.assertTrue(checkout_is_configured())

    @override_settings(STRIPE_SECRET_KEY="")
    def test_checkout_is_not_configured_without_secret_key(self):
        self.assertFalse(checkout_is_configured())

    @patch("users.billing.stripe.billing_portal.Session.create")
    def test_portal_uses_dedicated_configuration(self, portal_create):
        self.user.profile.stripe_customer_id = "cus_existing"
        self.user.profile.save(update_fields=["stripe_customer_id", "updated_at"])
        portal_create.return_value = SimpleNamespace(url="https://billing.stripe.test/session")
        self.client.force_login(self.user)

        response = self.client.post(reverse("users:portal"))

        self.assertRedirects(
            response,
            "https://billing.stripe.test/session",
            fetch_redirect_response=False,
        )
        self.assertEqual(portal_create.call_args.kwargs["configuration"], "bpc_example")

    @override_settings(STRIPE_PORTAL_CONFIGURATION_ID="")
    @patch("users.billing.stripe.billing_portal.Session.create")
    def test_portal_uses_stripe_default_configuration(self, portal_create):
        self.user.profile.stripe_customer_id = "cus_existing"
        self.user.profile.save(update_fields=["stripe_customer_id", "updated_at"])
        portal_create.return_value = SimpleNamespace(url="https://billing.stripe.test/session")
        self.client.force_login(self.user)

        response = self.client.post(reverse("users:portal"))

        self.assertRedirects(
            response,
            "https://billing.stripe.test/session",
            fetch_redirect_response=False,
        )
        self.assertTrue(portal_is_configured())
        self.assertNotIn("configuration", portal_create.call_args.kwargs)

    def test_subscription_events_grant_pro_and_duplicate_delivery_is_idempotent(self):
        event = {
            "id": "evt_subscription_active",
            "type": "customer.subscription.updated",
            "data": {"object": self.subscription(status="active")},
        }

        self.assertTrue(process_stripe_event(event))
        self.user.profile.refresh_from_db()
        self.assertTrue(self.user.profile.has_pro_access)

        event["data"]["object"]["status"] = "canceled"
        self.assertFalse(process_stripe_event(event))
        self.user.profile.refresh_from_db()
        self.assertEqual(self.user.profile.stripe_subscription_status, "active")
        self.assertEqual(ProcessedStripeEvent.objects.count(), 1)

    def test_wrong_plan_never_grants_pro(self):
        event = {
            "id": "evt_other_plan",
            "type": "customer.subscription.updated",
            "data": {"object": self.subscription(plan="other")},
        }

        self.assertTrue(process_stripe_event(event))
        self.user.profile.refresh_from_db()
        self.assertFalse(self.user.profile.has_pro_access)
        self.assertEqual(self.user.profile.stripe_subscription_status, "")

    def test_checkout_session_must_belong_to_logged_in_user(self):
        other = User.objects.create_user(username="other-billing-user")
        session = {
            "id": "cs_wrong_user",
            "client_reference_id": str(other.pk),
            "metadata": {"app": APP_TAG, "user_id": str(other.pk)},
            "subscription": self.subscription(),
        }

        with self.assertRaisesRegex(Exception, "different user"):
            sync_checkout_session(session, expected_user=self.user)

    @patch("users.billing.stripe.checkout.Session.retrieve")
    def test_checkout_sync_handles_stripe_objects_without_deep_expansion(self, retrieve):
        retrieve.return_value = stripe.checkout.Session.construct_from(
            {
                "id": "cs_dynamic_pro",
                "client_reference_id": str(self.user.pk),
                "metadata": {
                    "app": APP_TAG,
                    "plan": PRO_PLAN_TAG,
                    "user_id": str(self.user.pk),
                },
                "subscription": self.subscription(),
            },
            "sk_test_example",
        )

        profile = sync_checkout_session_id("cs_dynamic_pro", self.user)

        retrieve.assert_called_once_with("cs_dynamic_pro", expand=["subscription"])
        self.assertEqual(profile, self.user.profile)
        self.user.profile.refresh_from_db()
        self.assertTrue(self.user.profile.has_pro_access)

    @patch("users.views.stripe.Webhook.construct_event", side_effect=ValueError("bad payload"))
    def test_webhook_rejects_invalid_payload(self, _construct_event):
        response = self.client.post(
            reverse("users:stripe_webhook"),
            data=b"{}",
            content_type="application/json",
            HTTP_STRIPE_SIGNATURE="invalid",
        )

        self.assertEqual(response.status_code, 400)

    @patch("users.views.stripe.Webhook.construct_event")
    def test_webhook_processes_signed_subscription_event(self, construct_event):
        construct_event.return_value = {
            "id": "evt_signed",
            "type": "customer.subscription.updated",
            "data": {"object": self.subscription(status="trialing")},
        }

        response = self.client.post(
            reverse("users:stripe_webhook"),
            data=b"{}",
            content_type="application/json",
            HTTP_STRIPE_SIGNATURE="signed",
        )

        self.assertEqual(response.status_code, 200)
        self.user.profile.refresh_from_db()
        self.assertTrue(self.user.profile.has_pro_access)

    def test_pro_page_renders_free_usage_and_authenticated_checkout(self):
        self.client.force_login(self.user)

        response = self.client.get(reverse("pro"))

        self.assertContains(response, "Go Pro")
        self.assertContains(response, "$5")
        self.assertContains(response, "0 of 1 map used")
        self.assertContains(response, reverse("users:checkout"))
