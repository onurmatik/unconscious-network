from datetime import UTC, datetime

import stripe
from django.conf import settings
from django.contrib.auth import get_user_model
from django.db import IntegrityError, transaction
from django.urls import reverse

from .models import ProcessedStripeEvent, UserProfile


APP_TAG = "unconscious_network"
PRO_PLAN_TAG = "pro"
PRO_PRODUCT_NAME = "Unconscious Network Pro"
PRO_CURRENCY = "usd"
PRO_UNIT_AMOUNT = 500
PRO_INTERVAL = "month"


class BillingConfigurationError(Exception):
    pass


class BillingStateError(Exception):
    pass


def _stripe_value(obj, key, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _stripe_id(value) -> str:
    if isinstance(value, str):
        return value
    return str(_stripe_value(value, "id", "") or "")


def _metadata(obj) -> dict:
    value = _stripe_value(obj, "metadata", {}) or {}
    if isinstance(value, dict):
        return dict(value)
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return to_dict(recursive=False)
    return {}


def _timestamp(value):
    if not value:
        return None
    return datetime.fromtimestamp(int(value), tz=UTC)


def _configure_stripe() -> None:
    if not settings.STRIPE_SECRET_KEY:
        raise BillingConfigurationError("Stripe billing is not configured.")
    stripe.api_key = settings.STRIPE_SECRET_KEY


def checkout_is_configured() -> bool:
    return bool(settings.STRIPE_SECRET_KEY)


def webhook_is_configured() -> bool:
    return bool(settings.STRIPE_SECRET_KEY and settings.STRIPE_WEBHOOK_SECRET)


def portal_is_configured() -> bool:
    return bool(settings.STRIPE_SECRET_KEY)


def _customer_for_user(user) -> str:
    _configure_stripe()
    with transaction.atomic():
        profile = UserProfile.objects.select_for_update().get(user=user)
        if profile.stripe_customer_id:
            return profile.stripe_customer_id
        params = {
            "name": profile.public_name,
            "metadata": {"app": APP_TAG, "user_id": str(user.pk)},
        }
        if user.email:
            params["email"] = user.email
        customer = stripe.Customer.create(**params)
        profile.stripe_customer_id = _stripe_id(customer)
        profile.save(update_fields=["stripe_customer_id", "updated_at"])
        return profile.stripe_customer_id


def create_checkout_session(request, user):
    if not checkout_is_configured():
        raise BillingConfigurationError("Stripe Checkout is not configured.")
    customer_id = _customer_for_user(user)
    pro_url = request.build_absolute_uri(reverse("pro"))
    metadata = {"app": APP_TAG, "plan": PRO_PLAN_TAG, "user_id": str(user.pk)}
    return stripe.checkout.Session.create(
        mode="subscription",
        customer=customer_id,
        client_reference_id=str(user.pk),
        line_items=[
            {
                "price_data": {
                    "currency": PRO_CURRENCY,
                    "unit_amount": PRO_UNIT_AMOUNT,
                    "recurring": {"interval": PRO_INTERVAL},
                    "product_data": {
                        "name": PRO_PRODUCT_NAME,
                        "metadata": {"app": APP_TAG, "plan": PRO_PLAN_TAG},
                    },
                },
                "quantity": 1,
            }
        ],
        metadata=metadata,
        subscription_data={"metadata": metadata},
        success_url=f"{pro_url}?checkout=success&session_id={{CHECKOUT_SESSION_ID}}",
        cancel_url=f"{pro_url}?checkout=cancelled",
        allow_promotion_codes=False,
    )


def create_customer_portal_session(request, user):
    if not portal_is_configured():
        raise BillingConfigurationError("Stripe billing management is not configured.")
    customer_id = user.profile.stripe_customer_id
    if not customer_id:
        raise BillingStateError("No Stripe billing account is connected to this user.")
    _configure_stripe()
    params = {
        "customer": customer_id,
        "return_url": request.build_absolute_uri(reverse("pro")),
    }
    if settings.STRIPE_PORTAL_CONFIGURATION_ID:
        params["configuration"] = settings.STRIPE_PORTAL_CONFIGURATION_ID
    return stripe.billing_portal.Session.create(**params)


def _matching_pro_item(subscription):
    metadata = _metadata(subscription)
    if metadata.get("app") != APP_TAG or metadata.get("plan") != PRO_PLAN_TAG:
        return None, None
    items = _stripe_value(_stripe_value(subscription, "items", {}), "data", []) or []
    for item in items:
        price = _stripe_value(item, "price", {}) or {}
        if _stripe_id(price) and _stripe_id(_stripe_value(price, "product")):
            return item, price
    return None, None


def _profile_for_subscription(subscription, expected_user=None):
    metadata = _metadata(subscription)
    if metadata.get("app") != APP_TAG:
        return None
    user_id = str(metadata.get("user_id") or "")
    if expected_user is not None:
        if user_id and user_id != str(expected_user.pk):
            raise BillingStateError("This Stripe subscription belongs to a different user.")
        return expected_user.profile
    if user_id.isdigit():
        return UserProfile.objects.filter(user_id=int(user_id)).first()
    customer_id = _stripe_id(_stripe_value(subscription, "customer"))
    if customer_id:
        return UserProfile.objects.filter(stripe_customer_id=customer_id).first()
    return None


def sync_subscription(subscription, expected_user=None):
    item, price = _matching_pro_item(subscription)
    if item is None:
        return None
    profile = _profile_for_subscription(subscription, expected_user=expected_user)
    if profile is None:
        return None

    current_period_end = _stripe_value(subscription, "current_period_end")
    if not current_period_end:
        current_period_end = _stripe_value(item, "current_period_end")
    customer_id = _stripe_id(_stripe_value(subscription, "customer"))
    subscription_id = _stripe_id(subscription)
    product_id = _stripe_id(_stripe_value(price, "product"))
    price_id = _stripe_id(price)

    profile.stripe_customer_id = customer_id or profile.stripe_customer_id
    profile.stripe_subscription_id = subscription_id or profile.stripe_subscription_id
    profile.stripe_subscription_status = str(_stripe_value(subscription, "status", "") or "")
    profile.stripe_product_id = product_id
    profile.stripe_price_id = price_id
    profile.stripe_current_period_end = _timestamp(current_period_end)
    profile.stripe_cancel_at_period_end = bool(
        _stripe_value(subscription, "cancel_at_period_end", False)
    )
    profile.save(
        update_fields=[
            "stripe_customer_id",
            "stripe_subscription_id",
            "stripe_subscription_status",
            "stripe_product_id",
            "stripe_price_id",
            "stripe_current_period_end",
            "stripe_cancel_at_period_end",
            "updated_at",
        ]
    )
    return profile


def retrieve_subscription(subscription_id: str):
    _configure_stripe()
    return stripe.Subscription.retrieve(subscription_id)


def sync_checkout_session(session, expected_user=None):
    metadata = _metadata(session)
    if metadata.get("app") != APP_TAG:
        return None
    reference = str(_stripe_value(session, "client_reference_id", "") or "")
    metadata_user_id = str(metadata.get("user_id") or "")
    if expected_user is not None and str(expected_user.pk) not in {reference, metadata_user_id}:
        raise BillingStateError("This Stripe Checkout session belongs to a different user.")
    subscription = _stripe_value(session, "subscription")
    if not subscription:
        return None
    if isinstance(subscription, str):
        subscription = retrieve_subscription(subscription)
    return sync_subscription(subscription, expected_user=expected_user)


def sync_checkout_session_id(session_id: str, expected_user):
    _configure_stripe()
    session = stripe.checkout.Session.retrieve(
        session_id,
        expand=["subscription"],
    )
    return sync_checkout_session(session, expected_user=expected_user)


def _invoice_subscription_id(invoice) -> str:
    subscription_id = _stripe_id(_stripe_value(invoice, "subscription"))
    if subscription_id:
        return subscription_id
    parent = _stripe_value(invoice, "parent", {}) or {}
    details = _stripe_value(parent, "subscription_details", {}) or {}
    return _stripe_id(_stripe_value(details, "subscription"))


def process_stripe_event(event) -> bool:
    event_id = str(_stripe_value(event, "id", "") or "")
    event_type = str(_stripe_value(event, "type", "") or "")
    if not event_id or not event_type:
        raise BillingStateError("Stripe event is missing its id or type.")
    if ProcessedStripeEvent.objects.filter(event_id=event_id).exists():
        return False

    obj = _stripe_value(_stripe_value(event, "data", {}), "object", {}) or {}
    if event_type == "checkout.session.completed":
        sync_checkout_session(obj)
    elif event_type in {
        "customer.subscription.created",
        "customer.subscription.updated",
        "customer.subscription.deleted",
    }:
        sync_subscription(obj)
    elif event_type in {"invoice.paid", "invoice.payment_failed"}:
        subscription_id = _invoice_subscription_id(obj)
        if subscription_id:
            sync_subscription(retrieve_subscription(subscription_id))

    try:
        ProcessedStripeEvent.objects.create(event_id=event_id, event_type=event_type)
    except IntegrityError:
        return False
    return True
