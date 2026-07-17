import logging

import stripe
from django.conf import settings
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.http import HttpResponse
from django.shortcuts import redirect, render
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST

from .billing import (
    BillingConfigurationError,
    BillingStateError,
    checkout_is_configured,
    create_checkout_session,
    create_customer_portal_session,
    portal_is_configured,
    process_stripe_event,
    sync_checkout_session_id,
    webhook_is_configured,
)
logger = logging.getLogger(__name__)


def pro(request):
    if request.user.is_authenticated and request.GET.get("session_id"):
        try:
            profile = sync_checkout_session_id(request.GET["session_id"], request.user)
        except (BillingConfigurationError, BillingStateError, stripe.StripeError):
            logger.exception("Could not synchronize Stripe Checkout for user %s", request.user.pk)
            messages.error(request, "We could not confirm your Stripe subscription yet.")
        else:
            if profile and profile.has_pro_access:
                messages.success(request, "Welcome to Pro. You can now create unlimited maps.")
            else:
                messages.info(request, "Your payment is still being confirmed by Stripe.")
    elif request.GET.get("checkout") == "cancelled":
        messages.info(request, "Checkout was cancelled. Your plan was not changed.")

    return render(
        request,
        "users/pro.html",
        {
            "checkout_configured": checkout_is_configured(),
            "portal_configured": portal_is_configured(),
        },
    )


@login_required
@require_POST
def checkout(request):
    if request.user.profile.has_pro_access:
        messages.info(request, "Your account already has Pro access.")
        return redirect("pro")
    try:
        session = create_checkout_session(request, request.user)
    except (BillingConfigurationError, stripe.StripeError):
        logger.exception("Could not start Stripe Checkout for user %s", request.user.pk)
        messages.error(request, "Stripe Checkout is temporarily unavailable.")
        return redirect("pro")
    return redirect(session.url)


@login_required
@require_POST
def portal(request):
    try:
        session = create_customer_portal_session(request, request.user)
    except (BillingConfigurationError, BillingStateError, stripe.StripeError):
        logger.exception("Could not start Stripe Portal for user %s", request.user.pk)
        messages.error(request, "Billing management is temporarily unavailable.")
        return redirect("pro")
    return redirect(session.url)


@csrf_exempt
@require_POST
def stripe_webhook(request):
    if not webhook_is_configured():
        return HttpResponse(status=503)
    try:
        event = stripe.Webhook.construct_event(
            request.body,
            request.headers.get("Stripe-Signature", ""),
            settings.STRIPE_WEBHOOK_SECRET,
        )
    except (ValueError, stripe.SignatureVerificationError):
        return HttpResponse(status=400)
    try:
        process_stripe_event(event)
    except (BillingConfigurationError, BillingStateError, stripe.StripeError):
        logger.exception("Could not process Stripe event")
        return HttpResponse(status=500)
    return HttpResponse(status=200)
