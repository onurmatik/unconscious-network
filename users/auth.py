import logging
import secrets
from urllib.parse import urlencode

from django.conf import settings
from django.contrib.auth import login
from django.contrib.auth.decorators import login_required
from django.core.exceptions import ValidationError
from django.core.mail import EmailMultiAlternatives
from django.core.validators import validate_email
from django.db import IntegrityError
from django.http import HttpResponseNotAllowed
from django.shortcuts import redirect, render
from django.templatetags.static import static
from django.template.loader import render_to_string
from django.urls import reverse
from django.utils.http import url_has_allowed_host_and_scheme
from django.views.decorators.cache import never_cache
from django.views.decorators.debug import sensitive_post_parameters
from django.views.decorators.http import require_http_methods

from .forms import HandleForm
from .magic_links import (
    TURNSTILE_ACTION,
    AccountEmailConflict,
    VerificationUnavailable,
    client_ip,
    issue_link,
    redeem_link,
    retry_after,
    token_hash,
    verify_turnstile,
)
from .models import MagicLink


logger = logging.getLogger(__name__)


def _safe_next(request, value, *, default_route):
    if value and url_has_allowed_host_and_scheme(
        value,
        allowed_hosts={request.get_host()},
        require_https=request.is_secure(),
    ):
        return value
    return reverse(default_route)


def _handle_setup_url(destination):
    return f"{reverse('users:handle_setup')}?{urlencode({'next': destination})}"


def _auth_context(request, *, default_route, email="", email_error="", sent=False):
    next_url = _safe_next(
        request,
        request.POST.get("next") or request.GET.get("next"),
        default_route=default_route,
    )
    error_code = request.GET.get("auth_error")
    auth_errors = {
        "invalid-link": "That sign-in link is invalid or has expired. Request a new link below.",
    }
    return {
        "is_signup": default_route == "maps:new",
        "next": next_url,
        "email": email,
        "email_error": email_error,
        "sent": sent,
        "auth_error": auth_errors.get(error_code, ""),
        "turnstile_sitekey": settings.TURNSTILE_SITEKEY if settings.TURNSTILE_REQUIRED else "",
        "turnstile_action": TURNSTILE_ACTION,
    }


def _send_magic_link(request, email, token):
    # Fragments stay in the browser. Only the confirmation POST carries the secret.
    login_url = request.build_absolute_uri(reverse("users:magic_login")) + "#" + token
    logo_path = "/" + static("maps/favicon.svg").lstrip("/")
    context = {"login_url": login_url, "logo_url": request.build_absolute_uri(logo_path)}
    message = EmailMultiAlternatives(
        "Your Unconscious Network sign-in link",
        render_to_string("email/magic_link.txt", context),
        settings.DEFAULT_FROM_EMAIL,
        [email],
    )
    message.attach_alternative(render_to_string("email/magic_link.html", context), "text/html")
    return message.send() == 1


@sensitive_post_parameters("email", "cf-turnstile-response")
@never_cache
def _auth_entry(request, *, default_route):
    next_url = _safe_next(
        request,
        request.POST.get("next") or request.GET.get("next"),
        default_route=default_route,
    )
    if request.user.is_authenticated:
        if not request.user.profile.handle:
            return redirect(_handle_setup_url(next_url))
        return redirect(next_url)
    if request.method not in {"GET", "POST"}:
        return HttpResponseNotAllowed(["GET", "POST"])
    if request.method == "GET":
        return render(
            request,
            "registration/login.html",
            _auth_context(request, default_route=default_route),
        )

    email = request.POST.get("email", "").strip().lower()

    def error(message, status=400, *, wait=0):
        context = _auth_context(request, default_route=default_route, email=email, email_error=message)
        response = render(request, "registration/login.html", context, status=status)
        if wait:
            response["Retry-After"] = str(wait)
        return response

    address = client_ip(request)
    wait = retry_after("ip", address, limit=10, window=600)
    if wait:
        return error("Too many requests. Try again later.", 429, wait=wait)
    try:
        validate_email(email)
    except ValidationError:
        return error("Enter a valid email address.")
    if len(email) > 254:
        return error("Enter a valid email address.")

    try:
        if not verify_turnstile(request, address):
            return error("Complete the security check and try again.")
    except VerificationUnavailable:
        logger.warning("Turnstile verification unavailable")
        return error("The security check is unavailable. Try again shortly.", 503)

    wait = retry_after("email", email, limit=3, window=3600, cooldown=60)
    if wait:
        return error("A link was requested recently. Check your inbox or try again later.", 429, wait=wait)
    try:
        token = issue_link(email, next_url)
    except AccountEmailConflict:
        logger.error("Magic-link request found multiple local users for one email")
        return error("We could not send the link. Contact support or try another email.", 503)

    if token is not None:
        try:
            sent = _send_magic_link(request, email, token)
        except Exception as exc:
            logger.error("Magic-link delivery failed (%s)", type(exc).__name__)
            sent = False
        if not sent:
            MagicLink.objects.filter(token_hash=token_hash(token)).delete()
            return error("We could not send the link. Try again in a moment.", 503)

    return render(
        request,
        "registration/login.html",
        _auth_context(request, default_route=default_route, email=email, sent=True),
    )


def login_view(request):
    return _auth_entry(request, default_route="maps:index")


def signup_view(request):
    return _auth_entry(request, default_route="maps:new")


@sensitive_post_parameters("token")
@never_cache
@require_http_methods(["GET", "HEAD", "POST"])
def magic_login(request):
    invalid = reverse("login") + "?auth_error=invalid-link"
    if request.method != "POST":
        if request.GET:
            return redirect(invalid)
        nonce = secrets.token_urlsafe(18)
        response = render(request, "registration/confirm_link.html", {"nonce": nonce})
        # Keep the same-origin Origin header for Django's CSRF check on POST.
        response["Referrer-Policy"] = "same-origin"
        response["Content-Security-Policy"] = (
            f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; "
            "form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
        )
        return response

    try:
        result = redeem_link(request.POST.get("token", ""))
    except (AccountEmailConflict, IntegrityError):
        logger.warning("Magic-link redemption failed due to an account conflict")
        return redirect(invalid)
    if result is None:
        return redirect(invalid)
    user, destination = result
    login(request, user, backend="django.contrib.auth.backends.ModelBackend")
    destination = _safe_next(request, destination, default_route="maps:index")
    return redirect(_handle_setup_url(destination))


@login_required
def handle_setup(request):
    next_url = _safe_next(
        request,
        request.GET.get("next") or request.POST.get("next"),
        default_route="maps:index",
    )
    profile = request.user.profile
    if profile.handle:
        return redirect(next_url)

    form = HandleForm(request.POST or None, profile=profile)
    status = 200
    if request.method == "POST":
        if form.is_valid():
            profile.handle = form.cleaned_data["handle"]
            try:
                profile.save(update_fields=["handle", "updated_at"])
            except IntegrityError:
                form.add_error("handle", "That handle is already taken.")
            else:
                return redirect(next_url)
        status = 400

    return render(
        request,
        "users/handle_setup.html",
        {"form": form, "next": next_url},
        status=status,
    )
