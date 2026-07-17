import logging
from urllib.parse import urlencode

from allauth.account.models import EmailAddress
from django.conf import settings
from django.contrib.auth import get_user_model
from django.contrib.auth.decorators import login_required
from django.core.exceptions import ValidationError
from django.core.mail import EmailMultiAlternatives
from django.core.validators import validate_email
from django.db import IntegrityError, transaction
from django.http import HttpResponseNotAllowed
from django.shortcuts import redirect, render
from django.templatetags.static import static
from django.template.loader import render_to_string
from django.urls import reverse
from django.utils.http import url_has_allowed_host_and_scheme
from sesame.utils import get_parameters
from sesame.views import LoginView as SesameLoginView

from .forms import HandleForm
from .identity import new_internal_username


logger = logging.getLogger(__name__)


class AccountEmailConflict(Exception):
    pass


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
        "google-unavailable": "Google sign-in is not configured yet. Use email to continue.",
        "account-conflict": (
            "We could not safely match that Google account. "
            "Contact support or use another email."
        ),
    }
    return {
        "is_signup": default_route == "maps:new",
        "next": next_url,
        "email": email,
        "email_error": email_error,
        "sent": sent,
        "auth_error": auth_errors.get(error_code, ""),
        "google_url": f"{reverse('users:google_start')}?{urlencode({'next': next_url})}",
    }


def _find_or_create_user(email):
    User = get_user_model()
    with transaction.atomic():
        matches = list(
            User.objects.select_for_update().filter(email__iexact=email).order_by("pk")[:2]
        )
        if len(matches) > 1:
            raise AccountEmailConflict
        if matches:
            user = matches[0]
            if user.email != email:
                user.email = email
                user.save(update_fields=["email"])
        else:
            user = User(username=new_internal_username(), email=email)
            user.set_unusable_password()
            user.save()

        EmailAddress.objects.filter(user=user, primary=True).exclude(email__iexact=email).update(
            primary=False
        )
        EmailAddress.objects.update_or_create(
            user=user,
            email__iexact=email,
            defaults={"email": email, "primary": True},
        )
        return user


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
    try:
        validate_email(email)
    except ValidationError:
        return render(
            request,
            "registration/login.html",
            _auth_context(
                request,
                default_route=default_route,
                email=email,
                email_error="Enter a valid email address.",
            ),
            status=400,
        )

    try:
        user = _find_or_create_user(email)
    except AccountEmailConflict:
        logger.error("Magic-link request found multiple local users for one email")
        return render(
            request,
            "registration/login.html",
            _auth_context(
                request,
                default_route=default_route,
                email=email,
                email_error="We could not send the link. Contact support or try another email.",
            ),
            status=503,
        )

    parameters = get_parameters(user)
    parameters["next"] = _handle_setup_url(next_url)
    parameters["destination"] = next_url
    login_url = request.build_absolute_uri(
        f"{reverse('users:magic_login')}?{urlencode(parameters)}"
    )
    logo_path = "/" + static("maps/favicon.svg").lstrip("/")
    email_context = {
        "login_url": login_url,
        "logo_url": request.build_absolute_uri(logo_path),
    }
    try:
        message = EmailMultiAlternatives(
            "Your Unconscious Network sign-in link",
            render_to_string("email/magic_link.txt", email_context),
            settings.DEFAULT_FROM_EMAIL,
            [email],
        )
        message.attach_alternative(
            render_to_string("email/magic_link.html", email_context),
            "text/html",
        )
        message.send()
    except Exception:
        logger.exception("Could not send magic-link email for user %s", user.pk)
        return render(
            request,
            "registration/login.html",
            _auth_context(
                request,
                default_route=default_route,
                email=email,
                email_error="We could not send the link. Try again in a moment.",
            ),
            status=503,
        )

    return render(
        request,
        "registration/login.html",
        _auth_context(
            request,
            default_route=default_route,
            email=email,
            sent=True,
        ),
    )


def login_view(request):
    return _auth_entry(request, default_route="maps:index")


def signup_view(request):
    return _auth_entry(request, default_route="maps:new")


def google_start(request):
    next_url = _safe_next(request, request.GET.get("next"), default_route="maps:index")
    if not settings.GOOGLE_OAUTH_CLIENT_ID or not settings.GOOGLE_OAUTH_CLIENT_SECRET:
        query = urlencode({"next": next_url, "auth_error": "google-unavailable"})
        return redirect(f"{reverse('login')}?{query}")
    query = urlencode(
        {
            "process": "login",
            "next": _handle_setup_url(next_url),
        }
    )
    return redirect(f"{reverse('google_login')}?{query}")


class UnconsciousSesameLoginView(SesameLoginView):
    max_age = 600

    def login_failed(self):
        destination = _safe_next(
            self.request,
            self.request.GET.get("destination"),
            default_route="maps:index",
        )
        query = urlencode({"next": destination, "auth_error": "invalid-link"})
        return redirect(f"{reverse('login')}?{query}")

    def login_success(self):
        EmailAddress.objects.filter(
            user=self.request.user,
            email__iexact=self.request.user.email,
        ).update(verified=True, primary=True)
        return super().login_success()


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
