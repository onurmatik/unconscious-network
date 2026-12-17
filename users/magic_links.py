import hashlib
import math
import secrets
from datetime import timedelta
from ipaddress import ip_address
from urllib.parse import urlsplit

import requests
from allauth.account.models import EmailAddress
from django.conf import settings
from django.contrib.auth import get_user_model
from django.db import transaction
from django.utils import timezone
from django.utils.crypto import salted_hmac

from .identity import new_internal_username
from .models import MagicLink, MagicLinkThrottle


TURNSTILE_ACTION = "magic_link"
TURNSTILE_VERIFY_URL = "https://challenges.cloudflare.com/turnstile/v0/siteverify"


class AccountEmailConflict(Exception):
    pass


class VerificationUnavailable(Exception):
    pass


def client_ip(request):
    # Gunicorn uses a Unix socket. Only the local Nginx proxy can set X-Real-IP.
    peer = request.META.get("REMOTE_ADDR", "")
    if peer in ("", "127.0.0.1", "::1"):
        peer = request.META.get("HTTP_X_REAL_IP", peer)
    try:
        return str(ip_address(peer))
    except ValueError:
        return ""


def verify_turnstile(request, address):
    if not settings.TURNSTILE_REQUIRED:
        return True
    if not settings.TURNSTILE_SITEKEY or not settings.TURNSTILE_SECRETKEY:
        raise VerificationUnavailable
    token = request.POST.get("cf-turnstile-response", "").strip()
    if not token or len(token) > 2048:
        return False
    data = {"secret": settings.TURNSTILE_SECRETKEY, "response": token}
    if address:
        data["remoteip"] = address
    try:
        response = requests.post(
            TURNSTILE_VERIFY_URL, data=data, timeout=(2, 4), allow_redirects=False
        )
        if response.status_code != 200:
            raise VerificationUnavailable
        result = response.json()
    except (requests.RequestException, ValueError):
        raise VerificationUnavailable from None
    if not isinstance(result, dict):
        raise VerificationUnavailable
    return (
        result.get("success") is True
        and result.get("action") == TURNSTILE_ACTION
        and result.get("hostname") == urlsplit("//" + request.get_host()).hostname
    )


def retry_after(scope, value, *, limit, window, cooldown=0):
    """Reserve an attempt under a database lock, or return seconds to wait."""
    key = salted_hmac("magic-link:" + scope, value, algorithm="sha256").hexdigest()
    MagicLinkThrottle.objects.filter(expires_at__lte=timezone.now()).delete()
    with transaction.atomic():
        bucket, _ = MagicLinkThrottle.objects.select_for_update().get_or_create(
            key=key, defaults={"expires_at": timezone.now() + timedelta(seconds=window)}
        )
        now = timezone.now()
        stamp = now.timestamp()
        attempts = [t for t in bucket.attempts if t > stamp - window]
        if len(attempts) >= limit:
            return math.ceil(attempts[0] + window - stamp)
        if attempts and attempts[-1] + cooldown > stamp:
            return math.ceil(attempts[-1] + cooldown - stamp)
        bucket.attempts = [*attempts, stamp]
        bucket.expires_at = now + timedelta(seconds=window)
        bucket.save(update_fields=["attempts", "expires_at"])
    return 0


def _matching_user(email, *, lock=False):
    users = get_user_model().objects.filter(email__iexact=email)
    if lock:
        users = users.select_for_update()
    try:
        return users.get()
    except users.model.DoesNotExist:
        return None
    except users.model.MultipleObjectsReturned:
        raise AccountEmailConflict from None


def token_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


def issue_link(email, destination):
    user = _matching_user(email)
    if user is not None and not user.is_active:
        return None
    now = timezone.now()
    MagicLink.objects.filter(expires_at__lte=now).delete()
    token = secrets.token_urlsafe(32)
    MagicLink.objects.update_or_create(
        email=email,
        defaults={
            "token_hash": token_hash(token),
            "issued_for": user,
            "destination": destination,
            "expires_at": now + timedelta(seconds=settings.MAGIC_LINK_TTL),
        },
    )
    return token


@transaction.atomic
def redeem_link(token):
    if len(token) != 43:
        return None
    link = MagicLink.objects.select_for_update().filter(token_hash=token_hash(token)).first()
    if link is None:
        return None
    # The unique address row serializes redemptions, including first-time signup.
    link.delete()
    if link.expires_at <= timezone.now():
        return None
    user = _matching_user(link.email, lock=True)
    if link.issued_for_id != getattr(user, "pk", None):
        return None
    if user is None:
        user = get_user_model()(username=new_internal_username(), email=link.email)
        user.set_unusable_password()
        user.save()
    elif not user.is_active:
        return None
    elif user.email != link.email:
        user.email = link.email
        user.save(update_fields=["email"])

    EmailAddress.objects.filter(user=user, primary=True).exclude(
        email__iexact=link.email
    ).update(primary=False)
    EmailAddress.objects.update_or_create(
        user=user,
        email__iexact=link.email,
        defaults={"email": link.email, "primary": True, "verified": True},
    )
    return user, link.destination
