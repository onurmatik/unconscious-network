import logging
from urllib.parse import urlencode

from allauth.account.adapter import DefaultAccountAdapter
from allauth.account.models import EmailAddress
from allauth.core.exceptions import ImmediateHttpResponse
from allauth.socialaccount.adapter import DefaultSocialAccountAdapter
from django.contrib.auth import get_user_model
from django.shortcuts import redirect
from django.urls import reverse

from .identity import new_internal_username


logger = logging.getLogger(__name__)


class UnconsciousAccountAdapter(DefaultAccountAdapter):
    def generate_unique_username(self, txts, regex=None):
        return new_internal_username()


class UnconsciousSocialAccountAdapter(DefaultSocialAccountAdapter):
    def authenticate_by_email(self, sociallogin):
        verified_emails = [
            address.email for address in sociallogin.email_addresses if address.verified
        ]
        for email in verified_emails:
            if not self.can_authenticate_by_email(sociallogin, email):
                continue
            User = get_user_model()
            user_ids = set(User.objects.filter(email__iexact=email).values_list("pk", flat=True))
            user_ids.update(
                EmailAddress.objects.filter(email__iexact=email).values_list("user_id", flat=True)
            )
            users = list(User.objects.filter(pk__in=user_ids).order_by("pk")[:2])
            if len(users) > 1:
                sociallogin._unconscious_duplicate_email = email
                return None
            if users:
                return users[0], email.lower()
        return None

    def pre_social_login(self, request, sociallogin):
        duplicate_email = getattr(sociallogin, "_unconscious_duplicate_email", "")
        if duplicate_email:
            logger.error("Google sign-in found multiple local users for one verified email")
            query = urlencode({"auth_error": "account-conflict"})
            raise ImmediateHttpResponse(redirect(f"{reverse('login')}?{query}"))

        matched_email = getattr(sociallogin, "_did_authenticate_by_email", "")
        if matched_email and sociallogin.user:
            EmailAddress.objects.filter(user=sociallogin.user, primary=True).exclude(
                email__iexact=matched_email
            ).update(primary=False)
            EmailAddress.objects.update_or_create(
                user=sociallogin.user,
                email__iexact=matched_email,
                defaults={
                    "email": matched_email.lower(),
                    "primary": True,
                    "verified": True,
                },
            )

        return super().pre_social_login(request, sociallogin)
