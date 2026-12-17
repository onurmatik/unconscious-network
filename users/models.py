from django.conf import settings
from django.core.validators import MinLengthValidator, RegexValidator
from django.db import models


class MagicLink(models.Model):
    """At most one outstanding link per normalized address."""

    email = models.EmailField(unique=True)
    token_hash = models.CharField(max_length=64, unique=True)
    issued_for = models.ForeignKey(settings.AUTH_USER_MODEL, null=True, on_delete=models.CASCADE)
    destination = models.TextField()
    expires_at = models.DateTimeField(db_index=True)


class MagicLinkThrottle(models.Model):
    """A bounded, rolling window shared by all application workers."""

    key = models.CharField(max_length=64, primary_key=True)
    attempts = models.JSONField(default=list)
    expires_at = models.DateTimeField(db_index=True)


class UserProfile(models.Model):
    PRO_ACCESS_STATUSES = frozenset({"active", "trialing", "past_due"})

    user = models.OneToOneField(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="profile",
    )
    handle = models.CharField(
        max_length=30,
        null=True,
        blank=True,
        unique=True,
        validators=[
            MinLengthValidator(3),
            RegexValidator(
                regex=r"^[a-z0-9](?:[a-z0-9-]*[a-z0-9])$",
                message=(
                    "Use lowercase letters, numbers, and hyphens; "
                    "start and end with a letter or number."
                ),
            ),
        ],
    )
    display_name = models.CharField(max_length=120, blank=True)
    bio = models.TextField(blank=True)
    stripe_customer_id = models.CharField(max_length=255, null=True, blank=True, unique=True)
    stripe_subscription_id = models.CharField(max_length=255, null=True, blank=True, unique=True)
    stripe_subscription_status = models.CharField(max_length=32, blank=True)
    stripe_product_id = models.CharField(max_length=255, blank=True)
    stripe_price_id = models.CharField(max_length=255, blank=True)
    stripe_current_period_end = models.DateTimeField(null=True, blank=True)
    stripe_cancel_at_period_end = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return self.public_name

    @property
    def public_name(self):
        return self.handle or self.display_name or "explorer"

    def save(self, *args, **kwargs):
        if self.handle:
            self.handle = self.handle.strip().lower()
        super().save(*args, **kwargs)

    @property
    def has_pro_access(self):
        return bool(
            self.stripe_subscription_id
            and self.stripe_product_id
            and self.stripe_subscription_status in self.PRO_ACCESS_STATUSES
        )


class ProcessedStripeEvent(models.Model):
    event_id = models.CharField(max_length=255, unique=True)
    event_type = models.CharField(max_length=120)
    processed_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ("-processed_at",)

    def __str__(self):
        return f"{self.event_type}: {self.event_id}"
