from django.conf import settings
from django.db import models


class UserProfile(models.Model):
    PRO_ACCESS_STATUSES = frozenset({"active", "trialing", "past_due"})

    user = models.OneToOneField(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="profile",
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
        return self.display_name or self.user.get_username()

    @property
    def has_pro_access(self):
        configured_product_id = getattr(settings, "STRIPE_PRO_PRODUCT_ID", "")
        return bool(
            configured_product_id
            and self.stripe_product_id == configured_product_id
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
