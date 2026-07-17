from django.contrib import admin

from .models import ProcessedStripeEvent, UserProfile


@admin.register(UserProfile)
class UserProfileAdmin(admin.ModelAdmin):
    list_display = (
        "user",
        "handle",
        "display_name",
        "plan",
        "stripe_subscription_status",
        "created_at",
    )
    list_filter = ("stripe_subscription_status", "stripe_cancel_at_period_end")
    search_fields = ("user__username", "user__email", "handle", "display_name")

    @admin.display(description="Plan")
    def plan(self, obj):
        return "Pro" if obj.has_pro_access else "Free"


@admin.register(ProcessedStripeEvent)
class ProcessedStripeEventAdmin(admin.ModelAdmin):
    list_display = ("event_id", "event_type", "processed_at")
    search_fields = ("event_id", "event_type")
    readonly_fields = ("event_id", "event_type", "processed_at")
