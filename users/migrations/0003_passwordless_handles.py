from collections import Counter

from django.core.validators import MinLengthValidator, RegexValidator
from django.db import migrations, models
from django.utils.text import slugify


def _handle_base(value):
    base = slugify(value or "", allow_unicode=False).lower().strip("-")[:30]
    if len(base) < 3:
        base = f"{base}-user".strip("-")[:30]
    return base if len(base) >= 3 else "explorer"


def populate_handles_and_email_addresses(apps, schema_editor):
    User = apps.get_model("auth", "User")
    UserProfile = apps.get_model("users", "UserProfile")
    EmailAddress = apps.get_model("account", "EmailAddress")

    used_handles = set()
    profiles = UserProfile.objects.select_related("user").order_by("pk")
    for profile in profiles:
        base = _handle_base(profile.display_name or profile.user.username)
        candidate = base
        suffix = 2
        while candidate in used_handles:
            ending = f"-{suffix}"
            candidate = f"{base[: 30 - len(ending)]}{ending}"
            suffix += 1
        profile.handle = candidate
        profile.save(update_fields=["handle"])
        used_handles.add(candidate)

    users_with_email = list(User.objects.exclude(email="").order_by("pk"))
    email_counts = Counter(user.email.strip().lower() for user in users_with_email)
    for user in users_with_email:
        email = user.email.strip().lower()
        if not email or email_counts[email] != 1:
            continue
        EmailAddress.objects.filter(user=user, primary=True).exclude(
            email__iexact=email
        ).update(primary=False)
        EmailAddress.objects.update_or_create(
            user=user,
            email__iexact=email,
            defaults={
                "email": email,
                "primary": True,
                "verified": False,
            },
        )


class Migration(migrations.Migration):
    dependencies = [
        ("account", "0009_emailaddress_unique_primary_email"),
        ("users", "0002_stripe_billing"),
    ]

    operations = [
        migrations.AddField(
            model_name="userprofile",
            name="handle",
            field=models.CharField(
                blank=True,
                max_length=30,
                null=True,
                unique=True,
                validators=[
                    MinLengthValidator(3),
                    RegexValidator(
                        message=(
                            "Use lowercase letters, numbers, and hyphens; "
                            "start and end with a letter or number."
                        ),
                        regex="^[a-z0-9](?:[a-z0-9-]*[a-z0-9])$",
                    ),
                ],
            ),
        ),
        migrations.RunPython(populate_handles_and_email_addresses, migrations.RunPython.noop),
    ]
