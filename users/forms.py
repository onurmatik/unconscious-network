import re

from django import forms


HANDLE_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9-]*[a-z0-9])$")


class HandleForm(forms.Form):
    handle = forms.CharField(min_length=3, max_length=30)

    def __init__(self, *args, profile, **kwargs):
        super().__init__(*args, **kwargs)
        self.profile = profile

    def clean_handle(self):
        handle = self.cleaned_data["handle"].strip().lower().removeprefix("@")
        if not HANDLE_PATTERN.fullmatch(handle):
            raise forms.ValidationError(
                "Use 3–30 lowercase letters, numbers, or hyphens. "
                "Start and end with a letter or number."
            )
        if type(self.profile).objects.exclude(pk=self.profile.pk).filter(handle=handle).exists():
            raise forms.ValidationError("That handle is already taken.")
        return handle
