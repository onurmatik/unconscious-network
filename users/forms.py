from django import forms
from django.contrib.auth.forms import UserCreationForm
from django.contrib.auth.models import User


class SignUpForm(UserCreationForm):
    display_name = forms.CharField(max_length=120, required=False)
    email = forms.EmailField(required=False)

    class Meta:
        model = User
        fields = ("username", "email", "display_name", "password1", "password2")
