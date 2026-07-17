from django.urls import path

from . import auth, views

app_name = "users"

urlpatterns = [
    path("signup/", auth.signup_view, name="signup"),
    path("google/start/", auth.google_start, name="google_start"),
    path("magic-link/", auth.UnconsciousSesameLoginView.as_view(), name="magic_login"),
    path("profile/handle/", auth.handle_setup, name="handle_setup"),
    path("billing/checkout/", views.checkout, name="checkout"),
    path("billing/portal/", views.portal, name="portal"),
    path("billing/webhook/", views.stripe_webhook, name="stripe_webhook"),
]
