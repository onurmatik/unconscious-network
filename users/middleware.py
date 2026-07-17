from urllib.parse import urlencode

from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import redirect
from django.urls import reverse


class UserHandleMiddleware:
    EXEMPT_PREFIXES = ("/accounts/", "/static/", "/media/")

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        user = request.user
        exempt_prefixes = (f"/{settings.ADMIN_URL}", *self.EXEMPT_PREFIXES)
        if (
            user.is_authenticated
            and not any(request.path_info.startswith(prefix) for prefix in exempt_prefixes)
            and not user.has_usable_password()
            and not user.profile.handle
        ):
            if request.path_info.startswith("/api/"):
                return JsonResponse(
                    {"detail": "Choose a public handle to continue.", "code": "handle_required"},
                    status=403,
                )
            destination = (
                request.get_full_path()
                if request.method in {"GET", "HEAD"}
                else reverse("maps:index")
            )
            setup_url = reverse("users:handle_setup")
            return redirect(f"{setup_url}?{urlencode({'next': destination})}")
        return self.get_response(request)
