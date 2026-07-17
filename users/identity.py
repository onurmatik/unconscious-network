from django.contrib.auth import get_user_model
from django.utils.crypto import get_random_string


INTERNAL_USERNAME_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789"


def new_internal_username():
    User = get_user_model()
    while True:
        candidate = "user-" + get_random_string(24, INTERNAL_USERNAME_ALPHABET)
        if not User.objects.filter(username=candidate).exists():
            return candidate
