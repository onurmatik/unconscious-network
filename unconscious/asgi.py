"""
ASGI config for unconscious project.

It exposes the ASGI callable as a module-level variable named ``application``.

For more information on this file, see
https://docs.djangoproject.com/en/6.0/howto/deployment/asgi/
"""

import os

from django.core.asgi import get_asgi_application

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'unconscious.settings')

django_application = get_asgi_application()

from unconscious.mcp_oauth.asgi import create_application  # noqa: E402


application = create_application(django_application)
