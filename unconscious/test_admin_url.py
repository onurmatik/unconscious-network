import json
import os
import subprocess
import sys

from django.test import SimpleTestCase


class AdminUrlSettingsTests(SimpleTestCase):
    def test_admin_url_is_configurable_and_normalized(self):
        env = os.environ.copy()
        env.update(
            {
                "DJANGO_SETTINGS_MODULE": "unconscious.settings",
                "DJANGO_ADMIN_URL": "/un-admin/",
                "DJANGO_STATIC_URL": "/assets/",
            }
        )
        code = """
import json
import django
django.setup()
from django.conf import settings
from django.urls import Resolver404, resolve

try:
    resolve('/admin/')
except Resolver404:
    legacy_admin_resolves = False
else:
    legacy_admin_resolves = True

print(json.dumps({
    'admin_url': settings.ADMIN_URL,
    'static_url': settings.STATIC_URL,
    'admin_app': resolve('/un-admin/').app_name,
    'legacy_admin_resolves': legacy_admin_resolves,
}))
"""

        result = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            json.loads(result.stdout),
            {
                "admin_url": "un-admin/",
                "static_url": "/assets/",
                "admin_app": "admin",
                "legacy_admin_resolves": False,
            },
        )
