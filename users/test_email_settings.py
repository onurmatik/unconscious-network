import json
import os
import subprocess
import sys

from django.test import SimpleTestCase


class EmailSettingsTests(SimpleTestCase):
    def _settings_process(self, extra_env, *, debug=False):
        env = os.environ.copy()
        env.update(
            {
                "DJANGO_SETTINGS_MODULE": "unconscious.settings",
                "DEBUG": "true" if debug else "false",
                "DJANGO_SECRET_KEY": (
                    "test-only-secret-key-with-more-than-fifty-characters-123456789"
                ),
                "DJANGO_ALLOWED_HOSTS": "testserver",
                "DJANGO_EMAIL_BACKEND": "",
                "EMAIL_BACKEND": "",
                "AWS_SES_ACCESS_KEY_ID": "",
                "AWS_SES_SECRET_ACCESS_KEY": "",
                "AWS_SES_REGION_NAME": "",
                "AWS_ACCESS_KEY_ID": "",
                "AWS_SECRET_ACCESS_KEY": "",
                "AWS_DEFAULT_REGION": "",
                "AWS_SES_REGION_ENDPOINT": "",
                "DEFAULT_FROM_EMAIL": "",
                **extra_env,
            }
        )
        code = """
import json
import django
django.setup()
from django.conf import settings
print(json.dumps({
    "backend": settings.EMAIL_BACKEND,
    "access_key": settings.AWS_SES_ACCESS_KEY_ID,
    "region": settings.AWS_SES_REGION_NAME,
    "endpoint": settings.AWS_SES_REGION_ENDPOINT,
    "use_v2": settings.USE_SES_V2,
    "from_email": settings.DEFAULT_FROM_EMAIL,
}))
"""
        return subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )

    def test_local_email_backend_defaults_to_console(self):
        result = self._settings_process({}, debug=True)

        self.assertEqual(result.returncode, 0, result.stderr)
        configured = json.loads(result.stdout)
        self.assertEqual(
            configured["backend"],
            "django.core.mail.backends.console.EmailBackend",
        )
        self.assertEqual(
            configured["from_email"],
            "Unconscious Network <hello@unconscious.network>",
        )

    def test_production_email_backend_uses_ses_v2(self):
        result = self._settings_process(
            {
                "AWS_SES_ACCESS_KEY_ID": "ses-access-key",
                "AWS_SES_SECRET_ACCESS_KEY": "ses-secret-key",
                "AWS_SES_REGION_NAME": "eu-west-1",
            }
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        configured = json.loads(result.stdout)
        self.assertEqual(
            configured,
            {
                "backend": "django_ses.SESBackend",
                "access_key": "ses-access-key",
                "region": "eu-west-1",
                "endpoint": "email.eu-west-1.amazonaws.com",
                "use_v2": True,
                "from_email": "Unconscious Network <hello@unconscious.network>",
            },
        )

    def test_ses_specific_credentials_take_precedence_over_general_aws_credentials(self):
        result = self._settings_process(
            {
                "AWS_SES_ACCESS_KEY_ID": "ses-access-key",
                "AWS_SES_SECRET_ACCESS_KEY": "ses-secret-key",
                "AWS_SES_REGION_NAME": "eu-west-1",
                "AWS_ACCESS_KEY_ID": "general-access-key",
                "AWS_SECRET_ACCESS_KEY": "general-secret-key",
                "AWS_DEFAULT_REGION": "us-east-1",
            }
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        configured = json.loads(result.stdout)
        self.assertEqual(configured["access_key"], "ses-access-key")
        self.assertEqual(configured["region"], "eu-west-1")

    def test_production_ses_backend_fails_fast_without_credentials(self):
        result = self._settings_process({})

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("AWS_SES_ACCESS_KEY_ID", result.stderr)
        self.assertIn("AWS_SES_SECRET_ACCESS_KEY", result.stderr)
        self.assertIn("AWS_SES_REGION_NAME", result.stderr)
