import json
import os
import subprocess
import sys
from pathlib import Path

from django.test import SimpleTestCase


class DatabaseSettingsTests(SimpleTestCase):
    def _database_settings(self, database_url=None):
        env = os.environ.copy()
        env.pop("DATABASE_URL", None)
        env["DJANGO_SETTINGS_MODULE"] = "unconscious.settings"
        if database_url is not None:
            env["DATABASE_URL"] = database_url

        code = """
import json
import django
django.setup()
from django.conf import settings
database = settings.DATABASES["default"]
print(json.dumps({
    "engine": database["ENGINE"],
    "name": str(database["NAME"]),
    "user": database.get("USER", ""),
    "host": database.get("HOST", ""),
    "port": database.get("PORT", ""),
}))
"""
        return subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )

    def test_database_url_defaults_to_project_sqlite_database(self):
        result = self._database_settings()

        self.assertEqual(result.returncode, 0, result.stderr)
        configured = json.loads(result.stdout)
        self.assertEqual(configured["engine"], "django.db.backends.sqlite3")
        self.assertEqual(
            configured["name"],
            str(Path(__file__).resolve().parent.parent / "db.sqlite3"),
        )
        self.assertEqual(configured["user"], "")
        self.assertEqual(configured["host"], "")
        self.assertEqual(configured["port"], "")

    def test_database_url_configures_postgresql_connection(self):
        result = self._database_settings(
            "postgresql://unconsciousnetwork_app:test-password@127.0.0.1:5432/"
            "unconsciousnetwork"
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            json.loads(result.stdout),
            {
                "engine": "django.db.backends.postgresql",
                "name": "unconsciousnetwork",
                "user": "unconsciousnetwork_app",
                "host": "127.0.0.1",
                "port": 5432,
            },
        )
