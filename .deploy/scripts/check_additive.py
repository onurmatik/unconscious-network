"""Run in the staged Django shell before an app-only release."""

from django.conf import settings
from django.db import connection, migrations
from django.db.migrations.executor import MigrationExecutor


if not (settings.TURNSTILE_REQUIRED and settings.TURNSTILE_SITEKEY and settings.TURNSTILE_SECRETKEY):
    raise RuntimeError("Production Turnstile configuration is incomplete")

executor = MigrationExecutor(connection)
for migration, backwards in executor.migration_plan(executor.loader.graph.leaf_nodes()):
    if backwards or any(not isinstance(op, migrations.CreateModel) for op in migration.operations):
        raise RuntimeError(f"App-only release cannot apply {migration}")
    print(f"Additive migration: {migration}")
