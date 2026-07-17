from django.db import connection
from django.db.migrations.executor import MigrationExecutor
from django.test import TransactionTestCase


class PasswordlessHandleMigrationTests(TransactionTestCase):
    migrate_from = [
        ("account", "0009_emailaddress_unique_primary_email"),
        ("users", "0002_stripe_billing"),
    ]
    migrate_to = [
        ("account", "0009_emailaddress_unique_primary_email"),
        ("users", "0003_passwordless_handles"),
    ]

    def setUp(self):
        executor = MigrationExecutor(connection)
        executor.migrate(self.migrate_from)
        old_apps = executor.loader.project_state(self.migrate_from).apps
        self._seed_old_state(old_apps)

        executor = MigrationExecutor(connection)
        executor.migrate(self.migrate_to)
        self.apps = executor.loader.project_state(self.migrate_to).apps

    def tearDown(self):
        executor = MigrationExecutor(connection)
        executor.migrate(executor.loader.graph.leaf_nodes())
        super().tearDown()

    def _seed_old_state(self, apps):
        User = apps.get_model("auth", "User")
        UserProfile = apps.get_model("users", "UserProfile")

        first = User.objects.create(
            username="first-user",
            email="Owner@Example.com",
        )
        second = User.objects.create(
            username="second-user",
            email="second@example.com",
        )
        duplicate_one = User.objects.create(
            username="duplicate-one",
            email="duplicate@example.com",
        )
        duplicate_two = User.objects.create(
            username="duplicate-two",
            email="DUPLICATE@example.com",
        )
        UserProfile.objects.create(user=first, display_name="Dream Walker")
        UserProfile.objects.create(user=second, display_name="Dream Walker")
        UserProfile.objects.create(user=duplicate_one)
        UserProfile.objects.create(user=duplicate_two)

    def test_existing_profiles_receive_unique_handles_and_unique_emails_are_backfilled(self):
        User = self.apps.get_model("auth", "User")
        UserProfile = self.apps.get_model("users", "UserProfile")
        EmailAddress = self.apps.get_model("account", "EmailAddress")

        first = User.objects.get(username="first-user")
        second = User.objects.get(username="second-user")
        self.assertEqual(UserProfile.objects.get(user=first).handle, "dream-walker")
        self.assertEqual(UserProfile.objects.get(user=second).handle, "dream-walker-2")

        address = EmailAddress.objects.get(user=first)
        self.assertEqual(address.email, "owner@example.com")
        self.assertTrue(address.primary)
        self.assertFalse(address.verified)
        self.assertFalse(EmailAddress.objects.filter(email="duplicate@example.com").exists())
