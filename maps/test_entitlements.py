from unittest.mock import patch

from django.contrib.auth.models import User
from django.test import TestCase
from django.urls import reverse

from .entitlements import (
    ProRequiredError,
    attach_reservation_to_job,
    reserve_map_creation,
)
from .jobs import run_map_generation_job
from .models import ConceptMap, ConceptMapVersion, MapCreationReservation, MapGenerationJob
from .services import GraphInputError


class MapEntitlementTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="free-user", password="test-pass")
        self.other = User.objects.create_user(username="source-user", password="test-pass")
        self.client.force_login(self.user)

    @patch("maps.api.enqueue_map_generation_job")
    def test_first_free_generation_reserves_slot_and_parallel_request_is_blocked(self, enqueue_job):
        first = self.client.post(
            "/api/map-generation-jobs/",
            data={"seed": "cat, dog, fish", "anchor": ""},
            content_type="application/json",
        )
        second = self.client.post(
            "/api/map-generation-jobs/",
            data={"seed": "memory, dream, city", "anchor": ""},
            content_type="application/json",
        )

        self.assertEqual(first.status_code, 202)
        self.assertEqual(second.status_code, 402)
        self.assertEqual(second.json()["code"], "pro_required")
        self.assertEqual(second.json()["upgrade_url"], reverse("pro"))
        reservation = MapCreationReservation.objects.get(owner=self.user)
        self.assertEqual(str(reservation.job_id), first.json()["id"])
        enqueue_job.assert_called_once()

    @patch("maps.jobs.create_map_draft_from_seed", side_effect=GraphInputError("generation failed"))
    def test_failed_first_generation_releases_free_slot(self, _create_map):
        reservation = reserve_map_creation(self.user)
        job = MapGenerationJob.objects.create(
            owner=self.user,
            operation=MapGenerationJob.OPERATION_CREATE,
            input_payload={"seed": "cat, dog, fish", "anchor": ""},
        )
        attach_reservation_to_job(reservation, job)

        run_map_generation_job(job.id)

        job.refresh_from_db()
        self.assertEqual(job.status, MapGenerationJob.STATUS_FAILED)
        self.assertFalse(MapCreationReservation.objects.filter(owner=self.user).exists())
        self.assertIsNotNone(reserve_map_creation(self.user))

    def test_successful_first_generation_consumes_reservation_with_created_map(self):
        reservation = reserve_map_creation(self.user)
        job = MapGenerationJob.objects.create(
            owner=self.user,
            operation=MapGenerationJob.OPERATION_CREATE,
            input_payload={"seed": "cat, dog, fish", "anchor": ""},
        )
        attach_reservation_to_job(reservation, job)
        created_map = ConceptMap.objects.create(owner=self.user, draft_title="Created")

        with patch("maps.jobs.create_map_draft_from_seed", return_value=created_map):
            run_map_generation_job(job.id)

        reservation.refresh_from_db()
        self.assertEqual(reservation.concept_map, created_map)
        with self.assertRaises(ProRequiredError):
            reserve_map_creation(self.user)

    @patch("maps.api.enqueue_map_generation_job")
    def test_existing_free_map_blocks_new_map_but_not_existing_map_edits(self, enqueue_job):
        concept_map = ConceptMap.objects.create(owner=self.user, draft_title="Existing")

        blocked = self.client.post(
            "/api/map-generation-jobs/",
            data={"seed": "another map", "anchor": ""},
            content_type="application/json",
        )
        renamed = self.client.post(
            reverse("maps:update_draft", args=[concept_map.public_id]),
            data={"draft_action": "rename", "title": "Still editable"},
        )

        self.assertEqual(blocked.status_code, 402)
        self.assertEqual(renamed.status_code, 302)
        concept_map.refresh_from_db()
        self.assertEqual(concept_map.draft_title, "Still editable")
        enqueue_job.assert_not_called()

    def test_existing_free_map_blocks_html_and_api_forks(self):
        ConceptMap.objects.create(owner=self.user, draft_title="Existing")
        source = ConceptMap.objects.create(owner=self.other, draft_title="Source")
        version = ConceptMapVersion.objects.create(
            concept_map=source,
            version_number=1,
            title="Source",
            raw_input="memory\ndream",
            graph_json={},
        )

        html_response = self.client.post(
            reverse("maps:fork", args=[source.public_id, version.version_number])
        )
        api_response = self.client.post(
            f"/api/maps/{source.public_id}/versions/{version.version_number}/fork/"
        )

        self.assertRedirects(html_response, reverse("pro"))
        self.assertEqual(api_response.status_code, 402)
        self.assertEqual(ConceptMap.objects.filter(owner=self.user).count(), 1)

    @patch("maps.api.enqueue_map_generation_job")
    def test_pro_user_can_queue_unlimited_new_maps(self, enqueue_job):
        ConceptMap.objects.create(owner=self.user, draft_title="Existing")
        profile = self.user.profile
        profile.stripe_subscription_id = "sub_unconscious_pro"
        profile.stripe_product_id = "prod_unconscious_pro"
        profile.stripe_subscription_status = "active"
        profile.save(
            update_fields=[
                "stripe_subscription_id",
                "stripe_product_id",
                "stripe_subscription_status",
                "updated_at",
            ]
        )

        first = self.client.post(
            "/api/map-generation-jobs/",
            data={"seed": "second map", "anchor": ""},
            content_type="application/json",
        )
        second = self.client.post(
            "/api/map-generation-jobs/",
            data={"seed": "third map", "anchor": ""},
            content_type="application/json",
        )

        self.assertEqual(first.status_code, 202)
        self.assertEqual(second.status_code, 202)
        self.assertEqual(enqueue_job.call_count, 2)
        self.assertFalse(MapCreationReservation.objects.filter(owner=self.user).exists())

    def test_direct_parallel_reservation_is_rejected(self):
        reserve_map_creation(self.user)

        with self.assertRaises(ProRequiredError):
            reserve_map_creation(self.user)

    def test_limit_page_preserves_existing_maps_and_shows_upgrade(self):
        ConceptMap.objects.create(owner=self.user, draft_title="Existing")

        response = self.client.get(reverse("maps:new"))

        self.assertContains(response, "Free map used")
        self.assertContains(response, "Upgrade to Pro")
        self.assertNotContains(response, 'data-map-generation-form')
