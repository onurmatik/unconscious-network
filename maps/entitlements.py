from datetime import timedelta

from django.db import IntegrityError, transaction
from django.utils import timezone

from .models import ConceptMap, MapCreationReservation, MapGenerationJob


FREE_MAP_LIMIT = 1
STALE_RESERVATION_AGE = timedelta(hours=1)


class ProRequiredError(Exception):
    pass


def _profile_has_pro_access(user) -> bool:
    return bool(user.profile.has_pro_access)


def entitlement_snapshot(user) -> dict:
    if not user.is_authenticated:
        return {
            "is_authenticated": False,
            "is_pro": False,
            "map_count": 0,
            "map_limit": FREE_MAP_LIMIT,
            "can_create_map": False,
            "has_active_reservation": False,
        }

    is_pro = _profile_has_pro_access(user)
    map_count = ConceptMap.objects.filter(owner=user).count()
    reservation = (
        MapCreationReservation.objects.filter(owner=user)
        .select_related("job", "concept_map")
        .first()
    )
    has_active_reservation = bool(reservation and not reservation.concept_map_id)
    return {
        "is_authenticated": True,
        "is_pro": is_pro,
        "map_count": map_count,
        "map_limit": FREE_MAP_LIMIT,
        "can_create_map": is_pro or (map_count < FREE_MAP_LIMIT and not has_active_reservation),
        "has_active_reservation": has_active_reservation,
    }


def reserve_map_creation(user) -> MapCreationReservation | None:
    if _profile_has_pro_access(user):
        return None
    if ConceptMap.objects.filter(owner=user).exists():
        raise ProRequiredError("Your free plan includes one map. Upgrade to Pro to create more.")

    _release_stale_reservation(user)
    try:
        with transaction.atomic():
            return MapCreationReservation.objects.create(owner=user)
    except IntegrityError as exc:
        raise ProRequiredError("A map is already being generated for this account.") from exc


def attach_reservation_to_job(
    reservation: MapCreationReservation | None,
    job: MapGenerationJob,
) -> None:
    if reservation is None:
        return
    reservation.job = job
    reservation.save(update_fields=["job", "updated_at"])


def finalize_map_creation(
    reservation: MapCreationReservation | None,
    concept_map: ConceptMap,
) -> None:
    if reservation is None:
        return
    reservation.concept_map = concept_map
    reservation.save(update_fields=["concept_map", "updated_at"])


def release_map_creation(reservation: MapCreationReservation | None) -> None:
    if reservation is not None and not reservation.concept_map_id:
        reservation.delete()


def release_job_reservation(job_id) -> None:
    reservation = MapCreationReservation.objects.filter(job_id=job_id, concept_map__isnull=True).first()
    release_map_creation(reservation)


def create_with_entitlement(user, creator):
    reservation = reserve_map_creation(user)
    try:
        concept_map = creator()
    except Exception:
        release_map_creation(reservation)
        raise
    finalize_map_creation(reservation, concept_map)
    return concept_map


def _release_stale_reservation(user) -> None:
    reservation = (
        MapCreationReservation.objects.filter(owner=user, concept_map__isnull=True)
        .select_related("job")
        .first()
    )
    if reservation is None:
        return
    if reservation.job_id:
        if reservation.job.status == MapGenerationJob.STATUS_FAILED:
            reservation.delete()
        elif (
            reservation.job.status == MapGenerationJob.STATUS_SUCCEEDED
            and reservation.job.concept_map_id
        ):
            reservation.concept_map_id = reservation.job.concept_map_id
            reservation.save(update_fields=["concept_map", "updated_at"])
        return
    if reservation.updated_at <= timezone.now() - STALE_RESERVATION_AGE:
        reservation.delete()
