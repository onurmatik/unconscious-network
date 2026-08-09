import logging
from concurrent.futures import ThreadPoolExecutor
from uuid import UUID

from django.conf import settings
from django.db import close_old_connections
from django.utils import timezone

from .entitlements import finalize_map_creation, release_job_reservation
from .models import MapCreationReservation, MapGenerationJob
from .services import (
    GraphInputError,
    OpenAISetupError,
    create_map_draft_from_seed,
    normalize_relationship_mode,
    parse_concepts,
    update_map_draft_from_seed,
    update_map_draft_from_terms,
)


logger = logging.getLogger(__name__)
_executor = None


def _generation_executor() -> ThreadPoolExecutor:
    global _executor
    if _executor is None:
        _executor = ThreadPoolExecutor(
            max_workers=getattr(settings, "MAP_GENERATION_WORKERS", 2),
            thread_name_prefix="map-generation",
        )
    return _executor


def enqueue_map_generation_job(job_id: UUID) -> None:
    _generation_executor().submit(run_map_generation_job, job_id)


def run_map_generation_job(job_id: UUID) -> None:
    close_old_connections()
    now = timezone.now()
    claimed = MapGenerationJob.objects.filter(
        id=job_id,
        status=MapGenerationJob.STATUS_QUEUED,
    ).update(
        status=MapGenerationJob.STATUS_RUNNING,
        progress=5,
        message="Starting map generation...",
        started_at=now,
        updated_at=now,
    )
    if not claimed:
        close_old_connections()
        return

    try:
        job = MapGenerationJob.objects.select_related("owner", "concept_map").get(id=job_id)
        reservation = MapCreationReservation.objects.filter(job=job).first()
        progress_callback = _progress_callback(job_id)
        if job.operation == MapGenerationJob.OPERATION_CREATE:
            concept_map = create_map_draft_from_seed(
                job.owner,
                seed=str(job.input_payload.get("seed") or ""),
                anchor=job.input_payload.get("anchor"),
                progress_callback=progress_callback,
            )
        elif job.operation == MapGenerationJob.OPERATION_UPDATE and job.concept_map_id:
            if "brief" in job.input_payload:
                concept_map = update_map_draft_from_seed(
                    job.concept_map,
                    seed=str(job.input_payload.get("brief") or ""),
                    anchor=job.input_payload.get("anchor") if "anchor" in job.input_payload else None,
                    progress_callback=progress_callback,
                    treat_as_brief=True,
                )
            else:
                concept_map = update_map_draft_from_terms(
                    job.concept_map,
                    terms=parse_concepts(str(job.input_payload.get("items") or "")),
                    relationship_mode=normalize_relationship_mode(
                        job.concept_map.draft_model_metadata.get("relationship_mode")
                    ),
                    expand_with_ai=bool(job.input_payload.get("expand")),
                    anchor=job.input_payload.get("anchor") if "anchor" in job.input_payload else None,
                    progress_callback=progress_callback,
                )
        else:
            raise GraphInputError("This map generation job is invalid.")

        finalize_map_creation(reservation, concept_map)
        finished_at = timezone.now()
        MapGenerationJob.objects.filter(id=job_id).update(
            concept_map=concept_map,
            status=MapGenerationJob.STATUS_SUCCEEDED,
            progress=100,
            message="Draft ready.",
            error="",
            finished_at=finished_at,
            updated_at=finished_at,
        )
    except (GraphInputError, OpenAISetupError) as exc:
        _fail_job(job_id, str(exc))
        release_job_reservation(job_id)
    except Exception:
        logger.exception("Map generation job %s failed unexpectedly.", job_id)
        _fail_job(job_id, "The map could not be generated. Please try again.")
        release_job_reservation(job_id)
    finally:
        close_old_connections()


def _progress_callback(job_id: UUID):
    def report(progress: int, message: str) -> None:
        now = timezone.now()
        MapGenerationJob.objects.filter(
            id=job_id,
            status=MapGenerationJob.STATUS_RUNNING,
        ).update(
            progress=max(5, min(int(progress), 99)),
            message=message[:240],
            updated_at=now,
        )

    return report


def _fail_job(job_id: UUID, message: str) -> None:
    finished_at = timezone.now()
    MapGenerationJob.objects.filter(id=job_id).update(
        status=MapGenerationJob.STATUS_FAILED,
        message="Generation failed.",
        error=message,
        finished_at=finished_at,
        updated_at=finished_at,
    )
