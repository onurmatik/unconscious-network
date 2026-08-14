import logging
from concurrent.futures import ThreadPoolExecutor
from uuid import UUID

import cohere
import openai
from django.conf import settings
from django.db import close_old_connections
from django.utils import timezone

from .entitlements import finalize_map_creation, release_job_reservation
from .models import MapCreationReservation, MapGenerationJob
from .services import (
    DraftRevisionError,
    GraphInputError,
    OpenAISetupError,
    create_map_draft,
    create_map_draft_from_seed,
    create_map_draft_from_sets,
    normalize_relationship_mode,
    parse_concepts,
    update_map_draft_from_sets,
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
        agent_source = job.input_payload.get("agent_source")
        if isinstance(agent_source, dict):
            expected_revision = str(job.input_payload.get("expected_revision") or "")
            if job.operation == MapGenerationJob.OPERATION_UPDATE:
                from .agent_contract import draft_revision

                if not job.concept_map_id or draft_revision(job.concept_map) != expected_revision:
                    _fail_job(
                        job_id,
                        "The draft changed before generation started. Reload it and try again.",
                        error_code="STALE_REVISION",
                    )
                    return
            concept_map = _run_agent_source(job, agent_source, progress_callback)
        elif job.operation == MapGenerationJob.OPERATION_CREATE:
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
            error_code="",
            error="",
            finished_at=finished_at,
            updated_at=finished_at,
        )
    except DraftRevisionError as exc:
        _fail_job(job_id, str(exc), error_code="STALE_REVISION")
        release_job_reservation(job_id)
    except GraphInputError as exc:
        _fail_job(job_id, str(exc), error_code="VALIDATION_ERROR")
        release_job_reservation(job_id)
    except OpenAISetupError as exc:
        _fail_job(job_id, str(exc), error_code="PROVIDER_UNAVAILABLE")
        release_job_reservation(job_id)
    except (openai.RateLimitError, cohere.TooManyRequestsError):
        _fail_job(
            job_id,
            "The AI provider is rate limited. Please try again shortly.",
            error_code="RATE_LIMITED",
        )
        release_job_reservation(job_id)
    except (
        openai.APIConnectionError,
        openai.APITimeoutError,
        cohere.GatewayTimeoutError,
        cohere.InternalServerError,
        cohere.ServiceUnavailableError,
    ):
        _fail_job(
            job_id,
            "The AI provider is temporarily unavailable.",
            error_code="PROVIDER_UNAVAILABLE",
        )
        release_job_reservation(job_id)
    except Exception:
        logger.exception("Map generation job %s failed unexpectedly.", job_id)
        _fail_job(
            job_id,
            "The map could not be generated. Please try again.",
            error_code="INTERNAL_ERROR",
        )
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


def _run_agent_source(job: MapGenerationJob, source: dict, progress_callback):
    kind = str(source.get("kind") or "")
    is_create = job.operation == MapGenerationJob.OPERATION_CREATE

    if kind == "brief":
        text = str(source.get("text") or "")
        if is_create:
            return create_map_draft_from_seed(
                job.owner,
                seed=text,
                progress_callback=progress_callback,
                treat_as_brief=True,
            )
        if not job.concept_map_id:
            raise GraphInputError("This draft generation job has no map.")
        return update_map_draft_from_seed(
            job.concept_map,
            seed=text,
            progress_callback=progress_callback,
            treat_as_brief=True,
            expected_draft_updated_at=job.concept_map.draft_updated_at,
        )

    if kind == "concepts":
        items = "\n".join(str(item) for item in source.get("items") or [])
        title = source.get("title")
        relationship_mode = normalize_relationship_mode(source.get("relationship_mode"))
        expand = bool(source.get("expand"))
        if is_create:
            return create_map_draft(
                job.owner,
                title=str(title or ""),
                raw_input=items,
                expand=expand,
                relationship_mode=relationship_mode,
            )
        if not job.concept_map_id:
            raise GraphInputError("This draft generation job has no map.")
        concept_map = update_map_draft_from_terms(
            job.concept_map,
            terms=parse_concepts(items),
            relationship_mode=relationship_mode,
            expand_with_ai=expand,
            progress_callback=progress_callback,
            expected_draft_updated_at=job.concept_map.draft_updated_at,
            title_override=str(title) if title is not None else None,
            clear_brief=True,
        )
        return concept_map

    if kind == "sets":
        sets = source.get("sets") or []
        title = source.get("title")
        relationship_mode = normalize_relationship_mode(source.get("relationship_mode"))
        if is_create:
            return create_map_draft_from_sets(
                job.owner,
                sets=sets,
                title=str(title or ""),
                relationship_mode=relationship_mode,
            )
        if not job.concept_map_id:
            raise GraphInputError("This draft generation job has no map.")
        return update_map_draft_from_sets(
            job.concept_map,
            sets=sets,
            title=str(title) if title is not None else None,
            relationship_mode=relationship_mode,
            expected_draft_updated_at=job.concept_map.draft_updated_at,
            clear_brief=True,
        )

    raise GraphInputError("Map source kind must be brief, concepts, or sets.")


def _fail_job(job_id: UUID, message: str, *, error_code: str = "VALIDATION_ERROR") -> None:
    finished_at = timezone.now()
    MapGenerationJob.objects.filter(id=job_id).update(
        status=MapGenerationJob.STATUS_FAILED,
        message="Generation failed.",
        error_code=error_code,
        error=message,
        finished_at=finished_at,
        updated_at=finished_at,
    )
