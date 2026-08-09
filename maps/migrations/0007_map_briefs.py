from django.db import migrations, models


def _seed_from_payload(payload):
    if not isinstance(payload, dict):
        return ""
    return str(payload.get("seed") or "").strip()


def _seed_generated_input(metadata, raw_input):
    if not isinstance(metadata, dict):
        return ""
    if metadata.get("generation_source") != "ai_seed":
        return ""
    return str(raw_input or "").strip()


def backfill_map_briefs(apps, schema_editor):
    ConceptMap = apps.get_model("maps", "ConceptMap")
    ConceptMapVersion = apps.get_model("maps", "ConceptMapVersion")
    MapGenerationJob = apps.get_model("maps", "MapGenerationJob")

    for version in ConceptMapVersion.objects.all().iterator():
        brief = _seed_generated_input(version.model_metadata, version.raw_input)
        if brief:
            ConceptMapVersion.objects.filter(pk=version.pk).update(brief=brief)

    creation_briefs = {}
    jobs = (
        MapGenerationJob.objects.filter(operation="create", concept_map__isnull=False)
        .order_by("created_at", "id")
        .values("concept_map_id", "input_payload")
    )
    for job in jobs.iterator():
        map_id = job["concept_map_id"]
        if map_id in creation_briefs:
            continue
        brief = _seed_from_payload(job["input_payload"])
        if brief:
            creation_briefs[map_id] = brief

    maps = ConceptMap.objects.select_related("latest_published_version").all()
    for concept_map in maps.iterator():
        brief = creation_briefs.get(concept_map.pk, "")
        if not brief:
            brief = _seed_generated_input(
                concept_map.draft_model_metadata,
                concept_map.draft_raw_input,
            )
        if not brief and concept_map.latest_published_version_id:
            brief = str(concept_map.latest_published_version.brief or "").strip()
        if brief:
            ConceptMap.objects.filter(pk=concept_map.pk).update(draft_brief=brief)


class Migration(migrations.Migration):
    dependencies = [
        ("maps", "0006_mapanchor_mapanchorevaluation_and_more"),
    ]

    operations = [
        migrations.AddField(
            model_name="conceptmap",
            name="draft_brief",
            field=models.TextField(blank=True, default=""),
            preserve_default=False,
        ),
        migrations.AddField(
            model_name="conceptmapversion",
            name="brief",
            field=models.TextField(blank=True, default=""),
            preserve_default=False,
        ),
        migrations.RunPython(backfill_map_briefs, migrations.RunPython.noop),
    ]
