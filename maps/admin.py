from django.contrib import admin

from .models import (
    ConceptEdge,
    ConceptMap,
    ConceptMapVersion,
    ConceptNode,
    MapGenerationJob,
    MapCreationReservation,
    MapAnchor,
    MapAnchorEvaluation,
)


class ConceptNodeInline(admin.TabularInline):
    model = ConceptNode
    extra = 0
    fields = ("label", "source_type", "cluster")
    readonly_fields = ("label", "source_type", "cluster")
    can_delete = False


class ConceptEdgeInline(admin.TabularInline):
    model = ConceptEdge
    extra = 0
    fields = ("source", "target", "similarity", "weight")
    readonly_fields = ("source", "target", "similarity", "weight")
    can_delete = False


@admin.register(ConceptMap)
class ConceptMapAdmin(admin.ModelAdmin):
    list_display = ("public_id", "current_title", "owner", "latest_published_version", "updated_at")
    list_filter = ("draft_expand", "created_at")
    search_fields = ("public_id", "draft_title", "owner__username")
    readonly_fields = ("public_id", "created_at", "updated_at")


@admin.register(ConceptMapVersion)
class ConceptMapVersionAdmin(admin.ModelAdmin):
    list_display = ("title", "concept_map", "version_number", "owner", "published_at")
    list_filter = ("expand", "published_at")
    search_fields = ("title", "concept_map__public_id", "concept_map__owner__username")
    readonly_fields = ("published_at",)
    inlines = (ConceptNodeInline, ConceptEdgeInline)


@admin.register(ConceptNode)
class ConceptNodeAdmin(admin.ModelAdmin):
    list_display = ("label", "version", "source_type", "cluster")
    list_filter = ("source_type", "cluster")
    search_fields = ("label", "normalized_label")


@admin.register(ConceptEdge)
class ConceptEdgeAdmin(admin.ModelAdmin):
    list_display = ("version", "source", "target", "similarity", "weight")
    list_filter = ("version",)


@admin.register(MapAnchor)
class MapAnchorAdmin(admin.ModelAdmin):
    list_display = ("label", "concept_map", "creator", "visibility", "is_default", "created_at")
    list_filter = ("visibility", "is_default", "created_at")
    search_fields = ("label", "normalized_label", "concept_map__public_id", "creator__username")
    readonly_fields = ("id", "created_at", "updated_at")


@admin.register(MapAnchorEvaluation)
class MapAnchorEvaluationAdmin(admin.ModelAdmin):
    list_display = ("anchor", "artifact_key", "provider", "model", "updated_at")
    search_fields = ("anchor__label", "artifact_key", "model")
    readonly_fields = (
        "anchor",
        "version",
        "artifact_key",
        "draft_revision",
        "provider",
        "model",
        "dimensions",
        "node_overlay",
        "metadata",
        "created_at",
        "updated_at",
    )


@admin.register(MapGenerationJob)
class MapGenerationJobAdmin(admin.ModelAdmin):
    list_display = ("id", "operation", "status", "progress", "owner", "concept_map", "created_at")
    list_filter = ("operation", "status", "created_at")
    search_fields = ("id", "owner__username", "concept_map__public_id")
    readonly_fields = (
        "id",
        "owner",
        "concept_map",
        "operation",
        "status",
        "progress",
        "message",
        "input_payload",
        "error",
        "created_at",
        "started_at",
        "finished_at",
        "updated_at",
    )


@admin.register(MapCreationReservation)
class MapCreationReservationAdmin(admin.ModelAdmin):
    list_display = ("id", "owner", "job", "concept_map", "created_at")
    search_fields = ("id", "owner__username", "job__id", "concept_map__public_id")
    readonly_fields = ("id", "owner", "job", "concept_map", "created_at", "updated_at")
