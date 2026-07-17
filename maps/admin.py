from django.contrib import admin

from .models import (
    ConceptEdge,
    ConceptMap,
    ConceptMapVersion,
    ConceptNode,
    MapGenerationJob,
    MapCreationReservation,
    MapOfDaySelection,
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


@admin.register(MapOfDaySelection)
class MapOfDaySelectionAdmin(admin.ModelAdmin):
    list_display = ("date", "version", "created_at")
    list_filter = ("date",)
    search_fields = ("version__title", "version__concept_map__public_id")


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
