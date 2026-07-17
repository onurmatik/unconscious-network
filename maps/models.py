import uuid

from django.conf import settings
from django.db import models
from django.utils import timezone


class ConceptMap(models.Model):
    public_id = models.UUIDField(default=uuid.uuid4, unique=True, db_index=True, editable=False)
    owner = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="concept_maps",
    )
    forked_from_version = models.ForeignKey(
        "ConceptMapVersion",
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="forks",
    )
    latest_published_version = models.ForeignKey(
        "ConceptMapVersion",
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="+",
    )
    draft_title = models.CharField(max_length=180, blank=True)
    draft_raw_input = models.TextField(blank=True)
    draft_expand = models.BooleanField(default=False)
    draft_model_metadata = models.JSONField(default=dict, blank=True)
    draft_graph_json = models.JSONField(null=True, blank=True)
    draft_node_records = models.JSONField(default=list, blank=True)
    draft_edge_records = models.JSONField(default=list, blank=True)
    draft_updated_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ("-updated_at",)

    def __str__(self):
        return self.current_title

    @property
    def current_title(self):
        if self.draft_title:
            return self.draft_title
        if self.latest_published_version_id:
            return self.latest_published_version.title
        return "Untitled map"

    @property
    def has_unpublished_changes(self):
        if not self.draft_graph_json:
            return False
        if not self.latest_published_version_id:
            return True
        if not self.draft_updated_at:
            return False
        return self.draft_updated_at > self.latest_published_version.published_at


class MapGenerationJob(models.Model):
    OPERATION_CREATE = "create"
    OPERATION_UPDATE = "update"
    OPERATION_CHOICES = (
        (OPERATION_CREATE, "Create map"),
        (OPERATION_UPDATE, "Update draft"),
    )

    STATUS_QUEUED = "queued"
    STATUS_RUNNING = "running"
    STATUS_SUCCEEDED = "succeeded"
    STATUS_FAILED = "failed"
    STATUS_CHOICES = (
        (STATUS_QUEUED, "Queued"),
        (STATUS_RUNNING, "Running"),
        (STATUS_SUCCEEDED, "Succeeded"),
        (STATUS_FAILED, "Failed"),
    )

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    owner = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="map_generation_jobs",
    )
    concept_map = models.ForeignKey(
        ConceptMap,
        on_delete=models.CASCADE,
        related_name="generation_jobs",
        null=True,
        blank=True,
    )
    operation = models.CharField(max_length=12, choices=OPERATION_CHOICES)
    status = models.CharField(max_length=12, choices=STATUS_CHOICES, default=STATUS_QUEUED)
    progress = models.PositiveSmallIntegerField(default=0)
    message = models.CharField(max_length=240, default="Waiting to start...")
    input_payload = models.JSONField(default=dict)
    error = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ("-created_at",)
        indexes = [
            models.Index(fields=("owner", "status", "created_at")),
        ]

    def __str__(self):
        return f"{self.get_operation_display()} ({self.status})"


class MapCreationReservation(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    owner = models.OneToOneField(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="map_creation_reservation",
    )
    job = models.OneToOneField(
        MapGenerationJob,
        on_delete=models.CASCADE,
        related_name="creation_reservation",
        null=True,
        blank=True,
    )
    concept_map = models.OneToOneField(
        ConceptMap,
        on_delete=models.CASCADE,
        related_name="creation_reservation",
        null=True,
        blank=True,
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        state = "consumed" if self.concept_map_id else "reserved"
        return f"{self.owner}: {state}"


class ConceptMapVersion(models.Model):
    concept_map = models.ForeignKey(ConceptMap, on_delete=models.CASCADE, related_name="versions")
    version_number = models.PositiveIntegerField()
    title = models.CharField(max_length=180)
    raw_input = models.TextField()
    expand = models.BooleanField(default=False)
    model_metadata = models.JSONField(default=dict, blank=True)
    graph_json = models.JSONField(default=dict)
    published_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ("-published_at",)
        constraints = [
            models.UniqueConstraint(
                fields=("concept_map", "version_number"),
                name="unique_map_version_number",
            )
        ]

    def __str__(self):
        return f"{self.title} v{self.version_number}"

    @property
    def owner(self):
        return self.concept_map.owner


class ConceptNode(models.Model):
    SOURCE_USER = "user"
    SOURCE_AI_EXPANDED = "ai_expanded"
    SOURCE_CHOICES = (
        (SOURCE_USER, "User"),
        (SOURCE_AI_EXPANDED, "AI expanded"),
    )

    version = models.ForeignKey(ConceptMapVersion, on_delete=models.CASCADE, related_name="nodes")
    label = models.CharField(max_length=180)
    normalized_label = models.CharField(max_length=180)
    source_type = models.CharField(max_length=20, choices=SOURCE_CHOICES)
    embedding_vector = models.JSONField(default=list)
    projection_metadata = models.JSONField(default=dict, blank=True)
    cluster = models.PositiveIntegerField(default=0)

    class Meta:
        ordering = ("id",)
        indexes = [
            models.Index(fields=("version", "normalized_label")),
        ]

    def __str__(self):
        return self.label


class ConceptEdge(models.Model):
    version = models.ForeignKey(ConceptMapVersion, on_delete=models.CASCADE, related_name="edges")
    source = models.ForeignKey(
        ConceptNode,
        on_delete=models.CASCADE,
        related_name="outgoing_edges",
    )
    target = models.ForeignKey(
        ConceptNode,
        on_delete=models.CASCADE,
        related_name="incoming_edges",
    )
    similarity = models.FloatField()
    weight = models.FloatField()

    class Meta:
        ordering = ("-similarity",)
        constraints = [
            models.UniqueConstraint(
                fields=("version", "source", "target"),
                name="unique_version_edge",
            )
        ]

    def __str__(self):
        return f"{self.source} -> {self.target} ({self.similarity:.3f})"


class MapOfDaySelection(models.Model):
    date = models.DateField(default=timezone.localdate, unique=True)
    version = models.ForeignKey(
        ConceptMapVersion,
        on_delete=models.CASCADE,
        related_name="map_of_day_selections",
    )
    note = models.CharField(max_length=240, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ("-date",)

    def __str__(self):
        return f"{self.date}: {self.version}"
