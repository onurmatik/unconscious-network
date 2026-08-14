import uuid

from django.conf import settings
from django.db import models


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
    draft_brief = models.TextField(blank=True)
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
    error_code = models.CharField(max_length=64, blank=True)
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


class AgentMutationReceipt(models.Model):
    STATE_PENDING = "pending"
    STATE_COMPLETE = "complete"
    STATE_CHOICES = (
        (STATE_PENDING, "Pending"),
        (STATE_COMPLETE, "Complete"),
    )

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    owner = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="agent_mutation_receipts",
    )
    tool_name = models.CharField(max_length=64)
    idempotency_key = models.UUIDField()
    request_hash = models.CharField(max_length=64)
    state = models.CharField(max_length=12, choices=STATE_CHOICES, default=STATE_PENDING)
    response_data = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    completed_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=("owner", "tool_name", "idempotency_key"),
                name="unique_agent_mutation_idempotency_key",
            ),
        ]
        indexes = [
            models.Index(fields=("created_at",), name="maps_agentm_created_312857_idx"),
        ]

    def __str__(self):
        return f"{self.tool_name}: {self.idempotency_key}"


class ConceptMapVersion(models.Model):
    concept_map = models.ForeignKey(ConceptMap, on_delete=models.CASCADE, related_name="versions")
    version_number = models.PositiveIntegerField()
    title = models.CharField(max_length=180)
    brief = models.TextField(blank=True)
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


class MapAnchor(models.Model):
    VISIBILITY_PUBLIC = "public"
    VISIBILITY_PRIVATE = "private"
    VISIBILITY_CHOICES = (
        (VISIBILITY_PUBLIC, "Public"),
        (VISIBILITY_PRIVATE, "Private"),
    )

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    concept_map = models.ForeignKey(
        ConceptMap,
        on_delete=models.CASCADE,
        related_name="anchors",
    )
    creator = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="map_anchors",
    )
    label = models.CharField(max_length=180)
    normalized_label = models.CharField(max_length=180)
    context_text = models.TextField(blank=True)
    visibility = models.CharField(
        max_length=12,
        choices=VISIBILITY_CHOICES,
        default=VISIBILITY_PRIVATE,
    )
    is_default = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ("created_at", "id")
        constraints = [
            models.UniqueConstraint(
                fields=("concept_map", "creator", "normalized_label"),
                name="unique_map_anchor_per_creator_label",
            ),
            models.UniqueConstraint(
                fields=("concept_map",),
                condition=models.Q(is_default=True),
                name="unique_default_anchor_per_map",
            ),
            models.CheckConstraint(
                condition=models.Q(is_default=False) | models.Q(visibility="public"),
                name="default_map_anchor_must_be_public",
            ),
        ]
        indexes = [
            models.Index(fields=("concept_map", "visibility", "created_at")),
            models.Index(fields=("creator", "concept_map", "created_at")),
        ]

    def __str__(self):
        return f"{self.label} ({self.get_visibility_display()})"

    def save(self, *args, **kwargs):
        self.label = " ".join(str(self.label or "").strip().split())[:180]
        self.normalized_label = " ".join(self.label.split()).casefold()[:180]
        super().save(*args, **kwargs)


class MapAnchorEvaluation(models.Model):
    anchor = models.ForeignKey(
        MapAnchor,
        on_delete=models.CASCADE,
        related_name="evaluations",
    )
    version = models.ForeignKey(
        ConceptMapVersion,
        on_delete=models.CASCADE,
        related_name="anchor_evaluations",
        null=True,
        blank=True,
    )
    artifact_key = models.CharField(max_length=255)
    draft_revision = models.DateTimeField(null=True, blank=True)
    provider = models.CharField(max_length=32)
    model = models.CharField(max_length=180)
    dimensions = models.PositiveIntegerField(null=True, blank=True)
    node_overlay = models.JSONField(default=dict)
    metadata = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ("-updated_at",)
        constraints = [
            models.UniqueConstraint(
                fields=("anchor", "artifact_key"),
                name="unique_anchor_artifact_evaluation",
            ),
            models.CheckConstraint(
                condition=(
                    models.Q(version__isnull=False, draft_revision__isnull=True)
                    | models.Q(version__isnull=True, draft_revision__isnull=False)
                ),
                name="anchor_evaluation_has_one_artifact",
            ),
        ]
        indexes = [
            models.Index(fields=("version", "anchor")),
        ]

    def __str__(self):
        return f"{self.anchor.label}: {self.artifact_key}"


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
