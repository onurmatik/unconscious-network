from copy import deepcopy

from django.db import migrations


WEIGHTED_LAYOUT = "raw_cosine_weighted_smacof_v1"
RESTORED_LAYOUT = "set_centered_angular_mds_v1"
WEIGHTED_METADATA_KEYS = {
    "cluster_centering_applied",
    "cluster_distance_metric",
    "layout_weight_model",
    "layout_weight_distance_floor",
    "projection_iterations",
    "weighted_projection_stress",
}


def _geometry_for(embeddings, labels, metadata):
    from maps.geometry import MAX_CLUSTER_COUNT, build_semantic_geometry

    item_count = len(embeddings)
    clusters = metadata.get("clusters")
    labeled_count = len(clusters) if isinstance(clusters, list) and clusters else None
    requested_count = (
        labeled_count
        or metadata.get("cluster_count")
        or metadata.get("default_cluster_count")
        or min(3, item_count)
    )
    cluster_count = (
        requested_count
        if isinstance(requested_count, int)
        and not isinstance(requested_count, bool)
        and 1 <= requested_count <= min(MAX_CLUSTER_COUNT, item_count)
        else min(3, item_count)
    )
    return build_semantic_geometry(
        embeddings,
        labels,
        ids=[str(index) for index in range(item_count)],
        cluster_count=cluster_count,
    )


def _distance_payload(geometry):
    return [
        {
            "source": str(pair.source_index),
            "target": str(pair.target_index),
            "similarity": round(pair.raw_similarity, 6),
            "distance": round(pair.raw_distance, 6),
            "relative_similarity": round(pair.relative_similarity, 6),
            "layout_distance": round(pair.layout_distance, 6),
        }
        for pair in geometry.pairs
    ]


def _restore_metadata(metadata, geometry):
    restored = deepcopy(metadata) if isinstance(metadata, dict) else {}
    for key in WEIGHTED_METADATA_KEYS:
        restored.pop(key, None)
    restored.update(deepcopy(geometry.metadata))
    return restored


def _restore_graph(graph, geometry):
    restored = deepcopy(graph)
    nodes = restored.get("nodes")
    if not isinstance(nodes, list) or len(nodes) != len(geometry.points):
        raise RuntimeError("Stored semantic graph nodes do not match their embeddings.")
    for node, point in zip(nodes, geometry.points, strict=True):
        node["x"] = round(point.x, 6)
        node["y"] = round(point.y, 6)
        node["cluster"] = point.cluster_id
    restored["distances"] = _distance_payload(geometry)
    restored["meta"] = _restore_metadata(restored.get("meta"), geometry)
    return restored


def _uses_weighted_layout(graph):
    if not isinstance(graph, dict):
        return False
    metadata = graph.get("meta")
    if isinstance(metadata, dict) and metadata.get("layout_model") == WEIGHTED_LAYOUT:
        return True
    distances = graph.get("distances")
    return isinstance(distances, list) and any(
        isinstance(pair, dict) and "cluster_distance" in pair
        for pair in distances
    )


def restore_set_centered_layout(apps, schema_editor):
    ConceptMap = apps.get_model("maps", "ConceptMap")
    ConceptMapVersion = apps.get_model("maps", "ConceptMapVersion")
    ConceptNode = apps.get_model("maps", "ConceptNode")

    for concept_map in ConceptMap.objects.all().iterator():
        graph = concept_map.draft_graph_json
        if not _uses_weighted_layout(graph):
            continue
        records = deepcopy(concept_map.draft_node_records)
        if not isinstance(records, list) or len(records) < 2:
            raise RuntimeError(f"Map {concept_map.pk} has no stored draft embeddings.")
        geometry = _geometry_for(
            [record.get("embedding_vector") for record in records],
            [str(record.get("label") or "") for record in records],
            graph.get("meta") or {},
        )
        for record, point in zip(records, geometry.points, strict=True):
            projection = deepcopy(record.get("projection_metadata") or {})
            projection["x"] = round(point.x, 6)
            projection["y"] = round(point.y, 6)
            record["projection_metadata"] = projection
            record["cluster"] = point.cluster_id
        ConceptMap.objects.filter(pk=concept_map.pk).update(
            draft_graph_json=_restore_graph(graph, geometry),
            draft_model_metadata=_restore_metadata(
                concept_map.draft_model_metadata,
                geometry,
            ),
            draft_node_records=records,
        )

    for version in ConceptMapVersion.objects.all().iterator():
        graph = version.graph_json
        if not _uses_weighted_layout(graph):
            continue
        nodes = list(ConceptNode.objects.filter(version_id=version.pk).order_by("id"))
        if len(nodes) < 2:
            raise RuntimeError(f"Version {version.pk} has no stored embeddings.")
        geometry = _geometry_for(
            [node.embedding_vector for node in nodes],
            [node.label for node in nodes],
            graph.get("meta") or {},
        )
        for node, point in zip(nodes, geometry.points, strict=True):
            projection = deepcopy(node.projection_metadata or {})
            projection["x"] = round(point.x, 6)
            projection["y"] = round(point.y, 6)
            node.projection_metadata = projection
            node.cluster = point.cluster_id
        ConceptNode.objects.bulk_update(nodes, ["projection_metadata", "cluster"])
        ConceptMapVersion.objects.filter(pk=version.pk).update(
            graph_json=_restore_graph(graph, geometry),
            model_metadata=_restore_metadata(version.model_metadata, geometry),
        )


class Migration(migrations.Migration):
    dependencies = [
        ("maps", "0008_raw_cosine_weighted_smacof_layout"),
    ]

    operations = [
        migrations.RunPython(restore_set_centered_layout, migrations.RunPython.noop),
    ]
