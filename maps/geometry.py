"""Language-agnostic semantic geometry for a set of embedding vectors.

The module deliberately depends only on the Python standard library.  Labels
are treated as opaque display values: all semantic decisions are made from the
embedding geometry, never from language-specific string rules.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence, TypeAlias


GeometryId: TypeAlias = str | int

_EPSILON = 1e-12
_CENTERING_MIN_ITEMS = 4
_DISPLAY_MAX_RADIUS = 0.52
_SMACOF_WEIGHT_DISTANCE_FLOOR = 0.05
_SMACOF_MAX_ITERATIONS = 240
_SMACOF_RELATIVE_TOLERANCE = 1e-9
MAX_CLUSTER_COUNT = 6
# Homogeneous concept sets naturally have modest absolute silhouette values:
# the common set meaning has already been removed and the remaining facets can
# overlap.  The threshold is calibrated against the repository's animal,
# music, and abstract-concept maps; 0.08 rejects equidistant noise while still
# exposing stable, useful substructure in those real sets.
_MIN_CLUSTER_SILHOUETTE = 0.08


class GeometryInputError(ValueError):
    """Raised when labels, ids, or embedding vectors cannot form geometry."""


@dataclass(frozen=True)
class GeometryPoint:
    index: int
    id: GeometryId
    label: str
    x: float
    y: float
    cluster_id: int

    def as_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "id": self.id,
            "label": self.label,
            "x": self.x,
            "y": self.y,
            "cluster_id": self.cluster_id,
        }


@dataclass(frozen=True)
class PairGeometry:
    source_index: int
    target_index: int
    source_id: GeometryId
    target_id: GeometryId
    raw_similarity: float
    raw_distance: float
    relative_similarity: float
    cluster_distance: float
    layout_distance: float

    @property
    def similarity(self) -> float:
        """Compatibility alias for the raw cosine similarity."""

        return self.raw_similarity

    @property
    def distance(self) -> float:
        """Compatibility alias for the raw cosine distance."""

        return self.raw_distance

    def as_dict(self) -> dict[str, object]:
        return {
            "source_index": self.source_index,
            "target_index": self.target_index,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "similarity": self.raw_similarity,
            "distance": self.raw_distance,
            "raw_similarity": self.raw_similarity,
            "raw_distance": self.raw_distance,
            "relative_similarity": self.relative_similarity,
            "cluster_distance": self.cluster_distance,
            "layout_distance": self.layout_distance,
        }


@dataclass(frozen=True)
class ClusterSummary:
    id: int
    exemplar_id: GeometryId
    exemplar_label: str
    representative_ids: tuple[GeometryId, ...]
    representative_labels: tuple[str, ...]
    member_ids: tuple[GeometryId, ...]
    member_labels: tuple[str, ...]
    size: int

    def as_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "exemplar_id": self.exemplar_id,
            "exemplar_label": self.exemplar_label,
            "representative_ids": list(self.representative_ids),
            "representative_labels": list(self.representative_labels),
            "member_ids": list(self.member_ids),
            "member_labels": list(self.member_labels),
            "size": self.size,
        }


@dataclass(frozen=True)
class SemanticGeometryResult:
    points: tuple[GeometryPoint, ...]
    pairs: tuple[PairGeometry, ...]
    clusters: tuple[ClusterSummary, ...]
    metadata: dict[str, object]

    def as_dict(self) -> dict[str, object]:
        return {
            "points": [point.as_dict() for point in self.points],
            "pairs": [pair.as_dict() for pair in self.pairs],
            "clusters": [cluster.as_dict() for cluster in self.clusters],
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class _Item:
    original_index: int
    id: GeometryId
    label: str
    vector: tuple[float, ...]


def build_semantic_geometry(
    embeddings: Sequence[Sequence[float]],
    labels: Sequence[str],
    *,
    ids: Sequence[GeometryId] | None = None,
    cluster_count: int | None = None,
) -> SemanticGeometryResult:
    """Build relative distances, a 2D projection, and geometric clusters.

    Inputs are reordered internally by a stable, content-derived key so that
    projection orientation, cluster ids, and exemplars do not depend on caller
    order.  Results are returned in caller order and retain caller indices.
    When ``cluster_count`` is supplied, the deterministic average-linkage
    hierarchy is cut at exactly that count instead of using silhouette selection.
    """

    return _build_semantic_geometry_results(
        embeddings,
        labels,
        ids=ids,
        cluster_counts=(cluster_count,),
    )[cluster_count]


def build_semantic_geometry_variants(
    embeddings: Sequence[Sequence[float]],
    labels: Sequence[str],
    *,
    ids: Sequence[GeometryId] | None = None,
    cluster_counts: Sequence[int],
) -> dict[int, SemanticGeometryResult]:
    """Build fixed-count cluster variants over one shared semantic projection."""

    if not cluster_counts:
        raise GeometryInputError("At least one cluster_count is required.")
    unique_counts = tuple(dict.fromkeys(cluster_counts))
    if len(unique_counts) != len(cluster_counts):
        raise GeometryInputError("cluster_counts must be unique.")
    results = _build_semantic_geometry_results(
        embeddings,
        labels,
        ids=ids,
        cluster_counts=unique_counts,
    )
    return {count: results[count] for count in unique_counts}


def _build_semantic_geometry_results(
    embeddings: Sequence[Sequence[float]],
    labels: Sequence[str],
    *,
    ids: Sequence[GeometryId] | None,
    cluster_counts: Sequence[int | None],
) -> dict[int | None, SemanticGeometryResult]:
    items = _validate_and_normalize_inputs(embeddings, labels, ids)
    for cluster_count in cluster_counts:
        _validate_cluster_count(cluster_count, len(items))
    canonical_items = sorted(items, key=_item_key)
    raw_vectors = [item.vector for item in canonical_items]
    relative_vectors, centering_applied = _relative_vectors(raw_vectors)

    raw_similarity_matrix = _cosine_matrix(raw_vectors)
    relative_similarity_matrix = _cosine_matrix(relative_vectors)
    cluster_distance_matrix = _angular_distance_matrix(relative_similarity_matrix)
    layout_distance_matrix = _cosine_distance_matrix(raw_similarity_matrix)

    raw_coordinates, projection_iterations = _weighted_smacof(
        layout_distance_matrix,
        canonical_items,
    )
    coordinates = _canonicalize_and_scale_coordinates(raw_coordinates, canonical_items)
    if len({(_clean_float(x), _clean_float(y)) for x, y in coordinates}) < 2:
        raise GeometryInputError("Semantic projection is degenerate.")

    partitions = _select_partitions(
        cluster_distance_matrix,
        canonical_items,
        cluster_counts=cluster_counts,
    )

    canonical_index_by_original = {
        item.original_index: canonical_index
        for canonical_index, item in enumerate(canonical_items)
    }
    pairs: list[PairGeometry] = []
    for source_index in range(len(items)):
        source_canonical = canonical_index_by_original[source_index]
        for target_index in range(source_index + 1, len(items)):
            target_canonical = canonical_index_by_original[target_index]
            raw_similarity = raw_similarity_matrix[source_canonical][target_canonical]
            relative_similarity = relative_similarity_matrix[source_canonical][target_canonical]
            pairs.append(
                PairGeometry(
                    source_index=source_index,
                    target_index=target_index,
                    source_id=items[source_index].id,
                    target_id=items[target_index].id,
                    raw_similarity=_clean_float(raw_similarity),
                    raw_distance=_clean_float(1.0 - raw_similarity),
                    relative_similarity=_clean_float(relative_similarity),
                    cluster_distance=_clean_float(
                        cluster_distance_matrix[source_canonical][target_canonical]
                    ),
                    layout_distance=_clean_float(1.0 - raw_similarity),
                )
            )

    projection_stress = _projection_stress(layout_distance_matrix, coordinates)
    weighted_projection_stress = _projection_stress(
        layout_distance_matrix,
        coordinates,
        weights=_inverse_distance_weights(layout_distance_matrix),
    )
    neighbor_k = min(3, max(0, len(items) - 1))
    neighbor_preservation = _neighbor_preservation(
        layout_distance_matrix,
        coordinates,
        canonical_items,
        neighbor_k,
    )
    base_metadata: dict[str, object] = {
        "layout_model": "raw_cosine_weighted_smacof_v1",
        "distance_metric": "cosine",
        "layout_distance_metric": "raw_cosine_distance_1_minus_cosine",
        "layout_weight_model": "inverse_distance_with_floor",
        "layout_weight_distance_floor": _SMACOF_WEIGHT_DISTANCE_FLOOR,
        "relative_similarity_metric": "cosine",
        "cluster_distance_metric": "set_centered_angular_distance_acos_over_pi",
        "relative_vector_model": (
            "set_centered_l2_residuals"
            if centering_applied
            else "raw_l2_normalized_small_set_policy"
        ),
        "centering_applied": centering_applied,
        "centering_min_items": _CENTERING_MIN_ITEMS,
        "cluster_centering_applied": centering_applied,
        "projection_method": "weighted_metric_smacof_2d",
        "projection_iterations": projection_iterations,
        "projection_stress": _clean_float(projection_stress),
        "weighted_projection_stress": _clean_float(weighted_projection_stress),
        "neighbor_preservation_at_3": _clean_float(neighbor_preservation),
        "neighbor_preservation_k": neighbor_k,
        "coordinate_max_radius": _DISPLAY_MAX_RADIUS,
    }
    results: dict[int | None, SemanticGeometryResult] = {}
    for cluster_count in cluster_counts:
        partition, silhouette = partitions[cluster_count]
        cluster_ids_by_canonical_index, summaries = _summarize_clusters(
            partition,
            cluster_distance_matrix,
            canonical_items,
        )
        point_by_original_index: dict[int, GeometryPoint] = {}
        for canonical_index, item in enumerate(canonical_items):
            x, y = coordinates[canonical_index]
            point_by_original_index[item.original_index] = GeometryPoint(
                index=item.original_index,
                id=item.id,
                label=item.label,
                x=_clean_float(x),
                y=_clean_float(y),
                cluster_id=cluster_ids_by_canonical_index[canonical_index],
            )
        metadata = {
            **base_metadata,
            "cluster_method": (
                "average_linkage_fixed_count_v1"
                if cluster_count is not None
                else "average_linkage_silhouette_v1"
            ),
            "cluster_selection_mode": (
                "fixed_count" if cluster_count is not None else "silhouette"
            ),
            "cluster_count": len(summaries),
            "cluster_silhouette": _clean_float(silhouette),
            "cluster_min_silhouette": _MIN_CLUSTER_SILHOUETTE,
        }
        if cluster_count is not None:
            metadata["requested_cluster_count"] = cluster_count
        results[cluster_count] = SemanticGeometryResult(
            points=tuple(point_by_original_index[index] for index in range(len(items))),
            pairs=tuple(pairs),
            clusters=tuple(summaries),
            metadata=metadata,
        )
    return results


def _validate_cluster_count(cluster_count: int | None, item_count: int) -> None:
    if cluster_count is None:
        return
    if isinstance(cluster_count, bool) or not isinstance(cluster_count, int):
        raise GeometryInputError("cluster_count must be an integer, not a boolean.")

    maximum = min(MAX_CLUSTER_COUNT, item_count)
    if cluster_count < 1 or cluster_count > maximum:
        raise GeometryInputError(
            f"cluster_count must be between 1 and {maximum} for this set."
        )


def _validate_and_normalize_inputs(
    embeddings: Sequence[Sequence[float]],
    labels: Sequence[str],
    ids: Sequence[GeometryId] | None,
) -> list[_Item]:
    try:
        embedding_count = len(embeddings)
        label_count = len(labels)
    except TypeError as exc:
        raise GeometryInputError("Embeddings and labels must be sized sequences.") from exc

    if embedding_count == 0:
        raise GeometryInputError("At least one embedding is required.")
    if embedding_count != label_count:
        raise GeometryInputError("Embeddings and labels must have the same length.")
    if ids is not None and len(ids) != embedding_count:
        raise GeometryInputError("Ids and embeddings must have the same length.")

    resolved_ids: list[GeometryId] = list(ids) if ids is not None else list(range(embedding_count))
    if len({_stable_id_key(item_id) for item_id in resolved_ids}) != len(resolved_ids):
        raise GeometryInputError("Ids must be unique.")

    dimension: int | None = None
    items: list[_Item] = []
    for index, (embedding, label, item_id) in enumerate(zip(embeddings, labels, resolved_ids)):
        if not isinstance(label, str) or not label.strip():
            raise GeometryInputError(f"Label at index {index} must be a non-empty string.")
        try:
            values = tuple(float(value) for value in embedding)
        except (TypeError, ValueError) as exc:
            raise GeometryInputError(f"Embedding at index {index} must contain finite numbers.") from exc
        if not values:
            raise GeometryInputError("Embedding vectors must have at least one dimension.")
        if dimension is None:
            dimension = len(values)
        elif len(values) != dimension:
            raise GeometryInputError("All embedding vectors must have the same dimension.")
        if not all(math.isfinite(value) for value in values):
            raise GeometryInputError(f"Embedding at index {index} must contain finite numbers.")
        norm = math.sqrt(sum(value * value for value in values))
        if norm <= _EPSILON:
            raise GeometryInputError(f"Embedding at index {index} must have non-zero L2 norm.")
        vector = tuple(value / norm for value in values)
        items.append(
            _Item(
                original_index=index,
                id=item_id,
                label=label,
                vector=vector,
            )
        )
    return items


def _item_key(item: _Item) -> tuple[object, ...]:
    # Labels are opaque. Their exact Unicode code-point order is used only as a
    # deterministic tie-break, never as a source of semantic information.
    return (item.label, item.vector, _stable_id_key(item.id))


def _stable_id_key(item_id: GeometryId) -> tuple[str, str]:
    return (type(item_id).__name__, str(item_id))


def _relative_vectors(
    raw_vectors: Sequence[tuple[float, ...]],
) -> tuple[list[tuple[float, ...]], bool]:
    if len(raw_vectors) < _CENTERING_MIN_ITEMS:
        return list(raw_vectors), False

    dimension = len(raw_vectors[0])
    centroid = tuple(
        sum(vector[axis] for vector in raw_vectors) / len(raw_vectors)
        for axis in range(dimension)
    )
    residuals = [
        tuple(value - centroid[axis] for axis, value in enumerate(vector))
        for vector in raw_vectors
    ]
    residual_norms = [math.sqrt(sum(value * value for value in vector)) for vector in residuals]
    if any(norm <= _EPSILON for norm in residual_norms):
        raise GeometryInputError(
            "Set-centering produced a zero residual vector; semantic geometry is undefined."
        )

    return [
        tuple(value / norm for value in residual)
        for residual, norm in zip(residuals, residual_norms, strict=True)
    ], True


def _cosine_matrix(vectors: Sequence[Sequence[float]]) -> list[list[float]]:
    size = len(vectors)
    matrix = [[0.0] * size for _ in range(size)]
    for source in range(size):
        matrix[source][source] = 1.0
        for target in range(source + 1, size):
            similarity = _clamp(
                sum(left * right for left, right in zip(vectors[source], vectors[target])),
                -1.0,
                1.0,
            )
            matrix[source][target] = similarity
            matrix[target][source] = similarity
    return matrix


def _cosine_distance_matrix(
    similarity_matrix: Sequence[Sequence[float]],
) -> list[list[float]]:
    size = len(similarity_matrix)
    matrix = [[0.0] * size for _ in range(size)]
    for source in range(size):
        for target in range(source + 1, size):
            distance = 1.0 - _clamp(similarity_matrix[source][target], -1.0, 1.0)
            matrix[source][target] = distance
            matrix[target][source] = distance
    return matrix


def _angular_distance_matrix(similarity_matrix: Sequence[Sequence[float]]) -> list[list[float]]:
    size = len(similarity_matrix)
    matrix = [[0.0] * size for _ in range(size)]
    for source in range(size):
        for target in range(source + 1, size):
            distance = math.acos(_clamp(similarity_matrix[source][target], -1.0, 1.0)) / math.pi
            matrix[source][target] = distance
            matrix[target][source] = distance
    return matrix


def _inverse_distance_weights(
    distance_matrix: Sequence[Sequence[float]],
) -> list[list[float]]:
    size = len(distance_matrix)
    weights = [[0.0] * size for _ in range(size)]
    for source in range(size):
        for target in range(source + 1, size):
            weight = 1.0 / max(
                _SMACOF_WEIGHT_DISTANCE_FLOOR,
                distance_matrix[source][target],
            )
            weights[source][target] = weight
            weights[target][source] = weight
    return weights


def _weighted_smacof(
    distance_matrix: Sequence[Sequence[float]],
    items: Sequence[_Item],
) -> tuple[list[tuple[float, float]], int]:
    """Minimize inverse-distance-weighted metric stress in two dimensions.

    Classical MDS provides a deterministic start. The Guttman transform then
    minimizes stress against the raw cosine-distance matrix, giving the pairs
    shown as most similar in the UI the greatest local fidelity.
    """

    size = len(distance_matrix)
    if size == 1:
        return [(0.0, 0.0)], 0

    weights = _inverse_distance_weights(distance_matrix)
    coordinates, _positive_eigenvalues = _classical_mds(distance_matrix)
    coordinates = _jitter_coincident_coordinates(coordinates, items)

    laplacian = [[0.0] * size for _ in range(size)]
    for source in range(size):
        for target in range(source + 1, size):
            weight = weights[source][target]
            laplacian[source][source] += weight
            laplacian[target][target] += weight
            laplacian[source][target] -= weight
            laplacian[target][source] -= weight
    stabilized = [
        [laplacian[row][column] + 1.0 / size for column in range(size)]
        for row in range(size)
    ]
    factor = _cholesky_factor(stabilized)

    previous_stress = _raw_weighted_stress(distance_matrix, coordinates, weights)
    completed_iterations = 0
    for iteration in range(1, _SMACOF_MAX_ITERATIONS + 1):
        rhs_x = [0.0] * size
        rhs_y = [0.0] * size
        for source in range(size):
            source_x, source_y = coordinates[source]
            for target in range(source + 1, size):
                target_x, target_y = coordinates[target]
                delta_x = source_x - target_x
                delta_y = source_y - target_y
                projected_distance = math.hypot(delta_x, delta_y)
                target_distance = distance_matrix[source][target]
                if projected_distance <= _EPSILON or target_distance <= _EPSILON:
                    coefficient = 0.0
                else:
                    coefficient = (
                        weights[source][target]
                        * target_distance
                        / projected_distance
                    )
                contribution_x = coefficient * delta_x
                contribution_y = coefficient * delta_y
                rhs_x[source] += contribution_x
                rhs_y[source] += contribution_y
                rhs_x[target] -= contribution_x
                rhs_y[target] -= contribution_y

        next_x = _cholesky_solve(factor, rhs_x)
        next_y = _cholesky_solve(factor, rhs_y)
        next_coordinates = _center_coordinates(list(zip(next_x, next_y, strict=True)))
        next_stress = _raw_weighted_stress(
            distance_matrix,
            next_coordinates,
            weights,
        )
        if next_stress > previous_stress + max(_EPSILON, previous_stress * 1e-10):
            break

        coordinates = next_coordinates
        completed_iterations = iteration
        improvement = previous_stress - next_stress
        if improvement <= max(_EPSILON, previous_stress * _SMACOF_RELATIVE_TOLERANCE):
            break
        previous_stress = next_stress

    return coordinates, completed_iterations


def _center_coordinates(
    coordinates: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    mean_x = sum(x for x, _ in coordinates) / len(coordinates)
    mean_y = sum(y for _, y in coordinates) / len(coordinates)
    return [(x - mean_x, y - mean_y) for x, y in coordinates]


def _jitter_coincident_coordinates(
    coordinates: Sequence[tuple[float, float]],
    items: Sequence[_Item],
) -> list[tuple[float, float]]:
    scale = max((math.hypot(x, y) for x, y in coordinates), default=1.0)
    jitter = max(scale, 1.0) * 1e-7
    buckets: dict[tuple[int, int], list[int]] = {}
    for index, (x, y) in enumerate(coordinates):
        key = (round(x / jitter), round(y / jitter))
        buckets.setdefault(key, []).append(index)

    resolved = list(coordinates)
    for indices in buckets.values():
        if len(indices) < 2:
            continue
        ordered = sorted(indices, key=lambda index: _item_key(items[index]))
        for position, index in enumerate(ordered):
            angle = (2.0 * math.pi * position) / len(ordered)
            x, y = resolved[index]
            resolved[index] = (
                x + math.cos(angle) * jitter,
                y + math.sin(angle) * jitter,
            )
    return _center_coordinates(resolved)


def _cholesky_factor(matrix: Sequence[Sequence[float]]) -> list[list[float]]:
    size = len(matrix)
    factor = [[0.0] * size for _ in range(size)]
    for row in range(size):
        for column in range(row + 1):
            value = matrix[row][column] - sum(
                factor[row][index] * factor[column][index]
                for index in range(column)
            )
            if row == column:
                if value <= _EPSILON:
                    raise GeometryInputError("Weighted SMACOF system is not positive definite.")
                factor[row][column] = math.sqrt(value)
            else:
                factor[row][column] = value / factor[column][column]
    return factor


def _cholesky_solve(
    factor: Sequence[Sequence[float]],
    values: Sequence[float],
) -> list[float]:
    size = len(factor)
    forward = [0.0] * size
    for row in range(size):
        forward[row] = (
            values[row]
            - sum(factor[row][column] * forward[column] for column in range(row))
        ) / factor[row][row]

    solution = [0.0] * size
    for row in range(size - 1, -1, -1):
        solution[row] = (
            forward[row]
            - sum(factor[column][row] * solution[column] for column in range(row + 1, size))
        ) / factor[row][row]
    return solution


def _raw_weighted_stress(
    distance_matrix: Sequence[Sequence[float]],
    coordinates: Sequence[tuple[float, float]],
    weights: Sequence[Sequence[float]],
) -> float:
    return sum(
        weights[source][target]
        * (
            distance_matrix[source][target]
            - math.dist(coordinates[source], coordinates[target])
        )
        ** 2
        for source in range(len(distance_matrix))
        for target in range(source + 1, len(distance_matrix))
    )


def _classical_mds(
    distance_matrix: Sequence[Sequence[float]],
) -> tuple[list[tuple[float, float]], list[float]]:
    size = len(distance_matrix)
    if size == 1:
        return [(0.0, 0.0)], []

    squared = [[distance_matrix[row][column] ** 2 for column in range(size)] for row in range(size)]
    row_means = [sum(row) / size for row in squared]
    grand_mean = sum(row_means) / size
    gram = [
        [
            -0.5 * (squared[row][column] - row_means[row] - row_means[column] + grand_mean)
            for column in range(size)
        ]
        for row in range(size)
    ]

    eigenvalues, eigenvectors = _symmetric_eigendecomposition(gram)
    eigenpairs = []
    tolerance = max(_EPSILON, max((abs(value) for value in eigenvalues), default=0.0) * 1e-10)
    for column, eigenvalue in enumerate(eigenvalues):
        if eigenvalue > tolerance:
            vector = tuple(eigenvectors[row][column] for row in range(size))
            vector = _canonicalize_eigenvector_sign(vector)
            eigenpairs.append((eigenvalue, vector))

    eigenpairs.sort(
        key=lambda pair: (
            -pair[0],
            tuple(-abs(value) for value in pair[1]),
            tuple(-value for value in pair[1]),
        )
    )
    axes = eigenpairs[:2]
    coordinates: list[tuple[float, float]] = []
    for row in range(size):
        values = [math.sqrt(eigenvalue) * vector[row] for eigenvalue, vector in axes]
        values.extend([0.0] * (2 - len(values)))
        coordinates.append((values[0], values[1]))
    return coordinates, [pair[0] for pair in eigenpairs]


def _symmetric_eigendecomposition(
    matrix: Sequence[Sequence[float]],
) -> tuple[list[float], list[list[float]]]:
    """Return eigenvalues and column eigenvectors via cyclic Jacobi sweeps."""

    size = len(matrix)
    values = [list(row) for row in matrix]
    vectors = [[1.0 if row == column else 0.0 for column in range(size)] for row in range(size)]
    scale = max((abs(value) for row in values for value in row), default=0.0)
    if size < 2 or scale <= _EPSILON:
        return [values[index][index] for index in range(size)], vectors

    tolerance = max(_EPSILON, scale * 1e-13)
    max_sweeps = max(24, min(80, size * 3))
    for _ in range(max_sweeps):
        max_off_diagonal = 0.0
        changed = False
        for left in range(size - 1):
            for right in range(left + 1, size):
                off_diagonal = values[left][right]
                max_off_diagonal = max(max_off_diagonal, abs(off_diagonal))
                if abs(off_diagonal) <= tolerance:
                    continue
                changed = True
                tau = (values[right][right] - values[left][left]) / (2.0 * off_diagonal)
                if tau >= 0.0:
                    tangent = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
                else:
                    tangent = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                cosine = 1.0 / math.sqrt(1.0 + tangent * tangent)
                sine = tangent * cosine

                left_diagonal = values[left][left]
                right_diagonal = values[right][right]
                values[left][left] = left_diagonal - tangent * off_diagonal
                values[right][right] = right_diagonal + tangent * off_diagonal
                values[left][right] = 0.0
                values[right][left] = 0.0

                for index in range(size):
                    if index == left or index == right:
                        continue
                    index_left = values[index][left]
                    index_right = values[index][right]
                    rotated_left = cosine * index_left - sine * index_right
                    rotated_right = sine * index_left + cosine * index_right
                    values[index][left] = rotated_left
                    values[left][index] = rotated_left
                    values[index][right] = rotated_right
                    values[right][index] = rotated_right

                for index in range(size):
                    vector_left = vectors[index][left]
                    vector_right = vectors[index][right]
                    vectors[index][left] = cosine * vector_left - sine * vector_right
                    vectors[index][right] = sine * vector_left + cosine * vector_right

        if not changed or max_off_diagonal <= tolerance:
            break
    return [values[index][index] for index in range(size)], vectors


def _canonicalize_eigenvector_sign(vector: tuple[float, ...]) -> tuple[float, ...]:
    anchor = min(range(len(vector)), key=lambda index: (-abs(vector[index]), index))
    if vector[anchor] < 0.0:
        return tuple(-value for value in vector)
    return vector


def _canonicalize_and_scale_coordinates(
    coordinates: Sequence[tuple[float, float]],
    items: Sequence[_Item],
) -> list[tuple[float, float]]:
    if not coordinates:
        return []
    mean_x = sum(x for x, _ in coordinates) / len(coordinates)
    mean_y = sum(y for _, y in coordinates) / len(coordinates)
    centered = [(x - mean_x, y - mean_y) for x, y in coordinates]
    max_radius = max((math.hypot(x, y) for x, y in centered), default=0.0)
    if max_radius <= _EPSILON:
        return [(0.0, 0.0) for _ in centered]

    anchor_index = min(
        range(len(centered)),
        key=lambda index: (-math.hypot(*centered[index]), _item_key(items[index])),
    )
    anchor_x, anchor_y = centered[anchor_index]
    angle = math.atan2(anchor_y, anchor_x)
    cosine = math.cos(angle)
    sine = math.sin(angle)
    rotated = [
        (x * cosine + y * sine, -x * sine + y * cosine)
        for x, y in centered
    ]

    reflection_index = min(
        range(len(rotated)),
        key=lambda index: (-abs(rotated[index][1]), _item_key(items[index])),
    )
    if rotated[reflection_index][1] < 0.0:
        rotated = [(x, -y) for x, y in rotated]

    radius = max(math.hypot(x, y) for x, y in rotated)
    scale = _DISPLAY_MAX_RADIUS / radius
    return [(_clean_float(x * scale), _clean_float(y * scale)) for x, y in rotated]


def _select_partition(
    distance_matrix: Sequence[Sequence[float]],
    items: Sequence[_Item],
    *,
    cluster_count: int | None = None,
) -> tuple[list[tuple[int, ...]], float]:
    return _select_partitions(
        distance_matrix,
        items,
        cluster_counts=(cluster_count,),
    )[cluster_count]


def _select_partitions(
    distance_matrix: Sequence[Sequence[float]],
    items: Sequence[_Item],
    *,
    cluster_counts: Sequence[int | None],
) -> dict[int | None, tuple[list[tuple[int, ...]], float]]:
    size = len(distance_matrix)
    requested_counts = set(cluster_counts)
    candidate_ks = {count for count in requested_counts if count is not None and count > 1}
    if None in requested_counts and size >= 3:
        maximum_k = min(MAX_CLUSTER_COUNT, size - 1, max(2, size // 2))
        candidate_ks.update(range(2, maximum_k + 1))
    if not candidate_ks:
        full_partition = [tuple(range(size))]
        return {
            cluster_count: (full_partition, 0.0)
            for cluster_count in cluster_counts
        }
    clusters: list[tuple[int, ...]] = [(index,) for index in range(size)]
    partitions: dict[int, list[tuple[int, ...]]] = {}

    while len(clusters) > 1:
        if len(clusters) in candidate_ks:
            partitions[len(clusters)] = list(clusters)
        best_pair: tuple[int, int] | None = None
        best_key: tuple[object, ...] | None = None
        for left in range(len(clusters) - 1):
            for right in range(left + 1, len(clusters)):
                distance = _average_linkage_distance(
                    clusters[left],
                    clusters[right],
                    distance_matrix,
                )
                signatures = sorted(
                    (_cluster_key(clusters[left], items), _cluster_key(clusters[right], items))
                )
                key = (distance, signatures[0], signatures[1])
                if best_key is None or key < best_key:
                    best_key = key
                    best_pair = (left, right)
        assert best_pair is not None
        left, right = best_pair
        merged = tuple(sorted(clusters[left] + clusters[right]))
        clusters = [
            cluster
            for index, cluster in enumerate(clusters)
            if index not in (left, right)
        ]
        clusters.append(merged)
        clusters.sort(key=lambda cluster: _cluster_key(cluster, items))

    scores = {
        k: _silhouette_score(partition, distance_matrix)
        for k, partition in partitions.items()
    }
    resolved: dict[int | None, tuple[list[tuple[int, ...]], float]] = {}
    full_partition = [tuple(range(size))]
    for cluster_count in cluster_counts:
        if cluster_count == 1 or (cluster_count is None and size < 3):
            resolved[cluster_count] = (full_partition, 0.0)
            continue
        if cluster_count is not None:
            resolved[cluster_count] = (
                partitions[cluster_count],
                scores[cluster_count],
            )
            continue
        scored = [
            (scores[k], k, partitions[k])
            for k in sorted(partitions)
            if k <= min(MAX_CLUSTER_COUNT, size - 1, max(2, size // 2))
        ]
        if not scored:
            resolved[cluster_count] = (full_partition, 0.0)
            continue
        best_score, _, best_partition = min(
            scored,
            key=lambda value: (-value[0], value[1]),
        )
        resolved[cluster_count] = (
            full_partition if best_score < _MIN_CLUSTER_SILHOUETTE else best_partition,
            best_score,
        )
    return resolved


def _average_linkage_distance(
    left: Sequence[int],
    right: Sequence[int],
    distance_matrix: Sequence[Sequence[float]],
) -> float:
    return sum(distance_matrix[a][b] for a in left for b in right) / (len(left) * len(right))


def _cluster_key(cluster: Sequence[int], items: Sequence[_Item]) -> tuple[object, ...]:
    return tuple(_item_key(items[index]) for index in sorted(cluster, key=lambda index: _item_key(items[index])))


def _silhouette_score(
    partition: Sequence[Sequence[int]],
    distance_matrix: Sequence[Sequence[float]],
) -> float:
    cluster_by_item = {
        item: cluster_index
        for cluster_index, cluster in enumerate(partition)
        for item in cluster
    }
    scores: list[float] = []
    for item in range(len(distance_matrix)):
        own_cluster = partition[cluster_by_item[item]]
        if len(own_cluster) == 1:
            scores.append(0.0)
            continue
        within = sum(distance_matrix[item][other] for other in own_cluster if other != item) / (
            len(own_cluster) - 1
        )
        nearest_other = min(
            sum(distance_matrix[item][other] for other in cluster) / len(cluster)
            for cluster_index, cluster in enumerate(partition)
            if cluster_index != cluster_by_item[item]
        )
        denominator = max(within, nearest_other)
        scores.append(0.0 if denominator <= _EPSILON else (nearest_other - within) / denominator)
    return sum(scores) / len(scores) if scores else 0.0


def _summarize_clusters(
    partition: Sequence[Sequence[int]],
    distance_matrix: Sequence[Sequence[float]],
    items: Sequence[_Item],
) -> tuple[list[int], list[ClusterSummary]]:
    cluster_records = []
    for cluster in partition:
        members = tuple(sorted(cluster, key=lambda index: _item_key(items[index])))
        exemplar = _cluster_medoid(members, distance_matrix, items)
        cluster_records.append((members, exemplar))
    cluster_records.sort(
        key=lambda record: (_item_key(items[record[1]]), _cluster_key(record[0], items))
    )

    assignments = [0] * len(items)
    summaries: list[ClusterSummary] = []
    for cluster_id, (members, exemplar) in enumerate(cluster_records):
        for member in members:
            assignments[member] = cluster_id
        representative_members = (exemplar,) + tuple(
            sorted(
                (member for member in members if member != exemplar),
                key=lambda member: (
                    distance_matrix[exemplar][member],
                    _item_key(items[member]),
                ),
            )
        )[:1]
        summaries.append(
            ClusterSummary(
                id=cluster_id,
                exemplar_id=items[exemplar].id,
                exemplar_label=items[exemplar].label,
                representative_ids=tuple(items[member].id for member in representative_members),
                representative_labels=tuple(
                    items[member].label for member in representative_members
                ),
                member_ids=tuple(items[member].id for member in members),
                member_labels=tuple(items[member].label for member in members),
                size=len(members),
            )
        )
    return assignments, summaries


def _cluster_medoid(
    members: Sequence[int],
    distance_matrix: Sequence[Sequence[float]],
    items: Sequence[_Item],
) -> int:
    if len(members) == 1:
        return members[0]
    return min(
        members,
        key=lambda candidate: (
            sum(distance_matrix[candidate][other] for other in members if other != candidate)
            / (len(members) - 1),
            _item_key(items[candidate]),
        ),
    )


def _projection_stress(
    distance_matrix: Sequence[Sequence[float]],
    coordinates: Sequence[tuple[float, float]],
    *,
    weights: Sequence[Sequence[float]] | None = None,
) -> float:
    target_distances: list[float] = []
    projected_distances: list[float] = []
    pair_weights: list[float] = []
    for source in range(len(distance_matrix)):
        for target in range(source + 1, len(distance_matrix)):
            target_distances.append(distance_matrix[source][target])
            projected_distances.append(
                math.dist(coordinates[source], coordinates[target])
            )
            pair_weights.append(1.0 if weights is None else weights[source][target])
    denominator = sum(
        weight * distance * distance
        for weight, distance in zip(pair_weights, target_distances, strict=True)
    )
    if denominator <= _EPSILON:
        return 0.0
    projected_energy = sum(
        weight * distance * distance
        for weight, distance in zip(pair_weights, projected_distances, strict=True)
    )
    if projected_energy <= _EPSILON:
        return 1.0
    optimal_scale = (
        sum(
            weight * target * projected
            for weight, target, projected in zip(
                pair_weights,
                target_distances,
                projected_distances,
                strict=True,
            )
        )
        / projected_energy
    )
    residual = sum(
        weight * (target - optimal_scale * projected) ** 2
        for weight, target, projected in zip(
            pair_weights,
            target_distances,
            projected_distances,
            strict=True,
        )
    )
    return math.sqrt(max(0.0, residual) / denominator)


def _neighbor_preservation(
    distance_matrix: Sequence[Sequence[float]],
    coordinates: Sequence[tuple[float, float]],
    items: Sequence[_Item],
    k: int,
) -> float:
    if k == 0:
        return 1.0
    scores: list[float] = []
    for source in range(len(distance_matrix)):
        semantic_neighbors = sorted(
            (target for target in range(len(distance_matrix)) if target != source),
            key=lambda target: (distance_matrix[source][target], _item_key(items[target])),
        )[:k]
        projected_neighbors = sorted(
            (target for target in range(len(distance_matrix)) if target != source),
            key=lambda target: (math.dist(coordinates[source], coordinates[target]), _item_key(items[target])),
        )[:k]
        scores.append(len(set(semantic_neighbors) & set(projected_neighbors)) / k)
    return sum(scores) / len(scores)


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _clean_float(value: float) -> float:
    return 0.0 if abs(value) <= 1e-15 else float(value)
