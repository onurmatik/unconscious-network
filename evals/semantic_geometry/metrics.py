"""Geometry variants and quantitative evaluation metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    normalized_mutual_info_score,
    roc_auc_score,
    silhouette_score,
)

from .datasets import EvalDataset


EPSILON = 1e-12
MIN_CLUSTER_SILHOUETTE = 0.08
MAX_CLUSTER_COUNT = 6

GEOMETRY_METHODS = (
    "raw_cosine",
    "raw_angular",
    "raw_euclidean",
    "centered_cosine",
    "centered_angular",
    "centered_squared",
    "centered_log10",
)


@dataclass(frozen=True)
class LayoutEvaluation:
    metrics: dict[str, object]
    coordinates: np.ndarray
    predicted_clusters: np.ndarray


def feature_variants(vectors: np.ndarray, include_study: bool) -> dict[str, np.ndarray]:
    variants = {"identity": vectors}
    if not include_study:
        return variants

    dimension = vectors.shape[1]
    if dimension > 256:
        variants["local_prefix_256"] = vectors[:, :256]
        variances = np.var(vectors, axis=0)
        ranked = np.lexsort((np.arange(dimension), -variances))[:256]
        variants["local_top_variance_256"] = vectors[:, ranked]

    variances = np.var(vectors, axis=0)
    mean_variance = float(np.mean(variances))
    if mean_variance > EPSILON:
        weights = np.sqrt(np.maximum(variances, 0.0) / mean_variance)
        variants["local_variance_weighted"] = vectors * weights

    standard_deviations = np.std(vectors, axis=0)
    usable = standard_deviations > EPSILON
    if np.any(usable):
        variants["local_standardized"] = (
            vectors[:, usable] - np.mean(vectors[:, usable], axis=0)
        ) / standard_deviations[usable]

    component_count = min(64, vectors.shape[0] - 1, vectors.shape[1])
    if component_count >= 2:
        variants["local_pca_set_rank"] = PCA(
            n_components=component_count,
            svd_solver="full",
        ).fit_transform(vectors)
    return variants


def evaluate_layout(
    dataset: EvalDataset,
    vectors: np.ndarray,
    geometry_method: str,
    *,
    min_cluster_silhouette: float = MIN_CLUSTER_SILHOUETTE,
) -> LayoutEvaluation:
    distance_matrix = geometry_distance_matrix(vectors, geometry_method)
    coordinates = classical_mds(distance_matrix)
    predicted_clusters, selected_silhouette = select_clusters(
        distance_matrix,
        min_cluster_silhouette=min_cluster_silhouette,
    )
    gold_groups = np.asarray(dataset.groups)

    upper = np.triu_indices(dataset.size, 1)
    pair_distances = distance_matrix[upper]
    same_group = (gold_groups[upper[0]] == gold_groups[upper[1]]).astype(int)
    pair_auc = _optional_binary_metric(roc_auc_score, same_group, -pair_distances)
    pair_average_precision = _optional_binary_metric(
        average_precision_score,
        same_group,
        -pair_distances,
    )
    purity_at_1 = neighbor_group_purity(distance_matrix, gold_groups, 1)
    smallest_group = min(dataset.groups.count(group) for group in set(dataset.groups))
    purity_k = min(3, max(1, smallest_group - 1), dataset.size - 1)
    purity_at_3 = neighbor_group_purity(
        distance_matrix,
        gold_groups,
        purity_k,
    )
    neighbor_k = min(3, dataset.size - 1)
    neighbor_preservation = projected_neighbor_preservation(
        distance_matrix,
        coordinates,
        neighbor_k,
    )
    projected_distances = squareform(pdist(coordinates))
    projected_pair_distances = projected_distances[upper]
    if np.ptp(pair_distances) <= EPSILON or np.ptp(projected_pair_distances) <= EPSILON:
        distance_spearman = 0.0
    else:
        distance_spearman = float(
            spearmanr(pair_distances, projected_pair_distances).statistic
        )
        if not math.isfinite(distance_spearman):
            distance_spearman = 0.0
    stress = projection_stress(distance_matrix, coordinates)
    cluster_count = int(len(set(predicted_clusters.tolist())))
    singleton_count = sum(
        1 for cluster_id in set(predicted_clusters.tolist())
        if int(np.sum(predicted_clusters == cluster_id)) == 1
    )

    if dataset.expected_structure:
        ari = float(adjusted_rand_score(gold_groups, predicted_clusters))
        nmi = float(normalized_mutual_info_score(gold_groups, predicted_clusters))
        semantic_parts = [
            value
            for value in (
                pair_auc,
                pair_average_precision,
                purity_at_1,
                purity_at_3,
                (ari + 1.0) / 2.0,
                nmi,
            )
            if value is not None
        ]
        semantic_score = float(np.mean(semantic_parts))
        unstructured_score = None
    else:
        ari = None
        nmi = None
        semantic_score = None
        unstructured_score = 1.0 if cluster_count == 1 else max(0.0, 1.0 - (cluster_count - 1) / 3.0)

    visual_score = float(
        np.mean(
            (
                neighbor_preservation,
                (distance_spearman + 1.0) / 2.0,
                max(0.0, 1.0 - stress),
            )
        )
    )
    overall_score = (
        0.7 * semantic_score + 0.3 * visual_score
        if semantic_score is not None
        else 0.8 * unstructured_score + 0.2 * visual_score
    )

    metrics: dict[str, object] = {
        "dataset": dataset.name,
        "family": dataset.family,
        "language": dataset.language,
        "set_size": dataset.size,
        "expected_structure": dataset.expected_structure,
        "gold_group_count": len(set(dataset.groups)),
        "geometry_method": geometry_method,
        "pair_auc": pair_auc,
        "pair_average_precision": pair_average_precision,
        "purity_at_1": purity_at_1,
        "purity_at_3": purity_at_3,
        "purity_k": purity_k,
        "adjusted_rand": ari,
        "normalized_mutual_info": nmi,
        "cluster_count": cluster_count,
        "cluster_silhouette": selected_silhouette,
        "cluster_min_silhouette": min_cluster_silhouette,
        "singleton_count": singleton_count,
        "neighbor_preservation_at_3": neighbor_preservation,
        "distance_spearman": distance_spearman,
        "projection_stress": stress,
        "semantic_score": semantic_score,
        "visual_score": visual_score,
        "unstructured_score": unstructured_score,
        "overall_score": float(overall_score),
    }
    return LayoutEvaluation(metrics, coordinates, predicted_clusters)


def geometry_distance_matrix(vectors: np.ndarray, method: str) -> np.ndarray:
    normalized = _normalize_rows(vectors)
    centered = normalized
    if len(normalized) >= 4:
        centered = _normalize_rows(normalized - np.mean(normalized, axis=0, keepdims=True))

    raw_similarity = np.clip(normalized @ normalized.T, -1.0, 1.0)
    centered_similarity = np.clip(centered @ centered.T, -1.0, 1.0)
    raw_cosine = np.maximum(0.0, 1.0 - raw_similarity)
    centered_cosine = np.maximum(0.0, 1.0 - centered_similarity)

    if method == "raw_cosine":
        distances = raw_cosine
    elif method == "raw_angular":
        distances = np.arccos(raw_similarity) / math.pi
    elif method == "raw_euclidean":
        distances = np.sqrt(2.0 * raw_cosine)
    elif method == "centered_cosine":
        distances = centered_cosine
    elif method == "centered_angular":
        distances = np.arccos(centered_similarity) / math.pi
    elif method == "centered_squared":
        distances = centered_cosine**2
    elif method == "centered_log10":
        distances = np.log1p(9.0 * centered_cosine) / math.log(10.0)
    else:
        raise ValueError(f"Unknown geometry method: {method}")
    distances = np.asarray(distances, dtype=float)
    distances = (distances + distances.T) / 2.0
    np.fill_diagonal(distances, 0.0)
    if not np.all(np.isfinite(distances)):
        raise ValueError(f"{method} produced non-finite distances.")
    return distances


def classical_mds(distance_matrix: np.ndarray) -> np.ndarray:
    size = len(distance_matrix)
    centering = np.eye(size) - np.ones((size, size)) / size
    gram = -0.5 * centering @ (distance_matrix**2) @ centering
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    positive = [index for index in order if eigenvalues[index] > EPSILON][:2]
    coordinates = np.zeros((size, 2), dtype=float)
    for axis, index in enumerate(positive):
        coordinates[:, axis] = eigenvectors[:, index] * math.sqrt(float(eigenvalues[index]))
    return coordinates


def select_clusters(
    distance_matrix: np.ndarray,
    *,
    min_cluster_silhouette: float = MIN_CLUSTER_SILHOUETTE,
) -> tuple[np.ndarray, float]:
    size = len(distance_matrix)
    if size < 3:
        return np.zeros(size, dtype=int), 0.0
    maximum_k = min(MAX_CLUSTER_COUNT, size - 1, max(2, size // 2))
    candidates: list[tuple[float, int, np.ndarray]] = []
    for cluster_count in range(2, maximum_k + 1):
        labels = AgglomerativeClustering(
            n_clusters=cluster_count,
            metric="precomputed",
            linkage="average",
        ).fit_predict(distance_matrix)
        score = float(silhouette_score(distance_matrix, labels, metric="precomputed"))
        candidates.append((score, cluster_count, labels))
    score, _, labels = min(candidates, key=lambda item: (-item[0], item[1]))
    if score < min_cluster_silhouette:
        return np.zeros(size, dtype=int), score
    return labels, score


def neighbor_group_purity(distance_matrix: np.ndarray, groups: np.ndarray, k: int) -> float:
    matches = []
    for index in range(len(distance_matrix)):
        neighbors = np.argsort(distance_matrix[index], kind="stable")
        neighbors = [neighbor for neighbor in neighbors if neighbor != index][:k]
        matches.extend(groups[neighbor] == groups[index] for neighbor in neighbors)
    return float(np.mean(matches)) if matches else 1.0


def projected_neighbor_preservation(
    distance_matrix: np.ndarray,
    coordinates: np.ndarray,
    k: int,
) -> float:
    if k <= 0:
        return 1.0
    projected = squareform(pdist(coordinates))
    scores = []
    for index in range(len(distance_matrix)):
        semantic_neighbors = [
            neighbor
            for neighbor in np.argsort(distance_matrix[index], kind="stable")
            if neighbor != index
        ][:k]
        projected_neighbors = [
            neighbor
            for neighbor in np.argsort(projected[index], kind="stable")
            if neighbor != index
        ][:k]
        scores.append(len(set(semantic_neighbors) & set(projected_neighbors)) / k)
    return float(np.mean(scores))


def projection_stress(distance_matrix: np.ndarray, coordinates: np.ndarray) -> float:
    upper = np.triu_indices(len(distance_matrix), 1)
    target = distance_matrix[upper]
    projected = squareform(pdist(coordinates))[upper]
    denominator = float(np.sum(target**2))
    projected_energy = float(np.sum(projected**2))
    if denominator <= EPSILON:
        return 0.0
    if projected_energy <= EPSILON:
        return 1.0
    scale = float(np.dot(target, projected) / projected_energy)
    residual = float(np.sum((target - scale * projected) ** 2))
    return math.sqrt(max(0.0, residual) / denominator)


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    values = np.asarray(vectors, dtype=float)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms <= EPSILON):
        raise ValueError("Feature transform produced a zero vector.")
    return values / norms


def _optional_binary_metric(metric, truth: np.ndarray, scores: np.ndarray) -> float | None:
    if len(set(truth.tolist())) < 2:
        return None
    return float(metric(truth, scores))
