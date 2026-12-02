"""Unknown-K algorithms that consume anonymous embeddings and similarities only."""

import numpy as np
from scipy.sparse.csgraph import laplacian
from sklearn.cluster import DBSCAN, HDBSCAN, AgglomerativeClustering, SpectralClustering

METHODS = ("average", "complete", "hdbscan", "dbscan", "spectral", "leiden")


def cosine(embeddings: np.ndarray) -> np.ndarray:
    similarity = np.clip(embeddings @ embeddings.T, -1, 1)
    np.fill_diagonal(similarity, 1)
    return similarity


def graph_edges(vectors: np.ndarray, k: int, threshold: float, *, threads: int = 4):
    import faiss

    matrix = np.ascontiguousarray(vectors, dtype=np.float32)
    n, dimension = matrix.shape
    if n < 2:
        return []
    faiss.omp_set_num_threads(threads)
    if n > 5000:
        index = faiss.IndexHNSWFlat(dimension, 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 80
        index.hnsw.efSearch = max(80, 2 * k)
    else:
        index = faiss.IndexFlatIP(dimension)
    index.add(matrix)
    scores, ids = index.search(matrix, min(n, k + 1))
    candidates = [
        {
            int(j): float(score)
            for score, j in zip(row, neighbors, strict=True)
            if j != i and j >= 0 and score >= threshold
        }
        for i, (row, neighbors) in enumerate(zip(scores, ids, strict=True))
    ]
    return [
        (i, j, min(score, candidates[j][i]))
        for i, row in enumerate(candidates)
        for j, score in row.items()
        if i < j and i in candidates[j]
    ]


def leiden(size: int, edges: list[tuple], resolution: float, seed: int) -> np.ndarray:
    import igraph
    import leidenalg

    graph = igraph.Graph(n=size, edges=[edge[:2] for edge in edges], directed=False)
    if not edges:
        return np.arange(size)
    partition = leidenalg.find_partition(
        graph,
        leidenalg.RBConfigurationVertexPartition,
        weights=[max(edge[2], 1e-6) for edge in edges],
        resolution_parameter=resolution,
        seed=seed,
    )
    return np.asarray(partition.membership)


def cluster(similarity: np.ndarray, method: str, threshold: float, tuning: float, seed: int):
    size = len(similarity)
    if size < 2:
        return np.arange(size)
    distance = np.maximum(0, 1 - similarity)
    np.fill_diagonal(distance, 0)
    if method in {"average", "complete"}:
        return AgglomerativeClustering(
            n_clusters=None,  # pyright: ignore[reportArgumentType]
            metric="precomputed",
            linkage=method,
            distance_threshold=max(1e-6, 1 - threshold),
        ).fit_predict(distance)
    if method == "dbscan":
        return DBSCAN(
            eps=max(1e-6, 1 - threshold), min_samples=min(size, int(tuning)), metric="precomputed"
        ).fit_predict(distance)
    if method == "hdbscan":
        if size < 3:
            return cluster(similarity, "complete", threshold, tuning, seed)
        return HDBSCAN(
            min_cluster_size=min(size, int(tuning)),
            min_samples=2,
            metric="precomputed",
            allow_single_cluster=True,
        ).fit_predict(distance.astype(float))
    if method == "leiden":
        row, col = np.triu_indices(size, 1)
        keep = similarity[row, col] >= threshold
        edges = list(
            zip(
                row[keep].tolist(),
                col[keep].tolist(),
                similarity[row[keep], col[keep]].tolist(),
                strict=True,
            )
        )
        return leiden(size, edges, tuning, seed)
    if method == "spectral":
        affinity = np.where(similarity >= threshold, np.maximum(similarity, 0), 0)
        np.fill_diagonal(affinity, 0)
        isolated = affinity.sum(axis=1) == 0
        if isolated.any():
            retained = np.flatnonzero(~isolated)
            result = np.arange(size)
            if len(retained):
                result[retained] = size + cluster(
                    similarity[np.ix_(retained, retained)], method, threshold, tuning, seed
                )
            return result
        normalized = laplacian(affinity, normed=True)
        from scipy.linalg import eigvalsh

        values = eigvalsh(normalized, check_finite=False)
        count = int(np.argmax(np.diff(values)) + 1)
        if count == 1:
            return np.zeros(size, dtype=int)
        return SpectralClustering(
            n_clusters=count, affinity="precomputed", assign_labels="cluster_qr", random_state=seed
        ).fit_predict(affinity)
    raise ValueError(f"Unknown clustering method {method}")


def coassociation(partitions: list[np.ndarray]) -> np.ndarray:
    size = len(partitions[0])
    similarity = np.zeros((size, size), dtype=np.float32)
    for labels in partitions:
        similarity += (labels[:, None] == labels[None, :]) & (labels[:, None] >= 0)
    similarity /= len(partitions)
    np.fill_diagonal(similarity, 1)
    return similarity


def confidence(similarity: np.ndarray, labels: np.ndarray, floor: float) -> np.ndarray:
    result = np.zeros(len(labels))
    for label in np.unique(labels[labels >= 0]):
        members = np.flatnonzero(labels == label)
        internal = similarity[np.ix_(members, members)]
        competitors = similarity[members][:, labels != label]
        rival = competitors.max(axis=1) if competitors.size else np.full(len(members), floor)
        if len(members) == 1:
            result[members] = np.clip(0.5 + (floor - rival) / 2, 0, 1)
        else:
            cohesion = (internal.sum(axis=1) - 1) / (len(members) - 1)
            result[members] = np.clip(0.5 + (cohesion - rival) / 2, 0, 1)
    return result
