"""Label-free fusion, graph clustering and centroid merging."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import normalize

from .clustering import graph_edges, leiden

MODELS = ("campp", "eres2netv2", "titanet", "wespeaker")


def fused_vectors(manifest, directory: Path, *, names=MODELS):
    ids = pd.Index(manifest.loc[manifest.exclusion_reason.eq(""), "audio_id"]).sort_values()
    models = []
    for name in names:
        with np.load(directory / name / "vectors.npz", allow_pickle=False) as data:
            vectors = data["vectors"]
            valid = np.isfinite(vectors).all(1) & (np.linalg.norm(vectors, axis=1) > 0)
            model_ids = pd.Index(data["ids"][valid])
            ids = ids.intersection(model_ids)
            if ids.empty:
                return ids.to_numpy(), np.empty((0, 0))
            models.append((model_ids, normalize(vectors[valid])))
    width = sum(v.shape[1] for _, v in models)
    matrix = np.empty((len(ids), width), dtype=models[0][1].dtype)
    offset = 0
    for index, vectors in models:
        stop = offset + vectors.shape[1]
        positions = index.get_indexer(ids)
        for start in range(0, len(ids), 2048):
            matrix[start : start + 2048, offset:stop] = vectors[positions[start : start + 2048]]
        offset = stop
    normalize(matrix, copy=False)
    return ids.to_numpy(), matrix


def _threshold(sample, seed):
    if np.ptp(sample) < 1e-6:
        return float(np.mean(sample))
    mix = GaussianMixture(2, random_state=seed).fit(sample[:, None])
    low, high = np.argsort(mix.means_.ravel())
    grid = np.linspace(*mix.means_.ravel()[[low, high]], 1000)
    return float(grid[np.argmin(abs(mix.predict_proba(grid[:, None])[:, high] - 0.99))])


# The four unit vectors are concatenated in MODELS order and divided by two.
def _views(matrix):
    if matrix.shape[1] != 1152:
        raise ValueError("Expected CAM++, ERes2NetV2, TitaNet and WeSpeaker embeddings")
    return np.split(matrix, [512, 704, 896], axis=1)


def _compatible(left, right, floor, thresholds):
    # Bound the cross-product for large clusters.
    left, right = [
        group[np.linspace(0, len(group) - 1, min(len(group), 64), dtype=int)]
        for group in (left, right)
    ]
    cross = left @ right.T
    # Adjust raw pair similarities for the dispersion of both groups.
    scale = np.linalg.norm(left.mean(0)) * np.linalg.norm(right.mean(0))
    if np.median(cross) < floor * np.sqrt(scale) or np.quantile(cross, 0.1) < floor * scale - 0.15:
        return False
    if thresholds is None:
        centers = normalize(np.stack([left.mean(0), right.mean(0)]))
        return centers[0] @ centers[1] >= floor
    votes = 0
    for a, b, threshold in zip(_views(left), _views(right), thresholds, strict=True):
        centers = normalize(np.stack([a.mean(0), b.mean(0)]))
        votes += int(centers[0] @ centers[1] >= threshold)
    return votes >= 3


def _review(matrix, members, floor, thresholds, seed):
    from sklearn.cluster import KMeans

    pending = [members]
    while pending:
        indices = pending.pop()
        if len(indices) >= 10:
            data = matrix[indices]
            parts = KMeans(2, n_init=3, random_state=seed).fit_predict(data)
            a, b = (indices[parts == k] for k in (0, 1))
            if min(len(a), len(b)) >= 5:
                centers = normalize(np.stack([matrix[a].mean(0), matrix[b].mean(0)]))
                # Split only when both sides consistently prefer their own center.
                gap = (data @ (centers[0] - centers[1])) * (1 - 2 * parts)
                if min(np.median(gap[parts == k]) for k in (0, 1)) > 0.15 and not _compatible(
                    matrix[a], matrix[b], floor, thresholds
                ):
                    pending.extend([a, b])
                    continue
        yield indices


def _merge(matrix, blocks, floor, thresholds):
    if len(blocks) < 2:
        return blocks
    centers = normalize(np.stack([matrix[b].mean(0) for b in blocks]))
    tree = AgglomerativeClustering(
        n_clusters=None, metric="cosine", linkage="average", distance_threshold=1 - floor
    ).fit(centers)
    # Reject a parent if either child already failed the evidence check.
    active = dict(enumerate(blocks))
    for offset, ((i, j), distance) in enumerate(zip(tree.children_, tree.distances_, strict=True)):
        if distance >= 1 - floor:
            break
        if (
            i in active
            and j in active
            and _compatible(matrix[active[i]], matrix[active[j]], floor, thresholds)
        ):
            active[len(blocks) + offset] = np.union1d(active.pop(i), active.pop(j))
    return list(active.values())


def cluster_fused(matrix, seed=2026, *, single_model=False):
    labels = np.full(len(matrix), -1, dtype=int)
    scores = np.full(len(matrix), np.nan)
    if len(matrix) < 5:
        return labels, scores, None
    rng = np.random.default_rng(seed)
    scores_sample = []
    for _ in range(50):
        i, j = rng.integers(len(matrix), size=(2, 4000))
        scores_sample.extend(np.sum(matrix[i] * matrix[j], axis=1)[i != j])
    if np.ptp(scores_sample) < 1e-6:
        return labels, scores, None
    floor = _threshold(np.asarray(scores_sample), seed)
    thresholds = None
    if not single_model:
        i, j = rng.integers(len(matrix), size=(2, 20000))
        thresholds = [
            _threshold(4 * np.sum(view[i] * view[j], axis=1)[i != j], seed)
            for view in _views(matrix)
        ]
    edges = graph_edges(matrix, 75, float(floor), threads=1)
    groups = leiden(len(matrix), edges, 1.0, seed)
    cores = np.flatnonzero(np.bincount(groups) >= 5)
    if not len(cores):
        return labels, scores, float(floor)
    blocks = [
        part
        for core in cores
        for part in _review(matrix, np.flatnonzero(groups == core), floor, thresholds, seed)
    ]
    merged = _merge(matrix, blocks, floor, thresholds)
    centers = normalize(np.stack([matrix[b].mean(0) for b in merged]))
    # Bound the score matrix and partition workspace as the speaker count grows.
    block = min(4096, max(1, (16 * 1024**2) // (matrix.itemsize * len(centers))))
    for start in range(0, len(matrix), block):
        rows = slice(start, start + block)
        similarities = matrix[rows] @ centers.T
        best = similarities.argmax(1)
        scores[rows] = similarities.max(1)
        accepted = scores[rows] >= floor
        if len(centers) > 1:
            similarities.partition(-2, axis=1)
            accepted &= similarities[:, -1] - similarities[:, -2] >= 0.05
        labels[rows] = np.where(accepted, best, -1)
    return labels, scores, float(floor)


def print_summary(labels, total):
    assigned = labels[labels >= 0]
    print(f"""
╭────────────────────────────────╮
│       Clustering results       │
├────────────────────────────────┤
│ Final clusters      {len(np.unique(assigned)):>10,} │
│ Total recordings    {total:>10,} │
│ Assigned            {len(assigned):>10,} │
│ Unassigned          {total - len(assigned):>10,} │
╰────────────────────────────────╯""")
