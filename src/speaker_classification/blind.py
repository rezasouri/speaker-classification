"""Label-free fusion, graph clustering and centroid merging."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import normalize

from .clustering import graph_edges, leiden

MODELS = ("campp", "eres2netv2", "titanet", "wespeaker")


def fused_vectors(manifest, directory: Path):
    ids = pd.Index(manifest.loc[manifest.exclusion_reason.eq(""), "audio_id"]).sort_values()
    models = []
    for name in MODELS:
        with np.load(directory / name / "vectors.npz", allow_pickle=False) as data:
            vectors = data["vectors"]
            valid = np.isfinite(vectors).all(1) & (np.linalg.norm(vectors, axis=1) > 0)
            model_ids = pd.Index(data["ids"][valid])
            ids = ids.intersection(model_ids)
            if ids.empty:
                return ids.to_numpy(), np.empty((0, 0))
            models.append((model_ids, normalize(vectors[valid])))
    matrix = normalize(np.hstack([v[index.get_indexer(ids)] for index, v in models]))
    return ids.to_numpy(), matrix


def cluster_fused(matrix, seed=2026):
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
    mix = GaussianMixture(2, random_state=seed).fit(np.asarray(scores_sample)[:, None])
    low, high = np.argsort(mix.means_.ravel())
    grid = np.linspace(*mix.means_.ravel()[[low, high]], 1000)
    floor = grid[np.argmin(abs(mix.predict_proba(grid[:, None])[:, high] - 0.99))]
    edges = graph_edges(matrix, 75, float(floor), threads=1)
    groups = leiden(len(matrix), edges, 1.0, seed)
    cores = np.flatnonzero(np.bincount(groups) >= 5)
    if not len(cores):
        return labels, scores, float(floor)
    centers = normalize(np.stack([matrix[groups == i].mean(0) for i in cores]))
    if len(cores) > 1:
        merged = AgglomerativeClustering(
            n_clusters=None, metric="cosine", linkage="average", distance_threshold=float(1 - floor)
        ).fit_predict(centers)
        centers = normalize(
            np.stack(
                [matrix[np.isin(groups, cores[merged == i])].mean(0) for i in np.unique(merged)]
            )
        )
    similarities = matrix @ centers.T
    best = similarities.argmax(1)
    scores = similarities.max(1)
    accepted = scores >= floor
    if len(centers) > 1:
        top = np.partition(similarities, -2, axis=1)[:, -2:]
        accepted &= top[:, 1] - top[:, 0] >= 0.05
    return np.where(accepted, best, -1), scores, float(floor)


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
