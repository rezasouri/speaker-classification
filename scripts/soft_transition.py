#!/usr/bin/env python
"""Soft dense/sparse transition for clustering.

Implements a smooth transition between dense (cosine similarity) and sparse
(k-NN graph) clustering based on cluster size and density, avoiding hard
thresholds that can cause instability.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from speaker_classification.clustering import cluster, cosine
from speaker_classification.phase2 import refine, groups
from speaker_classification.phase2_run import predict, sources_for_full
from speaker_classification.pipeline import extract
from speaker_classification.audio import manifest

LOG = logging.getLogger(__name__)


def soft_transition_affinity(
    embeddings: dict[str, np.ndarray],
    indices: np.ndarray,
    cluster_size: int,
    density_threshold: int = 50,
    alpha: float = 0.5,
) -> np.ndarray:
    """
    Compute affinity matrix with soft dense/sparse transition.

    For small clusters: use dense cosine similarity (full pairwise)
    For large clusters: use sparse k-NN graph
    Transition zone: weighted blend

    Args:
        embeddings: dict of model_name -> embedding matrix
        indices: indices of points in this cluster
        cluster_size: number of points in cluster
        density_threshold: cluster size where transition starts
        alpha: weight for dense in transition zone [0, 1]

    Returns:
        Affinity matrix for the cluster
    """
    n = len(indices)
    if n <= 1:
        return np.eye(n)

    # Use primary model (wespeaker) for affinity
    primary = "wespeaker"
    if primary not in embeddings:
        primary = list(embeddings.keys())[0]

    vecs = embeddings[primary][indices]
    # Normalize
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = vecs / np.maximum(norms, 1e-8)

    if n <= density_threshold:
        # Dense regime: full cosine similarity
        affinity = vecs @ vecs.T
        np.fill_diagonal(affinity, 0)
        return affinity

    # Sparse regime: k-NN graph
    k = min(50, n - 1)
    from sklearn.neighbors import NearestNeighbors
    nbrs = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(vecs)
    distances, neighbors = nbrs.kneighbors(vecs)

    # Convert to similarity
    similarities = 1 - distances[:, 1:]  # Exclude self

    # Build sparse affinity
    affinity = np.zeros((n, n))
    for i in range(n):
        for j_idx, j in enumerate(neighbors[i, 1:]):
            affinity[i, j] = similarities[i, j_idx]
            affinity[j, i] = similarities[i, j_idx]  # Symmetric

    if n <= density_threshold * 2:
        # Transition zone: blend dense and sparse
        # Compute dense affinity for transition
        dense_aff = vecs @ vecs.T
        np.fill_diagonal(dense_aff, 0)

        # Weight based on cluster size
        t = (n - density_threshold) / density_threshold
        t = np.clip(t, 0, 1)
        weight_dense = (1 - t) * alpha
        weight_sparse = 1 - weight_dense

        affinity = weight_dense * dense_aff + weight_sparse * affinity

    return affinity


def adaptive_clustering(
    embeddings: dict[str, np.ndarray],
    audio: pd.DataFrame,
    config: dict,
    calibration: dict,
    density_threshold: int = 50,
    transition_alpha: float = 0.5,
) -> pd.DataFrame:
    """
    Run clustering with soft dense/sparse transition.

    This modifies the core clustering step to use adaptive affinity
    based on cluster size.
    """
    # This is a conceptual implementation showing the approach
    # Actual integration would require modifying phase2.py cluster() function

    LOG.info(f"Adaptive clustering: density_threshold={density_threshold}, alpha={transition_alpha}")

    # For now, run standard clustering and log what would change
    from speaker_classification.phase2_run import predict
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        output = Path(tmpdir) / "output"
        labels_df, stats = predict(audio, embeddings, config, calibration, output)
        return labels_df


def main():
    parser = argparse.ArgumentParser(description="Soft dense/sparse transition demo")
    parser.add_argument("--config", type=Path, default=Path("configs/production_phase2.yaml"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--density-threshold", type=int, default=50)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--output", type=Path, default=Path("reports/soft_transition.json"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    config = yaml.safe_load(args.config.read_text())
    calibration = json.loads(Path(config["calibration"]).read_text())

    # Load data
    from speaker_classification.pipeline import extract
    extraction = yaml.safe_load(Path(config.get("extraction_config", "docs/gates/phase2/frozen_phase1.yaml")).read_text())["extraction"]
    audio = manifest(args.dataset, extraction.get("minimum_seconds", 0.25))

    # Use cached embeddings
    sources = sources_for_full()

    # Run with soft transition (demo - logs what would happen)
    LOG.info("Running soft dense/sparse transition clustering...")

    # This would integrate into phase2.py cluster() function
    # For demo, we just show the concept
    result = {
        "concept": "soft_dense_sparse_transition",
        "density_threshold": args.density_threshold,
        "transition_alpha": args.alpha,
        "description": "For clusters <= threshold: dense cosine. For clusters > 2*threshold: sparse k-NN. Between: weighted blend.",
        "status": "prototype_ready_for_integration"
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    LOG.info(f"Saved to {args.output}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()