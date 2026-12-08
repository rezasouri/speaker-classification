#!/usr/bin/env python
"""Singleton verification and Discovery FDR control using cached embeddings.

Implements statistical control for:
1. Singleton cluster verification (are singletons real speakers or noise?)
2. False Discovery Rate (FDR) control for new speaker discovery
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

LOG = logging.getLogger(__name__)


def load_cached_vectors(cache_key: str, model: str) -> dict:
    """Load vectors from cache for a specific model."""
    cache_path = Path("cache") / "vectors" / cache_key
    if not cache_path.exists():
        raise FileNotFoundError(f"Cache not found: {cache_path}")

    vectors = {}
    for f in os.listdir(cache_path):
        if f.endswith(".npy"):
            fingerprint = f[:-4]
            vec = np.load(cache_path / f)
            vectors[fingerprint] = vec
    return vectors


def get_fingerprint_mapping() -> dict:
    """Get audio_id -> fingerprint mapping from manifest."""
    manifest = pd.read_parquet("metadata/audio_manifest.parquet")
    return manifest.set_index("audio_id")["fingerprint"].to_dict()


def compute_singleton_metrics(
    labels: pd.DataFrame,
    truth: pd.DataFrame,
    fingerprint_map: dict,
    cache_key: str,
    primary_model: str,
) -> dict:
    """Compute metrics for singleton clusters."""
    cluster_sizes = labels[labels.label_index >= 0].groupby("label_index").size()
    singletons = cluster_sizes[cluster_sizes == 1].index.tolist()

    if not singletons:
        return {"n_singletons": 0, "verified": 0, "precision": 1.0}

    singleton_labels = labels[labels.label_index.isin(singletons)].copy()

    # Load vectors for primary model
    primary_vectors = load_cached_vectors(cache_key, primary_model)

    # Merge with truth
    merged = singleton_labels.merge(truth[["audio_id", "speaker"]], on="audio_id", how="inner")

    # Build centers of non-singleton clusters
    non_singleton = labels[labels.label_index >= 0]
    non_singleton = non_singleton[~non_singleton.label_index.isin(singletons)]
    centers = {}
    for label, rows in non_singleton.groupby("label_index"):
        fps = rows.audio_id.map(fingerprint_map).dropna().tolist()
        vecs_list = [primary_vectors[fp] for fp in fps if fp in primary_vectors]
        if len(vecs_list) > 0:
            vecs = np.stack(vecs_list)
            centers[label] = vecs.mean(axis=0)
            centers[label] = centers[label] / np.linalg.norm(centers[label])

    verified = 0
    total = len(singleton_labels)

    for _, row in singleton_labels.iterrows():
        audio_id = row.audio_id
        fp = fingerprint_map.get(audio_id)
        if fp is None or fp not in primary_vectors:
            continue
        vec = primary_vectors[fp]
        vec = vec / np.linalg.norm(vec)

        if centers:
            center_matrix = np.stack(list(centers.values()))
            sims = center_matrix @ vec
            max_sim = sims.max()
            nearest_label = list(centers.keys())[sims.argmax()]

            nearest_speaker = non_singleton[non_singleton.label_index == nearest_label].merge(
                truth[["audio_id", "speaker"]], on="audio_id"
            )["speaker"].mode()
            if len(nearest_speaker) > 0:
                nearest_speaker = nearest_speaker.iloc[0]
                true_speaker = merged[merged.audio_id == audio_id]["speaker"].values
                if len(true_speaker) > 0 and true_speaker[0] == nearest_speaker:
                    pass  # Belongs to existing cluster
                else:
                    verified += 1
        else:
            verified += 1

    return {
        "n_singletons": total,
        "verified": verified,
        "precision": verified / total if total > 0 else 1.0,
        "singleton_ids": singleton_labels.audio_id.tolist(),
    }


def control_discovery_fdr(
    labels: pd.DataFrame,
    truth: pd.DataFrame,
    fingerprint_map: dict,
    cache_key: str,
    primary_model: str,
    target_fdr: float = 0.1,
) -> dict:
    """Control FDR for NEW_SPEAKER_CANDIDATE (unassigned potential new speakers)."""

    candidates = labels[labels.status == "NEW_SPEAKER_CANDIDATE"]
    if len(candidates) == 0:
        return {"n_candidates": 0, "fdr": 0.0, "rejected": 0}

    primary_vectors = load_cached_vectors(cache_key, primary_model)

    # Build existing cluster centers (ACCEPTED clusters only)
    existing = labels[labels.status == "ACCEPTED"]
    centers = {}
    center_speakers = {}
    for label, rows in existing.groupby("label_index"):
        fps = rows.audio_id.map(fingerprint_map).dropna().tolist()
        vecs_list = [primary_vectors[fp] for fp in fps if fp in primary_vectors]
        if len(vecs_list) > 0:
            vecs = np.stack(vecs_list)
            centers[label] = vecs.mean(axis=0)
            centers[label] = centers[label] / np.linalg.norm(centers[label])
            speaker = rows.merge(truth[["audio_id", "speaker"]], on="audio_id")["speaker"].mode()
            if len(speaker) > 0:
                center_speakers[label] = speaker.iloc[0]

    results = []
    for _, row in candidates.iterrows():
        audio_id = row.audio_id
        fp = fingerprint_map.get(audio_id)
        if fp is None or fp not in primary_vectors:
            continue
        vec = primary_vectors[fp]
        vec = vec / np.linalg.norm(vec)

        if centers:
            center_matrix = np.stack(list(centers.values()))
            sims = center_matrix @ vec
            max_sim = sims.max()
            nearest_label = list(centers.keys())[sims.argmax()]
            nearest_speaker = center_speakers.get(nearest_label)

            true_speaker = truth[truth.audio_id == audio_id]["speaker"].values
            true_speaker = true_speaker[0] if len(true_speaker) > 0 else None

            is_novel = True
            if true_speaker and nearest_speaker and true_speaker == nearest_speaker:
                is_novel = False

            results.append({
                "audio_id": audio_id,
                "max_sim_to_existing": float(max_sim),
                "nearest_cluster": int(nearest_label),
                "nearest_speaker": nearest_speaker,
                "true_speaker": true_speaker,
                "is_novel": is_novel,
            })
        else:
            true_speaker = truth[truth.audio_id == audio_id]["speaker"].values
            true_speaker = true_speaker[0] if len(true_speaker) > 0 else None
            results.append({
                "audio_id": audio_id,
                "max_sim_to_existing": 0.0,
                "nearest_cluster": -1,
                "nearest_speaker": None,
                "true_speaker": true_speaker,
                "is_novel": True,
            })

    if not results:
        return {"n_candidates": 0, "fdr": 0.0, "rejected": 0}

    df = pd.DataFrame(results)

    # FDR control using Benjamini-Hochberg on similarity
    df = df.sort_values("max_sim_to_existing")
    m = len(df)
    df["rank"] = range(1, m + 1)
    df["bh_threshold"] = df["rank"] / m * target_fdr

    df["p_novel"] = df["max_sim_to_existing"]
    df["rejected"] = df["p_novel"] > df["bh_threshold"]

    fdr = 1 - df["is_novel"].mean() if len(df) > 0 else 0
    rejected = int(df["rejected"].sum())

    return {
        "n_candidates": m,
        "fdr": float(fdr),
        "rejected": rejected,
        "target_fdr": target_fdr,
        "details": df.to_dict(orient="records"),
    }


def main():
    parser = argparse.ArgumentParser(description="Singleton verification and Discovery FDR control")
    parser.add_argument("--labels", type=Path, required=True, help="Phase 2 labels parquet")
    parser.add_argument("--truth", type=Path, required=True, help="Ground truth parquet")
    parser.add_argument("--cache-key", type=str, required=True, help="Vector cache key (e.g., 39d4b7518d36f4ddb940)")
    parser.add_argument("--primary-model", type=str, default="wespeaker", help="Primary model for vectors")
    parser.add_argument("--output", type=Path, default=Path("reports/singleton_fdr_results.json"))
    parser.add_argument("--target-fdr", type=float, default=0.1)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    labels = pd.read_parquet(args.labels)
    truth = pd.read_parquet(args.truth)[["audio_id", "speaker"]]
    fingerprint_map = get_fingerprint_mapping()

    LOG.info(f"Loaded {len(labels)} labels, {len(truth)} truth records")
    LOG.info(f"Using cache key: {args.cache_key}")

    singleton_results = compute_singleton_metrics(
        labels, truth, fingerprint_map, args.cache_key, args.primary_model
    )

    fdr_results = control_discovery_fdr(
        labels, truth, fingerprint_map, args.cache_key, args.primary_model, args.target_fdr
    )

    results = {
        "singleton_verification": singleton_results,
        "discovery_fdr_control": fdr_results,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    LOG.info(f"Results saved to {args.output}")

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()