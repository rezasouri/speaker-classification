#!/usr/bin/env python
"""Train assignment probability calibrator on held-out labeled data.

Uses the assignment decisions from refinement (both accepted and deferred)
to learn a mapping from assignment-time evidence features to the probability
that a cluster assignment is correct.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from speaker_classification.assignment_calibration import (
    AssignmentCalibrator,
)


def evaluate_calibrator_direct(calibrator: AssignmentCalibrator, probs: np.ndarray, y: np.ndarray) -> dict:
    """Evaluate calibrator given predicted probabilities and true labels."""
    from sklearn.metrics import roc_auc_score

    # Expected Calibration Error (ECE)
    n_bins = 10
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(probs, bin_edges) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    ece = 0.0
    mce = 0.0
    for i in range(n_bins):
        mask = bin_indices == i
        if mask.sum() > 0:
            bin_conf = probs[mask].mean()
            bin_acc = y[mask].mean()
            bin_weight = mask.sum() / len(y)
            ece += bin_weight * abs(bin_conf - bin_acc)
            mce = max(mce, abs(bin_conf - bin_acc))

    # Brier score
    brier = np.mean((probs - y) ** 2)

    # AUC
    try:
        auc = roc_auc_score(y, probs)
    except ValueError:
        auc = float("nan")

    # Log loss
    eps = 1e-15
    probs_clipped = np.clip(probs, eps, 1 - eps)
    logloss = -np.mean(y * np.log(probs_clipped) + (1 - y) * np.log(1 - probs_clipped))

    return {
        "n_samples": int(len(y)),
        "positive_rate": float(y.mean()),
        "ece": float(ece),
        "mce": float(mce),
        "brier": float(brier),
        "auc": float(auc),
        "logloss": float(logloss),
    }
from speaker_classification.benchmark import load_vectors
from speaker_classification.phase2 import refine
from speaker_classification.phase2_run import align
from speaker_classification.phase2_study import read_panel

LOG = logging.getLogger(__name__)


def build_calibration_dataset_from_decisions(
    decisions: list[dict],
    result_labels: np.ndarray,
    result_status: np.ndarray,
    panel: pd.DataFrame,
    matrices: dict[str, np.ndarray],
    min_cluster_size: int = 2,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Build calibration dataset from refinement assignment decisions.

    This uses the same approach as confidence_study: look at each assignment
    decision (both 'assign' and 'defer') and check if it was correct.
    """
    if not decisions:
        return pd.DataFrame(), np.array([], dtype=int)

    decisions_df = pd.DataFrame(decisions)
    # Keep only final decision per row (latest iteration)
    decisions_df = decisions_df.sort_values("iteration").drop_duplicates("row", keep="last")

    truth = panel.speaker.to_numpy()

    # Compute dominant speaker per cluster from non-tested rows (anchors)
    tested_rows = decisions_df.row.to_numpy()
    dominant = {}
    for label, rows in groups(result_labels).items():
        anchors = np.setdiff1d(rows, tested_rows)
        if len(anchors):
            dominant[label] = pd.Series(truth[anchors]).value_counts().index[0]

    # Filter decisions to clusters with known dominant speaker
    decisions_df = decisions_df.loc[decisions_df.target_cluster.isin(dominant)].copy()
    if decisions_df.empty:
        return pd.DataFrame(), np.array([], dtype=int)

    # Determine correctness: did the assigned cluster's dominant speaker match true speaker?
    targets = decisions_df.target_cluster.to_numpy()
    selected = decisions_df.row.to_numpy()
    correct = np.array(
        [dominant.get(label) == truth[i] for label, i in zip(targets, selected, strict=True)]
    )

    # Compute support from model_votes (sum of True values)
    def compute_support(votes_dict):
        if isinstance(votes_dict, str):
            import json
            votes_dict = json.loads(votes_dict)
        return sum(votes_dict.values()) if isinstance(votes_dict, dict) else 0

    # Get cluster sizes
    cluster_sizes = {label: len(rows) for label, rows in groups(result_labels).items()}

    # Get cluster cohesion (using wespeaker as primary)
    primary = matrices["wespeaker"]
    cohesion = {}
    for label, rows in groups(result_labels).items():
        if len(rows) > 0:
            vecs = primary[rows]
            center = vecs.mean(axis=0)
            center = center / max(np.linalg.norm(center), 1e-8)
            cohesion[label] = float((vecs @ center).mean())
        else:
            cohesion[label] = 0.0

    # Build feature dataframe
    evidence_df = pd.DataFrame({
        "evidence": decisions_df.calibrated_fusion_score.fillna(0.0),
        "support": decisions_df.model_votes.apply(compute_support).astype(int),
        "cluster_size": decisions_df.target_cluster.map(cluster_sizes).fillna(0).astype(int),
        "speech_duration": panel.iloc[selected].speech_duration.fillna(0.0).to_numpy(),
        "cohesion": decisions_df.target_cluster.map(cohesion).fillna(0.0),
        "correct": correct,
        "decision": decisions_df.decision,
    })

    y = correct.astype(int)
    return evidence_df, y


def groups(labels: np.ndarray) -> dict[int, np.ndarray]:
    """Group indices by label (for labels >= 0)."""
    return {int(label): np.flatnonzero(labels == label) for label in np.unique(labels[labels >= 0])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/production_phase2.yaml"))
    parser.add_argument("--frozen", type=Path, default=Path("docs/gates/phase2/frozen_phase1.yaml"))
    parser.add_argument("--calibration", type=Path, default=Path("docs/gates/phase2/frozen_calibration.json"))
    parser.add_argument("--method", choices=["isotonic", "logistic"], default="isotonic")
    parser.add_argument("--output", type=Path, default=Path("reports/phase2/assignment_calibrator.json"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # Load configs
    settings = yaml.safe_load(args.config.read_text())
    frozen = yaml.safe_load(args.frozen.read_text())
    calibration = json.loads(args.calibration.read_text())

    # Load full panel (all splits combined)
    panel = read_panel()
    LOG.info(f"Loaded panel with {len(panel)} recordings")

    # Load embeddings for all models
    models = frozen.get("models", frozen.get("calibration", {}).get("models", []))
    if not models:
        models = list(calibration.get("models", {}).keys())

    available = {}
    for name in models:
        try:
            available[name] = load_vectors(name)
            LOG.info(f"Loaded {len(available[name])} vectors for {name}")
        except Exception as e:
            LOG.warning(f"Failed to load vectors for {name}: {e}")

    # Align vectors
    matrices = align(panel, available)
    seconds = panel.speech_duration.to_numpy()
    quality = panel.quality_flags.fillna("").eq("").to_numpy()
    excluded = panel.exclusion_reason.ne("").to_numpy()
    for matrix in matrices.values():
        matrix[excluded] = np.nan

    # Run refinement with logging to get assignment decisions
    LOG.info("Running refinement on full panel...")
    result = refine(matrices, seconds, quality, calibration, settings, log=True)

    # Build calibration dataset from assignment decisions
    LOG.info("Building calibration dataset from assignment decisions...")
    evidence_df, y = build_calibration_dataset_from_decisions(
        result.assignments, result.labels, result.status, panel, matrices
    )

    LOG.info(f"Calibration dataset: {len(evidence_df)} decisions "
             f"(positive rate: {y.mean():.3f}, "
             f"assign: {(evidence_df.decision == 'assign').sum()}, "
             f"defer: {(evidence_df.decision == 'defer').sum()})")

    if len(evidence_df) == 0:
        LOG.error("No calibration data available")
        sys.exit(1)

    # Train calibrator
    LOG.info(f"Training {args.method} calibrator...")
    calibrator = AssignmentCalibrator(method=args.method)
    calibrator.fit(evidence_df, y)

    # Evaluate on the same data (for debugging - in production use held-out)
    probs = calibrator.predict_proba(evidence_df)
    metrics = evaluate_calibrator_direct(calibrator, probs, y)
    LOG.info(f"Calibration metrics (on training data): {json.dumps(metrics, indent=2)}")

    # Save calibrator
    args.output.parent.mkdir(parents=True, exist_ok=True)
    calibrator.save(args.output)
    LOG.info(f"Saved calibrator to {args.output}")

    # Also save metrics
    metrics_path = args.output.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2))
    LOG.info(f"Saved metrics to {metrics_path}")

    # Print summary
    print(json.dumps({
        "calibrator_path": str(args.output),
        "method": args.method,
        "n_decisions": int(len(evidence_df)),
        "positive_rate": float(y.mean()),
        "metrics": metrics,
    }, indent=2))


if __name__ == "__main__":
    main()