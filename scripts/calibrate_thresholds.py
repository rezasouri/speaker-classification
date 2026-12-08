#!/usr/bin/env python
"""Domain-adaptive threshold calibration CLI.

Calibrates clustering/recovery thresholds on labeled data using cached
embeddings to optimize for target recall/precision trade-offs.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from speaker_classification.benchmark import load_vectors
from speaker_classification.phase2 import refine, groups
from speaker_classification.phase2_study import align
from speaker_classification.phase2_run import predict, sources_for_full
from speaker_classification.pipeline import extract
from speaker_classification.audio import manifest

LOG = logging.getLogger(__name__)


def compute_metrics(labels: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """Compute recall, precision, F1 per speaker and overall."""
    merged = labels.merge(truth[['audio_id', 'speaker']], on='audio_id', how='inner')
    eval_df = merged[merged.status.isin(['ACCEPTED', 'RECOVERED'])].copy()

    if len(eval_df) == 0:
        return {'recall': 0.0, 'precision': 0.0, 'f1': 0.0, 'per_speaker': {}}

    # Cluster -> dominant speaker
    cluster_speaker = eval_df.groupby('predicted_speaker_id')['speaker'].agg(
        lambda x: x.value_counts().index[0] if len(x) > 0 else None
    ).to_dict()
    eval_df['pred_speaker'] = eval_df['predicted_speaker_id'].map(cluster_speaker)
    eval_df['correct'] = (eval_df['pred_speaker'] == eval_df['speaker']).astype(int)

    # Per-speaker recall (TP / GT_total)
    tp = eval_df[eval_df['correct']==1].groupby('speaker').size()
    total_gt = truth.groupby('speaker').size()
    recall_per_spk = (tp / total_gt).fillna(0)

    # Per-speaker precision (TP / Pred_total)
    tp_pred = eval_df[eval_df['correct']==1].groupby('pred_speaker').size()
    total_pred = eval_df.groupby('pred_speaker').size()
    prec_per_spk = (tp_pred / total_pred).fillna(0)

    # Overall
    mean_recall = recall_per_spk.mean()
    mean_prec = prec_per_spk.mean()
    f1 = 2 * mean_recall * mean_prec / (mean_recall + mean_prec) if (mean_recall + mean_prec) > 0 else 0

    return {
        'recall': float(mean_recall),
        'precision': float(mean_prec),
        'f1': float(f1),
        'per_speaker_recall': recall_per_spk.to_dict(),
        'per_speaker_precision': prec_per_spk.to_dict(),
        'min_recall': float(recall_per_spk.min()),
        'min_precision': float(prec_per_spk.min()),
    }


def run_phase2_clustering(
    audio: pd.DataFrame,
    sources: dict,
    config: dict,
    calibration: dict,
    output: Path,
    assignment_calibrator_path: Path | None = None,
) -> pd.DataFrame:
    """Run Phase 2 clustering only (uses cached embeddings)."""
    settings = config.copy()
    calibrator_path = Path(assignment_calibrator_path) if assignment_calibrator_path else None
    labels_df, _ = predict(audio, sources, settings, calibration, output, assignment_calibrator_path=calibrator_path)
    return labels_df


def objective_margin(margin: float, audio: pd.DataFrame, sources: dict, base_config: dict, calibration: dict, truth: pd.DataFrame, output_base: Path, calibrator_path: Path) -> float:
    """Objective function for margin optimization (maximize F1)."""
    config = base_config.copy()
    config['margin'] = margin
    output = output_base / f"margin_{margin:.4f}"
    try:
        labels = run_phase2_clustering(audio, sources, config, calibration, output, calibrator_path)
        metrics = compute_metrics(labels, truth)
        return -metrics['f1']
    except Exception as e:
        LOG.warning(f"Margin {margin} failed: {e}")
        return 1.0


def objective_merge_cosine(merge_cos: float, audio: pd.DataFrame, sources: dict, base_config: dict, calibration: dict, truth: pd.DataFrame, output_base: Path, calibrator_path: Path) -> float:
    """Objective for merge cosine threshold."""
    config = base_config.copy()
    config['merge'] = 'custom'
    config['merge_threshold'] = merge_cos
    output = output_base / f"merge_{merge_cos:.4f}"
    try:
        labels = run_phase2_clustering(audio, sources, config, calibration, output, calibrator_path)
        metrics = compute_metrics(labels, truth)
        return -metrics['f1']
    except Exception as e:
        LOG.warning(f"Merge threshold {merge_cos} failed: {e}")
        return 1.0


def objective_recovery_cos(recovery_cos: float, audio: pd.DataFrame, sources: dict, base_config: dict, calibration: dict, truth: pd.DataFrame, output_base: Path, calibrator_path: Path) -> float:
    """Objective for recovery minimum cosine."""
    config = base_config.copy()
    config['recovery_minimum_cosine'] = recovery_cos
    output = output_base / f"recovery_{recovery_cos:.4f}"
    try:
        labels = run_phase2_clustering(audio, sources, config, calibration, output, calibrator_path)
        metrics = compute_metrics(labels, truth)
        return -metrics['f1']
    except Exception as e:
        LOG.warning(f"Recovery cosine {recovery_cos} failed: {e}")
        return 1.0


def calibrate_parameter(
    param: str,
    audio: pd.DataFrame,
    sources: dict,
    base_config: dict,
    calibration: dict,
    truth: pd.DataFrame,
    output_base: Path,
    calibrator_path: Path,
    target_recall: float = 0.98,
) -> dict:
    """Calibrate a single parameter."""

    if param == 'margin':
        from scipy.optimize import minimize_scalar
        result = minimize_scalar(
            lambda m: objective_margin(m, audio, sources, base_config, calibration, truth, output_base, calibrator_path),
            bounds=(0.01, 0.15),
            method='bounded'
        )
        best_val = result.x
        best_f1 = -result.fun

        # Verify recall constraint
        config = base_config.copy()
        config['margin'] = best_val
        output = output_base / f"margin_final_{best_val:.4f}"
        labels = run_phase2_clustering(audio, sources, config, calibration, output, calibrator_path)
        metrics = compute_metrics(labels, truth)

        if metrics['recall'] < target_recall:
            for m in np.linspace(best_val, 0.01, 20):
                config['margin'] = m
                output = output_base / f"margin_recall_{m:.4f}"
                labels = run_phase2_clustering(audio, sources, config, calibration, output, calibrator_path)
                metrics = compute_metrics(labels, truth)
                if metrics['recall'] >= target_recall:
                    best_val = m
                    break

        return {
            'parameter': 'margin',
            'optimal_value': float(best_val),
            'achieved_f1': float(best_f1),
            'achieved_recall': metrics['recall'],
            'achieved_precision': metrics['precision'],
            'target_recall': target_recall,
            'per_speaker_recall': metrics['per_speaker_recall']
        }

    elif param == 'merge_threshold':
        from scipy.optimize import minimize_scalar
        result = minimize_scalar(
            lambda t: objective_merge_cosine(t, audio, sources, base_config, calibration, truth, output_base, calibrator_path),
            bounds=(0.1, 0.9),
            method='bounded'
        )
        best_val = result.x
        best_f1 = -result.fun

        config = base_config.copy()
        config['merge'] = 'custom'
        config['merge_threshold'] = best_val
        output = output_base / f"merge_final_{best_val:.4f}"
        labels = run_phase2_clustering(audio, sources, config, calibration, output, calibrator_path)
        metrics = compute_metrics(labels, truth)

        return {
            'parameter': 'merge_threshold',
            'optimal_value': float(best_val),
            'achieved_f1': float(best_f1),
            'achieved_recall': metrics['recall'],
            'achieved_precision': metrics['precision'],
            'target_recall': target_recall,
            'per_speaker_recall': metrics['per_speaker_recall']
        }

    elif param == 'recovery_minimum_cosine':
        # Grid search for recovery cosine
        best_val = 0.3
        best_f1 = 0.0
        best_metrics = None
        for cos in np.linspace(0.15, 0.5, 20):
            config = base_config.copy()
            config['recovery_minimum_cosine'] = cos
            output = output_base / f"recovery_{cos:.4f}"
            try:
                labels = run_phase2_clustering(audio, sources, config, calibration, output, calibrator_path)
                metrics = compute_metrics(labels, truth)
                if metrics['f1'] > best_f1:
                    best_f1 = metrics['f1']
                    best_val = cos
                    best_metrics = metrics
            except Exception as e:
                LOG.warning(f"Recovery cosine {cos} failed: {e}")

        return {
            'parameter': 'recovery_minimum_cosine',
            'optimal_value': float(best_val),
            'achieved_f1': float(best_f1),
            'achieved_recall': best_metrics['recall'] if best_metrics else 0,
            'achieved_precision': best_metrics['precision'] if best_metrics else 0,
            'target_recall': target_recall,
        }

    elif param == 'recovery_minimum_margin':
        best_val = 0.1
        best_f1 = 0.0
        best_metrics = None
        for margin in np.linspace(0.02, 0.3, 15):
            config = base_config.copy()
            config['recovery_minimum_margin'] = margin
            output = output_base / f"recovery_margin_{margin:.4f}"
            try:
                labels = run_phase2_clustering(audio, sources, config, calibration, output, calibrator_path)
                metrics = compute_metrics(labels, truth)
                if metrics['f1'] > best_f1:
                    best_f1 = metrics['f1']
                    best_val = margin
                    best_metrics = metrics
            except Exception as e:
                LOG.warning(f"Recovery margin {margin} failed: {e}")

        return {
            'parameter': 'recovery_minimum_margin',
            'optimal_value': float(best_val),
            'achieved_f1': float(best_f1),
            'achieved_recall': best_metrics['recall'] if best_metrics else 0,
            'achieved_precision': best_metrics['precision'] if best_metrics else 0,
            'target_recall': target_recall,
        }

    else:
        raise ValueError(f"Unknown parameter: {param}")


def main():
    parser = argparse.ArgumentParser(description="Domain-adaptive threshold calibration using cached embeddings")
    parser.add_argument("--dataset", type=Path, required=True, help="Dataset directory")
    parser.add_argument("--truth", type=Path, required=True, help="Ground truth parquet")
    parser.add_argument("--config", type=Path, default=Path("configs/production_phase2.yaml"))
    parser.add_argument("--extraction-config", type=Path, help="Extraction config YAML")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--output", type=Path, default=Path("reports/threshold_calibration.json"))
    parser.add_argument("--target-recall", type=float, default=0.98)
    parser.add_argument("--param", choices=["margin", "merge_threshold", "recovery_minimum_cosine", "recovery_minimum_margin", "all"], default="all")
    parser.add_argument("--scope", type=str, default="calibration_run")
    parser.add_argument("--reuse-embeddings", action="store_true", default=True, help="Use cached embeddings (default)")
    parser.add_argument("--assignment-calibrator", type=Path, help="Path to assignment calibrator")

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # Load configs
    base_config = yaml.safe_load(args.config.read_text())
    calibration = json.loads(Path(base_config["calibration"]).read_text())

    # Load data
    audio = manifest(args.dataset, base_config.get("minimum_seconds", 0.25))
    truth = pd.read_parquet(args.truth)[["audio_id", "speaker"]]

    LOG.info(f"Loaded {len(audio)} recordings, {len(truth)} ground truth")
    LOG.info(f"Speakers in truth: {truth['speaker'].nunique()}")

    # Load cached embeddings
    LOG.info("Loading cached embeddings...")
    sources = sources_for_full()
    for model in calibration["models"]:
        if model not in sources:
            sources[model] = {}
    LOG.info(f"Loaded embeddings for {len(sources)} models")

    # Output base directory
    output_base = args.output.parent / "calibration_runs"
    output_base.mkdir(parents=True, exist_ok=True)

    # Calibrate each parameter
    results = {}
    params = ["margin", "merge_threshold", "recovery_minimum_cosine", "recovery_minimum_margin"] if args.param == "all" else [args.param]

    for param in params:
        LOG.info(f"Calibrating {param}...")
        start = time.time()
        result = calibrate_parameter(
            param, audio, sources, base_config, calibration, truth,
            output_base, args.assignment_calibrator, target_recall=args.target_recall
        )
        elapsed = time.time() - start
        result['elapsed_seconds'] = elapsed
        results[param] = result
        LOG.info(f"  {param}: {result['optimal_value']:.4f} -> recall={result['achieved_recall']:.4f}, f1={result['achieved_f1']:.4f} ({elapsed:.1f}s)")

    # Save results
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    LOG.info(f"Saved calibration results to {args.output}")

    # Print summary
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()