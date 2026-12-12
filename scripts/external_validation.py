#!/usr/bin/env python
"""External validation protocol for speaker classification.

Runs held-out external validation on independent datasets to measure
generalization performance and calibrate domain-shift robustness.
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
from speaker_classification.phase2_run import predict, sources_for_full
from speaker_classification.phase3 import recovery_evidence, write_predictions
from speaker_classification.pipeline import extract
from speaker_classification.audio import manifest

LOG = logging.getLogger(__name__)


def compute_metrics(labels: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """Compute recall, precision, F1 per speaker and overall."""
    merged = labels.merge(truth[['audio_id', 'speaker']], on='audio_id', how='inner')
    eval_df = merged[merged.status.isin(['ACCEPTED', 'RECOVERED'])].copy()

    if len(eval_df) == 0:
        return {'recall': 0.0, 'precision': 0.0, 'f1': 0.0, 'per_speaker': {}}

    cluster_speaker = eval_df.groupby('predicted_speaker_id')['speaker'].agg(
        lambda x: x.value_counts().index[0] if len(x) > 0 else None
    ).to_dict()
    eval_df['pred_speaker'] = eval_df['predicted_speaker_id'].map(cluster_speaker)
    eval_df['correct'] = (eval_df['pred_speaker'] == eval_df['speaker']).astype(int)

    tp = eval_df[eval_df['correct']==1].groupby('speaker').size()
    total_gt = truth.groupby('speaker').size()
    recall_per_spk = (tp / total_gt).fillna(0)

    tp_pred = eval_df[eval_df['correct']==1].groupby('pred_speaker').size()
    total_pred = eval_df.groupby('pred_speaker').size()
    prec_per_spk = (tp_pred / total_pred).fillna(0)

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
        'n_speakers': int(len(recall_per_spk)),
        'n_correct': int(eval_df['correct'].sum()),
        'n_total': int(len(eval_df)),
    }


def run_external_validation(
    dataset_path: Path,
    truth_path: Path,
    config_path: Path,
    extraction_config_path: Path,
    reference_embeddings_scope: str,
    device: str,
    output_dir: Path,
    assignment_calibrator_path: Path = None,
) -> dict:
    """Run full pipeline on external dataset using frozen reference embeddings."""

    LOG.info(f"Loading configs from {config_path}")
    config = yaml.safe_load(config_path.read_text())
    calibration = json.loads(Path(config["calibration"]).read_text())

    extraction = yaml.safe_load(extraction_config_path.read_text())["extraction"]

    # Load external dataset (validation manifest if available, else full manifest filtered by truth)
    LOG.info(f"Loading external dataset from {dataset_path}")
    audio_manifest_path = Path("metadata/external_val/validation_manifest.parquet")
    if audio_manifest_path.exists():
        audio = pd.read_parquet(audio_manifest_path)
        # Filter by minimum seconds
        audio = audio[audio.duration >= extraction.get("minimum_seconds", 0.25)]
    else:
        audio = manifest(dataset_path, extraction.get("minimum_seconds", 0.25))
    truth = pd.read_parquet(truth_path)[["audio_id", "speaker"]]
    # Filter audio to only validation speakers
    audio = audio[audio.audio_id.isin(truth.audio_id)]

    LOG.info(f"External dataset: {len(audio)} recordings, {truth['speaker'].nunique()} speakers")

    # Load frozen reference embeddings (from training domain)
    LOG.info(f"Loading reference embeddings from {reference_embeddings_scope}")
    ref_sources = {}
    for model in calibration["models"]:
        ref_sources[model] = load_vectors(model, reference_embeddings_scope)
    LOG.info(f"Loaded references: { {k: len(v) for k, v in ref_sources.items()} }")

    # Extract embeddings for external dataset
    scope = f"external_val_{int(time.time())}"
    extract_config = {
        **extraction,
        "output_scope": scope,
        "batch_size": config.get("batch_size", 16),
    }
    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)
    completed = extract(audio, calibration["models"], extract_config, device, str(output_dir / "extraction_log.csv"))
    LOG.info(f"Extracted: {completed}")

    # Load probe embeddings
    probe_sources = {name: load_vectors(name, scope) for name in completed}

    # Phase 2: Cluster external data against frozen references
    LOG.info("Running Phase 2 clustering...")
    phase2_output = output_dir / "phase2"
    phase2_output.mkdir(parents=True, exist_ok=True)

    calibrator_path = Path(assignment_calibrator_path) if assignment_calibrator_path else None
    labels_df, phase2_stats = predict(
        audio, probe_sources, config, calibration, phase2_output,
        assignment_calibrator_path=calibrator_path
    )

    # Phase 3: Recovery
    LOG.info("Running Phase 3 recovery...")
    phase3_output = output_dir / "phase3"
    phase3_output.mkdir(parents=True, exist_ok=True)

    recovery_names = config.get("recovery_models", ["wespeaker", "titanet", "campp"])
    recovery_settings = {
        "recovery_models": recovery_names,
        "recovery_minimum_cosine": config.get("recovery_minimum_cosine", 0.30),
        "recovery_minimum_margin": config.get("recovery_minimum_margin", 0.10),
        "recovery_minimum_speech": config.get("recovery_minimum_speech", 0.25),
    }

    # Short extraction for recovery
    short_audio = audio.loc[audio.audio_id.isin(
        labels_df.loc[labels_df.status.eq("INSUFFICIENT_SPEECH"), "audio_id"]
    )]
    if len(short_audio) > 0 and labels_df.label_index.ge(0).any():
        short_config = dict(extraction, trim_silence=False, output_scope=scope + "_short")
        short_completed = extract(
            short_audio, recovery_names, short_config, device, str(phase3_output / "short_extraction.csv")
        )
        short_probes = {name: load_vectors(name, short_config["output_scope"]) for name in short_completed}

        # Build references from accepted clusters
        refs = {}
        for model in recovery_names:
            bank = []
            ids = []
            targets = labels_df.loc[labels_df.label_index.ge(0) & labels_df.speech_duration.ge(2)]
            groups = targets.groupby("label_index").audio_id.agg(list)
            for label, members in groups.items():
                present = [probe_sources[model][key] for key in members if key in probe_sources.get(model, {})]
                if present:
                    center = np.mean(present, axis=0)
                    bank.append(center / max(np.linalg.norm(center), 1e-8))
                    ids.append(label)
            refs[model] = {ids[i]: bank[i] for i in range(len(ids))}

        evidence = recovery_evidence(labels_df, refs, short_probes, recovery_settings)
        final_labels = write_predictions(labels_df, evidence, phase3_output)
    else:
        final_labels = labels_df
        evidence = pd.DataFrame()

    # Compute metrics
    LOG.info("Computing metrics...")
    metrics = compute_metrics(final_labels, truth)

    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)
    final_labels.to_parquet(output_dir / "final_labels.parquet")
    final_labels.to_csv(output_dir / "final_labels.csv")
    if len(evidence):
        evidence.to_csv(output_dir / "recovery_evidence.csv")

    result = {
        "dataset": str(dataset_path),
        "truth": str(truth_path),
        "reference_scope": reference_embeddings_scope,
        "n_recordings": int(len(audio)),
        "n_speakers_truth": int(truth['speaker'].nunique()),
        "phase2_stats": phase2_stats,
        "phase3_recovered": int(evidence.accepted.sum()) if len(evidence) and 'accepted' in evidence.columns else 0,
        "metrics": metrics,
        "timestamp": time.time(),
    }

    (output_dir / "validation_result.json").write_text(json.dumps(result, indent=2))
    LOG.info(f"Validation complete: Recall={metrics['recall']:.4f}, Precision={metrics['precision']:.4f}, F1={metrics['f1']:.4f}")

    return result


def main():
    parser = argparse.ArgumentParser(description="External validation protocol")
    parser.add_argument("--dataset", type=Path, required=True, help="External dataset directory")
    parser.add_argument("--truth", type=Path, required=True, help="Ground truth parquet for external dataset")
    parser.add_argument("--config", type=Path, default=Path("configs/production_phase2.yaml"))
    parser.add_argument("--extraction-config", type=Path, default=Path("docs/gates/phase2/frozen_phase1.yaml"))
    parser.add_argument("--reference-scope", type=str, default="phase2_full", help="Scope of frozen reference embeddings")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    parser.add_argument("--assignment-calibrator", type=Path, help="Path to assignment calibrator")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    result = run_external_validation(
        dataset_path=args.dataset,
        truth_path=args.truth,
        config_path=args.config,
        extraction_config_path=args.extraction_config,
        reference_embeddings_scope=args.reference_scope,
        device=args.device,
        output_dir=args.output,
        assignment_calibrator_path=args.assignment_calibrator,
    )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()