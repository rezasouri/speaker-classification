#!/usr/bin/env python
"""Train recovery probability calibrator on archive data with ground truth.

Uses the archive mode (cached Phase 2 labels + Phase 3 recovery evidence)
with ground truth to learn a mapping from recovery-time evidence features
to the probability that a recovery decision is correct.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd
import yaml

from speaker_classification.benchmark import load_vectors
from speaker_classification.phase2_run import sources_for_full
from speaker_classification.phase3 import recovery_evidence
from speaker_classification.recovery_calibration import (
    RecoveryCalibrator,
    evaluate_recovery_calibrator,
    train_recovery_calibrator,
)

LOG = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/production_phase3.yaml"))
    parser.add_argument("--method", choices=["isotonic", "logistic"], default="isotonic")
    parser.add_argument("--output", type=Path, default=Path("reports/phase3/recovery_calibrator.json"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # Load configs
    settings = yaml.safe_load(args.config.read_text())

    # Load Phase 2 labels (archive mode uses reports/phase2)
    labels_path = Path("reports/phase2/final_speaker_labels.parquet")
    if not labels_path.exists():
        LOG.error(f"Phase 2 labels not found: {labels_path}")
        sys.exit(1)
    labels = pd.read_parquet(labels_path)
    LOG.info(f"Loaded Phase 2 labels: {len(labels)} recordings")

    # Load recovery evidence (archive mode)
    names = settings["recovery_models"]
    references = sources_for_full()
    probes = {name: load_vectors(name, "phase3_wave") for name in names}
    LOG.info(f"Loaded references: {len(references)} models")
    for name, vecs in probes.items():
        LOG.info(f"  {name}: {len(vecs)} vectors")

    # Compute recovery evidence
    LOG.info("Computing recovery evidence...")
    evidence = recovery_evidence(labels, references, probes, settings)
    LOG.info(f"Recovery evidence: {len(evidence)} queries, {evidence.accepted.sum()} accepted")

    # Load ground truth
    truth_path = Path("metadata/ground_truth.parquet")
    if not truth_path.exists():
        LOG.error(f"Ground truth not found: {truth_path}")
        sys.exit(1)
    truth = pd.read_parquet(truth_path)[["audio_id", "speaker"]]
    LOG.info(f"Loaded ground truth: {len(truth)} recordings")

    # Train calibrator
    LOG.info(f"Training {args.method} calibrator...")
    calibrator = train_recovery_calibrator(labels, evidence, truth, method=args.method)

    # Evaluate
    metrics = evaluate_recovery_calibrator(calibrator, labels, evidence, truth)
    LOG.info(f"Calibration metrics: {json.dumps(metrics, indent=2)}")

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
        "n_recoveries": int(evidence.accepted.sum()),
        "metrics": metrics,
    }, indent=2))


if __name__ == "__main__":
    main()