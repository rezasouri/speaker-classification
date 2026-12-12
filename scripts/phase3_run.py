"""Run Phase 3 on unlabeled input or replay the archive for retrospective evaluation."""

import argparse
import hashlib
import json
import logging
import resource
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
import yaml

from speaker_classification.audio import manifest
from speaker_classification.benchmark import load_vectors
from speaker_classification.phase2_run import run_unlabeled, sources_for_full
from speaker_classification.phase3 import recovery_evidence, write_predictions
from speaker_classification.pipeline import extract
from speaker_classification.recovery_calibration import RecoveryCalibrator

LOG = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path)
    source.add_argument("--archive", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/production_phase3.yaml"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--recovery-calibrator", type=Path, help="Path to recovery calibrator JSON")
    args = parser.parse_args()
    started = time.monotonic()
    torch.set_num_threads(2)
    settings = yaml.safe_load(args.config.read_text())
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    labels_path = Path("reports/phase2/final_speaker_labels.parquet")
    names = settings["recovery_models"]
    if args.archive:
        references = sources_for_full()
        probes = {name: load_vectors(name, "phase3_wave") for name in names}
    else:
        scope = settings["embedding_scope"] + "/" + uuid4().hex
        extraction = yaml.safe_load(Path(settings["extraction_config"]).read_text())["extraction"]
        audio = manifest(args.dataset, extraction["minimum_seconds"])
        run_unlabeled(
            args.dataset, args.config, output / "initial", args.device, audio=audio, scope=scope
        )
        labels_path = output / "initial/final_speaker_labels.parquet"
        labels = pd.read_parquet(labels_path)
        failures = Path("embeddings") / scope / "wespeaker/failures.json"
        if failures.exists():
            failed = {
                key
                for key, reason in json.loads(failures.read_text()).items()
                if reason != "INSUFFICIENT_SPEECH"
            }
            labels.loc[labels.audio_id.isin(failed), "status"] = "EXTRACTION_FAILED"
        short = audio.assign(exclusion_reason="")
        short = short.loc[
            short.audio_id.isin(labels.loc[labels.status.eq("INSUFFICIENT_SPEECH"), "audio_id"])
        ]
        references = {}
        probes = {}
        if len(short) and labels.label_index.ge(0).any():
            references = {
                name: load_vectors(name, scope)
                for name in names
                if (Path("embeddings") / scope / name / "vectors.npz").exists()
            }
            config = dict(
                settings["short_extraction"], trim_silence=False, output_scope=scope + "_short"
            )
            completed = extract(
                short, names, config, args.device, str(output / "short_extraction.csv")
            )
            probes = {name: load_vectors(name, config["output_scope"]) for name in completed}
    if args.archive:
        labels = pd.read_parquet(labels_path)
    evidence = recovery_evidence(labels, references, probes, settings)

    # Apply recovery calibrator if provided
    calibrator = None
    if args.recovery_calibrator and args.recovery_calibrator.exists():
        calibrator = RecoveryCalibrator.load(args.recovery_calibrator)
        LOG.info(f"Loaded recovery calibrator from {args.recovery_calibrator}")

    if calibrator is not None and calibrator.fitted:
        # Compute recovery probabilities for accepted recoveries
        recovered = evidence.loc[evidence.accepted].copy()
        if len(recovered) > 0:
            # Build feature dataframe for calibration
            target_cols = [c for c in evidence.columns if c.endswith("_target")]
            cosine_cols = [c for c in evidence.columns if c.endswith("_cosine")]
            margin_cols = [c for c in evidence.columns if c.endswith("_margin")]
            recovered["model_agreement"] = recovered[target_cols].apply(
                lambda row: row.nunique() if row.notna().all() else 0, axis=1
            )
            recovered["recovery_min_cosine"] = recovered[cosine_cols].min(axis=1)
            recovered["recovery_margin"] = recovered[margin_cols].min(axis=1)
            recovered["recovery_speech_duration"] = labels.set_index("audio_id").loc[recovered.index, "speech_duration"].values

            feature_df = pd.DataFrame({
                "recovery_min_cosine": recovered["recovery_min_cosine"],
                "recovery_margin": recovered["recovery_margin"],
                "recovery_speech_duration": recovered["recovery_speech_duration"],
                "model_agreement": recovered["model_agreement"],
            })
            probs = calibrator.predict_proba(feature_df)
            evidence.loc[evidence.accepted, "recovery_probability"] = probs
            LOG.info(f"Computed recovery probabilities for {len(probs)} recovered recordings")
        else:
            evidence["recovery_probability"] = np.nan
    else:
        evidence["recovery_probability"] = np.nan

    final = write_predictions(labels, evidence, output)
    summary = dict(
        recordings=len(final),
        statuses=final.status.value_counts().to_dict(),
        confirmed_clusters=final.loc[final.label_index.ge(0), "label_index"].nunique(),
        candidate_clusters=final.candidate_id.nunique(),
        seconds=time.monotonic() - started,
        peak_process_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        device=args.device if args.dataset else "cached archive",
        config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
    )
    (output / "run_summary.json").write_text(json.dumps(summary, indent=2))
    base = output / "initial" if args.dataset else Path("reports/phase2")
    histories = [
        pd.read_parquet(base / f"{stage}_history.parquet").assign(stage=stage)
        for stage in ("merge", "reassignment")
    ]
    short_history = (
        evidence.rename_axis("recording_id").reset_index().assign(stage="short_recovery")
    )
    short_history["decision"] = short_history.accepted.map({True: "recover", False: "abstain"})
    pd.concat([*histories, short_history], ignore_index=True).to_parquet(
        output / "decision_history.parquet"
    )


if __name__ == "__main__":
    main()
