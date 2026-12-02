"""Descriptive ablation of fixed configurations on full cached recording populations."""

import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from speaker_classification.phase2 import STRATEGIES, groups, refine
from speaker_classification.phase2_run import detailed_metrics, sources_for_full
from speaker_classification.phase2_study import OUT, align


def main():
    frozen = yaml.safe_load(Path("configs/production_phase2.yaml").read_text())
    calibration = json.loads(Path(frozen["calibration"]).read_text())
    audio = (
        pd.read_parquet("metadata/audio_manifest.parquet")
        .sort_values("audio_id")
        .reset_index(drop=True)
    )
    truth = (
        pd.read_parquet("metadata/ground_truth.parquet")
        .set_index("audio_id")
        .loc[audio.audio_id, "speaker"]
        .to_numpy()
    )
    a0 = (
        pd.read_parquet("reports/descriptive_speaker_labels.parquet")
        .set_index("audio_id")
        .loc[audio.audio_id]
    )
    base = a0.status.eq("ACCEPTED").to_numpy()
    initial = pd.factorize(a0.predicted_speaker_id)[0]
    initial[~base] = -1
    vectors = align(audio, sources_for_full())
    for matrix in vectors.values():
        matrix[audio.exclusion_reason.ne("").to_numpy()] = np.nan
    length = audio.speech_duration.to_numpy()
    quality = audio.quality_flags.fillna("").eq("").to_numpy()
    results = [
        {"experiment": "A0", "scope": "complete_descriptive", **detailed_metrics(truth, initial)[0]}
    ]
    primary_only = {"strategy": "wespeaker", "merge": "off", "discover": False}
    controls = {
        "A1": {"core_seconds": 0.6, "neighbors": 150, "assign": False, "discover": False},
        "A2": {"assign": False, "merge": "off", "discover": False},
        "A3": {**primary_only, "prototype": "single"},
        "A4": {**primary_only, "prototype": "robust"},
        "A5": {**primary_only, "prototype": "multiple"},
        "A6": primary_only,
        "A7": {"strategy": "weighted", "merge": "off", "discover": False},
        "A8": {"strategy": "logistic", "merge": "off", "discover": False},
        "A9": {"iterations": 1},
        "A10": {"iterations": 3, "update": True},
        "A11": {},
    }
    setups = [(label, {**frozen, **changes}) for label, changes in controls.items()]
    setups.extend(
        (f"strategy_{strategy}", {**frozen, "strategy": strategy}) for strategy in STRATEGIES
    )
    for label, settings in setups:
        start = time.monotonic()
        result = refine(vectors, length, quality, calibration, settings, log=False)
        elapsed = time.monotonic() - start
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        stats = {
            "seconds": elapsed,
            "peak_ram_mib": peak,
            "peak_vram_mib": 0.0,
            "unresolved_candidate_clusters": len(groups(result.candidates)),
        }
        for scope, mask in (
            ("complete_descriptive", np.ones(len(audio), dtype=bool)),
            ("phase1_accepted_descriptive", base),
        ):
            results.append(
                {
                    "experiment": label,
                    "scope": scope,
                    **stats,
                    **detailed_metrics(truth[mask], result.labels[mask])[0],
                }
            )
        pd.DataFrame(results).to_csv(OUT / "full_descriptive_ablations.csv", index=False)
        print(f"{label} finished in {elapsed:.2f} seconds", flush=True)


if __name__ == "__main__":
    main()
