"""Exploratory short-clip verification with a separate minimum duration and caches."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.special import expit

from speaker_classification.benchmark import load_vectors
from speaker_classification.evaluation import verification_metrics
from speaker_classification.phase2 import MODELS
from speaker_classification.phase2_study import OUT, fit_rule, read_panel
from speaker_classification.pipeline import extract


def score(short, references, short_vectors, reference_vectors):
    rng = np.random.default_rng(20262)
    values, labels = [], []
    usable = 0
    for row in short.itertuples(index=False):
        if row.audio_id not in short_vectors:
            continue
        usable += 1
        index = short_vectors[row.audio_id]
        for same in (True, False):
            refs = references.loc[(references.speaker == row.speaker) == same, "audio_id"]
            chosen = rng.choice(refs, min(5, len(refs)), replace=False)
            values.extend(float(index @ reference_vectors[identifier]) for identifier in chosen)
            labels.extend([int(same)] * len(chosen))
    return np.asarray(values), np.asarray(labels, dtype=int), usable


def main():
    torch.set_num_threads(2)
    panel = read_panel()
    source = pd.read_parquet("metadata/audio_manifest.parquet")
    truth = pd.read_parquet("metadata/ground_truth.parquet")[["audio_id", "speaker"]]
    eligible = source.speech_duration.between(0.26, 0.49999)
    short = (
        source.loc[eligible]
        .merge(truth, on="audio_id", validate="one_to_one")
        .drop_duplicates("fingerprint")
    )
    panels = {}
    for part in ("calibration", "test"):
        names = panel.loc[panel.original_split == part, "speaker"]
        selection = short.loc[short.speaker.isin(names)].sample(frac=1, random_state=55)
        panels[part] = selection.groupby("speaker", group_keys=False).head(8)
    rows = pd.concat(panels.values()).assign(exclusion_reason="")
    scope = "phase2_subhalf"
    config = yaml.safe_load(Path("configs/benchmark.yaml").read_text())
    config.update(output_scope=scope, minimum_seconds=0.25, segments=1, cache_segments=False)
    executed = extract(
        rows, list(MODELS), config, "cpu", str(OUT / "sub_half_second_extraction.csv")
    )
    results = []
    for model in MODELS:
        if model not in executed:
            results.append({"model": model, "status": "blocked"})
            continue
        references = load_vectors(model)
        probe = load_vectors(model, scope)

        trials = {}
        for part in ("calibration", "test"):
            baseline = panel.loc[
                panel.original_split.eq(part)
                & panel.speech_duration.ge(2)
                & panel.audio_id.isin(references)
            ]
            trials[part] = score(panels[part], baseline, probe, references)
        train_x, train_y, train_count = trials["calibration"]
        x, y, count = trials["test"]
        if len(np.unique(train_y)) < 2 or len(np.unique(y)) < 2:
            results.append({"model": model, "status": "insufficient_support", "test_clips": count})
            continue
        floor, coeff, _ = fit_rule(train_x, train_y)
        predicted = x >= floor
        tp = int(np.sum(predicted & (y == 1)))
        results.append(
            {
                "model": model,
                "status": "ok",
                "calibration_clips": train_count,
                "test_clips": count,
                "test_clips_requested": len(panels["test"]),
                "test_pairs": len(y),
                "threshold": floor,
                **verification_metrics(y, x, expit(coeff[0] * x + coeff[1])),
                "precision": tp / max(int(predicted.sum()), 1),
                "recall": tp / int(y.sum()),
                "far": float(predicted[y == 0].mean()),
                "frr": float(1 - predicted[y == 1].mean()),
            }
        )
    pd.DataFrame(results).to_csv(OUT / "sub_half_second_verification.csv", index=False)


if __name__ == "__main__":
    main()
