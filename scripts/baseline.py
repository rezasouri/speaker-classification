"""Measure the first model on development speakers as soon as its vectors exist."""

from pathlib import Path

import pandas as pd
import yaml

from speaker_classification.benchmark import calibrate, load_vectors, prepare, run_candidate
from speaker_classification.evaluation import clustering_metrics, split_groups

config = yaml.safe_load(Path("configs/benchmark.yaml").read_text())
panel = prepare(config)
splits = split_groups(panel.speaker.to_numpy(), config["seed"])
vectors = {"ecapa": load_vectors("ecapa")}
calibration, validation = [
    panel.iloc[splits[name]].loc[lambda chunk: chunk.audio_id.isin(vectors["ecapa"])]
    for name in ("calibration", "validation")
]
protocol, verification, scores, _, _ = calibrate(vectors, calibration, validation, config["seed"])
result = []
for algorithm in ("average", "complete"):
    candidate = {
        "model": "ecapa",
        "strategy": "individual",
        "algorithm": algorithm,
        "threshold": protocol["thresholds"]["ecapa"],
        "tuning": 1,
    }
    assignments = run_candidate(scores["ecapa"], candidate, config["seed"])
    metrics = clustering_metrics(validation.speaker.to_numpy(), assignments)
    result.append({**candidate, **metrics, "verification_eer": verification[0]["eer"]})
pd.DataFrame(result).to_csv("reports/first_ecapa_baseline.csv", index=False)
