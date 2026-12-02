"""Small development-only preprocessing comparison using ECAPA."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from speaker_classification.benchmark import calibrate, load_vectors, run_candidate
from speaker_classification.evaluation import clustering_metrics
from speaker_classification.pipeline import extract

torch.set_num_threads(2)
config = yaml.safe_load(Path("configs/benchmark.yaml").read_text())
panel = {}
for group in ("calibration", "validation"):
    split = pd.read_parquet(f"metadata/splits/{group}.parquet")
    panel[group] = split.groupby("speaker", group_keys=False).sample(
        n=min(8, split.speaker.value_counts().min()),
        random_state=config["seed"] + 15,
    )
audio = pd.read_parquet("metadata/audio_manifest.parquet")
audio = audio.loc[audio.audio_id.isin(pd.concat(panel.values()).audio_id)]
designs = [
    ("full", {"segment_seconds": 0, "segments": 1}),
    ("2s", {"segment_seconds": 2}),
    ("3s", {"segment_seconds": 3}),
    ("5s", {}),
    ("10s", {"segment_seconds": 10}),
    ("silero", {"vad": "silero"}),
    ("untrimmed", {"trim_silence": False}),
    ("quality_weighted", {"aggregation": "quality_weighted"}),
]
outputs = []
for name, changes in designs:
    selected = audio
    if name == "full":
        # The panel uses the same duration limit for every strategy.
        selected = selected.loc[selected.duration <= 30]
    scope = f"preprocessing/{name}"
    variant = {**config, **changes, "output_scope": scope, "cache_segments": False}
    status = Path("reports/preprocessing") / f"{name}.csv"
    status.parent.mkdir(exist_ok=True)
    if not extract(selected, ["ecapa"], variant, "cpu", str(status)):
        continue
    vectors = load_vectors("ecapa", scope)
    valid = [
        sub.loc[
            sub.audio_id.isin(vectors)
            & sub.audio_id.isin(audio.loc[audio.duration <= 30, "audio_id"])
        ]
        for sub in panel.values()
    ]
    cal, val = valid
    meta, verification, similarities, _, _ = calibrate(
        {"ecapa": vectors}, cal, val, config["seed"] + 15
    )
    candidate = {
        "model": "ecapa",
        "strategy": "individual",
        "algorithm": "average",
        "threshold": meta["thresholds"]["ecapa"],
        "tuning": 1,
    }
    assignments = run_candidate(similarities["ecapa"], candidate, config["seed"])
    metrics = clustering_metrics(val.speaker.to_numpy(), np.asarray(assignments))
    outputs.append({"preprocessing": name, "recordings": len(val), **verification[0], **metrics})
    pd.DataFrame(outputs).to_csv("reports/preprocessing_comparison.csv", index=False)
