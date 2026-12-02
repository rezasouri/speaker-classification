"""Generate new short-utterance embeddings on the frozen rejected population."""

from pathlib import Path

import pandas as pd
import torch
import yaml

from speaker_classification.phase2 import MODELS
from speaker_classification.pipeline import extract

if __name__ == "__main__":
    torch.set_num_threads(2)
    root = Path("reports/phase3")
    audio = pd.read_parquet("metadata/audio_manifest.parquet")
    labels = pd.read_parquet("reports/phase2/final_speaker_labels.parquet")
    short = audio[
        audio.audio_id.isin(labels.loc[labels.status.eq("INSUFFICIENT_SPEECH"), "audio_id"])
    ]
    short.to_csv(root / "rejected_audio_analysis.csv", index=False)
    settings = yaml.safe_load(Path("configs/production_phase3.yaml").read_text())
    for trim in (False, True):
        scope = "phase3_trim" if trim else "phase3_wave"
        config = dict(settings["short_extraction"], trim_silence=trim, output_scope=scope)
        extract(
            short.assign(exclusion_reason=""),
            list(MODELS),
            config,
            "cuda" if torch.cuda.is_available() else "cpu",
            str(root / f"{scope}.csv"),
        )
