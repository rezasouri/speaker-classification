"""Fresh representative audio extraction and comparison, bypassing both cache layers."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import adjusted_rand_score

from speaker_classification.audio import audio_segments
from speaker_classification.benchmark import load_vectors
from speaker_classification.models import SPECS, adapter, infer, unit
from speaker_classification.phase2 import refine


def main():
    torch.set_num_threads(2)
    config = yaml.safe_load(Path("docs/gates/phase2/frozen_phase1.yaml").read_text())["extraction"]
    labels = pd.read_parquet("reports/phase2/final_speaker_labels.parquet")
    usable = labels.loc[labels.label_index.ge(0)].sort_values("speech_duration")
    panel = usable.iloc[np.linspace(0, len(usable) - 1, 8, dtype=int)]
    large = usable.label_index.value_counts().head(4).index
    anchors = (
        usable[usable.label_index.isin(large) & usable.speech_duration.ge(2)]
        .groupby("label_index")
        .sample(n=6, random_state=2026)
    )
    panel = pd.concat([panel, anchors]).drop_duplicates("audio_id").sort_values("audio_id")
    matrices = {key: {} for key in ("cpu", "cuda", "archive")}
    result = []
    for model, spec in SPECS.items():
        archive = load_vectors(model, "descriptive" if model == "wespeaker" else "phase2_full")
        matrices["archive"][model] = np.stack([archive[key] for key in panel.audio_id])
        for device in ("cpu", "cuda"):
            extracted = []
            backend = adapter(model, device, runtime="torch" if model == "wespeaker" else "default")
            for row in panel.itertuples():
                waves = audio_segments(Path(row.audio_path), config)
                vectors = infer(backend, waves, 1, spec[2], kaldi_batch=model == "wespeaker")
                valid = [item for item in vectors if item is not None]
                cosine = (
                    float(unit(np.mean(valid, axis=0)) @ archive[row.audio_id]) if valid else None
                )
                assert valid and cosine is not None and cosine >= 0.999
                extracted.append(unit(np.mean(valid, axis=0)))
                result.append(
                    dict(model=model, device=device, audio_id=row.audio_id, cosine=cosine)
                )
            matrices[device][model] = np.stack(extracted)
            del backend
            torch.cuda.empty_cache()
            Path("reports/phase3/reproducibility_results.json").write_text(
                json.dumps(result, indent=2)
            )

    settings = yaml.safe_load(Path("configs/production_phase3.yaml").read_text())
    calibration = json.loads(Path(settings["calibration"]).read_text())
    partitions = {}
    for key, matrix in matrices.items():
        partitions[key] = refine(
            matrix,
            panel.speech_duration.to_numpy(),
            panel.quality_flags.fillna("").eq("").to_numpy(),
            calibration,
            settings,
            log=False,
        )
    reference = partitions["archive"]
    summary = {}
    for device, partition in partitions.items():
        mask = reference.labels >= 0
        summary[device] = dict(
            accepted=int(mask.sum()),
            clusters=len(np.unique(reference.labels[mask])),
            statuses_equal=bool(np.array_equal(reference.status, partition.status)),
            partition_ari=float(
                adjusted_rand_score(reference.labels[mask], partition.labels[mask])
            ),
        )
    Path("reports/phase3/raw_partition_parity.json").write_text(json.dumps(summary, indent=2))
    assert all(v["statuses_equal"] and v["partition_ari"] == 1 for v in summary.values())


if __name__ == "__main__":
    main()
