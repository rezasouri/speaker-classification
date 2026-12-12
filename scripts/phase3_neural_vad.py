"""Measure corrected neural-VAD recovery against full-waveform recovery on frozen rejects."""

from pathlib import Path

import pandas as pd
import torch
import yaml

from speaker_classification.benchmark import load_vectors
from speaker_classification.phase2_run import detailed_metrics, sources_for_full
from speaker_classification.phase3 import recovery_evidence
from speaker_classification.pipeline import extract

OUT = Path("reports/phase3")
SCOPE = "phase3_silero"


def main():
    torch.set_num_threads(2)
    cfg = yaml.safe_load(Path("configs/production_phase3.yaml").read_text())
    labels = pd.read_parquet("reports/phase2/final_speaker_labels.parquet")
    short_ids = labels.loc[labels.status.eq("INSUFFICIENT_SPEECH"), "audio_id"]
    audio = pd.read_parquet("metadata/audio_manifest.parquet")
    short = audio[audio.audio_id.isin(short_ids)].assign(exclusion_reason="")
    settings = dict(cfg["short_extraction"], vad="silero", output_scope=SCOPE)
    models = cfg["recovery_models"]
    complete = extract(short, models, settings, "cpu", str(OUT / "silero_extraction.csv"))
    assert set(complete) == set(models)
    reference = sources_for_full()
    truth = pd.read_parquet("metadata/ground_truth.parquet").set_index("audio_id").speaker
    actual = labels.audio_id.map(truth)
    modal = (
        labels.assign(reference=actual)
        .groupby("label_index")
        .reference.agg(lambda group: group.mode()[0])
    )
    results = []
    for scope in ("phase3_wave", SCOPE):
        probes = {name: load_vectors(name, scope) for name in models}
        evidence = recovery_evidence(labels, reference, probes, cfg)
        evidence.to_csv(OUT / f"{scope}_vad_evidence.csv")
        recovered = evidence.loc[evidence.accepted, "target"]
        predicted = labels.set_index("audio_id").label_index.copy()
        predicted.loc[recovered.index] = recovered
        known_errors = recovered.map(modal).ne(truth.reindex(recovered.index)).sum()
        scores, _, _ = detailed_metrics(actual.to_numpy(), predicted.to_numpy())
        results.append(dict(scope=scope, recovered=len(recovered), errors=known_errors, **scores))
    pd.DataFrame(results).to_csv(OUT / "neural_vad_comparison.csv", index=False)


if __name__ == "__main__":
    main()
