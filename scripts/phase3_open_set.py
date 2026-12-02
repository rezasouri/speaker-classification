"""Withhold each reference identity's clusters and measure erroneous novel-speaker acceptance."""

from pathlib import Path

import pandas as pd
import yaml

from speaker_classification.benchmark import load_vectors
from speaker_classification.phase2_run import sources_for_full
from speaker_classification.phase3 import recovery_evidence


def main():
    out = Path("reports/phase3")
    cfg = yaml.safe_load(Path("configs/production_phase3.yaml").read_text())
    labels = pd.read_parquet("reports/phase2/final_speaker_labels.parquet")
    truth = pd.read_parquet("metadata/ground_truth.parquet").set_index("audio_id").speaker
    labels["speaker"] = labels.audio_id.map(truth)
    sources = sources_for_full()
    probes = {name: load_vectors(name, "phase3_wave") for name in cfg["recovery_models"]}
    results = []
    for speaker, group in labels[labels.status.eq("INSUFFICIENT_SPEECH")].groupby("speaker"):
        modal = (
            labels[labels.label_index.ge(0)]
            .groupby("label_index")
            .speaker.agg(lambda x: x.mode()[0])
        )
        included = labels[
            labels.label_index.isin(modal[modal.ne(speaker)].index) & labels.speaker.ne(speaker)
        ]
        # Reference labels are used only to construct the deliberate absent-speaker condition.
        data = pd.concat([included, group], ignore_index=True)
        for floor, margin in ((0.0, 0.0), (0.2, 0.05), (0.3, 0.1)):
            e = recovery_evidence(
                data,
                sources,
                probes,
                dict(cfg, recovery_minimum_cosine=floor, recovery_minimum_margin=margin),
            )
            results.append(
                dict(
                    speaker=speaker,
                    floor=floor,
                    margin=margin,
                    queries=len(e),
                    false_acceptances=int(e.accepted.sum()),
                )
            )
    pd.DataFrame(results).to_csv(out / "open_set_results.csv", index=False)


if __name__ == "__main__":
    main()
