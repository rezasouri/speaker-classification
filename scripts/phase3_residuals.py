"""Descriptive stress tests for abstentions and small-fragment merge proposals."""

from pathlib import Path

import pandas as pd
import yaml

from speaker_classification.phase2_run import sources_for_full
from speaker_classification.phase3 import recovery_evidence


def main():
    out = Path("reports/phase3")
    cfg = yaml.safe_load(Path("configs/production_phase3.yaml").read_text())
    rows = pd.read_parquet("reports/phase2/final_speaker_labels.parquet")
    truth = pd.read_parquet("metadata/ground_truth.parquet").set_index("audio_id").speaker
    source = sources_for_full()
    modal = (
        rows.assign(speaker=rows.audio_id.map(truth))
        .groupby("label_index")
        .speaker.agg(lambda x: x.mode()[0])
    )
    residual = rows.copy()
    residual["status"] = "BASE"
    eligible = rows.label_index.lt(0) & rows.status.ne("INSUFFICIENT_SPEECH")
    residual.loc[eligible, "status"] = "INSUFFICIENT_SPEECH"
    analyses = []

    def inspect(data, experiment):
        e = recovery_evidence(data, source, source, cfg)
        e["correct"] = e.target.map(modal).eq(truth.reindex(e.index))
        e["experiment"] = experiment
        return e

    analyses.append(inspect(residual, "eligible_abstentions"))
    for label, group in rows[rows.label_index.ge(0)].groupby("label_index"):
        if len(group) > 10:
            continue
        data = rows.copy()
        data["status"] = "BASE"
        data.loc[group.index, "status"] = "INSUFFICIENT_SPEECH"
        data.loc[group.index, "label_index"] = -1
        e = inspect(data, "leave_fragment_out")
        e["source_cluster"] = label
        e["unanimous_merge"] = e.accepted.all() and e.target.nunique() == 1
        analyses.append(e)
    pd.concat(analyses).to_csv(out / "clustering_comparison.csv")


if __name__ == "__main__":
    main()
