"""Retrospective rejection-aware ceilings. Never import from inference code."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.cluster import pair_confusion_matrix

from speaker_classification.evaluation import clustering_metrics


def evaluate(truth, predicted):
    result = clustering_metrics(truth, predicted)
    effective = predicted.copy()
    rejected = effective < 0
    effective[rejected] = -1 - np.arange(rejected.sum())
    tn, fp, fn, tp = (pair_confusion_matrix(truth, effective).ravel() // 2).tolist()
    assert np.isclose(tp / (tp + fn), result["pairwise_recall"])
    assert np.isclose(tp / (tp + fp), result["pairwise_precision"])
    return dict(result, false_positive_pairs=fp, missed_pairs=fn, true_positive_pairs=tp)


def main():
    out = Path("reports/phase3")
    out.mkdir(parents=True, exist_ok=True)
    labels = pd.read_parquet("reports/phase2/final_speaker_labels.parquet")
    truth = pd.read_parquet("metadata/ground_truth.parquet")
    rows = labels.merge(truth[["audio_id", "speaker"]], validate="one_to_one", on="audio_id")
    assert len(rows) == len(labels) == len(truth)
    speakers = pd.factorize(rows.speaker)[0]
    predicted = rows.label_index.to_numpy().copy()
    accepted = predicted >= 0
    eligible = rows.status.ne("INSUFFICIENT_SPEECH").to_numpy()
    assert accepted.sum() == 20533 and eligible.sum() == 20600
    table = pd.crosstab(speakers[accepted], predicted[accepted])
    # Each oracle addition joins its speaker's largest existing fragment.
    destination = table.idxmax(axis=1)
    unresolved = eligible & ~accepted
    repaired = predicted.copy()
    repaired[unresolved] = destination.loc[speakers[unresolved]].values
    cases = {
        "observed": predicted,
        "perfect_accepted": np.where(accepted, speakers, -1),
        "perfect_additions_only": repaired,
        "perfect_embeddable": np.where(eligible, speakers, -1),
        "perfect_existing_rejection_policy": np.where(eligible, speakers, -1),
        "perfect_all": speakers,
    }
    metrics = {name: evaluate(speakers, labels) for name, labels in cases.items()}
    (out / "oracle_bounds.json").write_text(json.dumps(metrics, indent=2))
    print(
        pd.DataFrame(metrics)
        .T[["pairwise_recall", "pairwise_f1", "bcubed_f1", "ari", "coverage", "missed_pairs"]]
        .to_string()
    )


if __name__ == "__main__":
    main()
