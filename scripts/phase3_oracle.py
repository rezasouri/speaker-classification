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
    final_path = out / "final_speaker_labels.parquet"
    if final_path.is_file():
        final = pd.read_parquet(final_path).reindex(rows.audio_id)
        phase3 = final.label_index.to_numpy(dtype=int)
        assigned = phase3 >= 0
        counts = np.bincount(speakers[assigned], minlength=len(np.unique(speakers)))
        remaining = np.bincount(speakers[~assigned], minlength=len(counts))
        # Exact optimization over how many remaining clips to recover from each speaker.
        # Each allocation contributes existing-to-new and new-to-new same-speaker pairs.
        total = metrics["perfect_all"]["true_positive_pairs"]
        current = int(np.sum(counts * (counts - 1) // 2))
        best = np.array([0], dtype=np.int64)
        for assigned_count, available in zip(counts, remaining, strict=True):
            expanded = np.full(len(best) + available, -1, dtype=np.int64)
            for recovered in range(available + 1):
                gained = assigned_count * recovered + recovered * (recovered - 1) // 2
                segment = expanded[recovered : recovered + len(best)]
                np.maximum(segment, best + gained, out=segment)
            best = expanded
        additions = int(np.flatnonzero(current + best >= 0.98 * total)[0])
        metrics["phase3_perfect_current_coverage"] = evaluate(
            speakers, np.where(assigned, speakers, -1)
        )
        (out / "phase3_recall_gap.json").write_text(
            json.dumps(
                dict(
                    target=0.98,
                    minimum_additional_oracle_assignments=additions,
                    assumption="All existing assignments and additional oracle assignments are correct",
                ),
                indent=2,
            )
        )
    (out / "oracle_bounds.json").write_text(json.dumps(metrics, indent=2))
    print(
        pd.DataFrame(metrics)
        .T[["pairwise_recall", "pairwise_f1", "bcubed_f1", "ari", "coverage", "missed_pairs"]]
        .to_string()
    )


if __name__ == "__main__":
    main()
