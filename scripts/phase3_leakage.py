"""Cross-speaker content and landmark checks covering the expanded fold population."""

import json
from pathlib import Path

import pandas as pd

from speaker_classification.duplicates import near_duplicates
from speaker_classification.phase2_study import read_panel


def main():
    out = Path("reports/phase3")
    panel = read_panel()
    short = pd.read_csv(out / "rejected_audio_analysis.csv")
    truth = pd.read_parquet("metadata/ground_truth.parquet")
    short = short.merge(truth[["audio_id", "speaker"]], on="audio_id", validate="one_to_one")
    sample = pd.concat([panel, short]).drop_duplicates("audio_id").sort_values("audio_id")
    conflicts = truth.groupby("fingerprint").speaker.nunique().gt(1)
    pairs = near_duplicates(
        sample, prior=out / "landmark_signature.txt", output=out / "near_duplicate_candidates.csv"
    )
    result = dict(
        screened=len(sample),
        cross_speaker_exact_hashes=int(conflicts.sum()),
        full_repeated_hash_rows=int(truth.fingerprint.duplicated().sum()),
        landmark_candidate_pairs=len(pairs),
    )
    (out / "leakage.json").write_text(json.dumps(result, indent=2))
    assert not conflicts.any() and pairs.empty, (
        "review potential leakage before accepting fold results"
    )


if __name__ == "__main__":
    main()
