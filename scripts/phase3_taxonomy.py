"""Disjoint missed-pair accounting across rejections, candidate groups and fragmentation."""

from pathlib import Path

import pandas as pd

OUT = Path("reports/phase3")


def main():
    truth = pd.read_parquet("metadata/ground_truth.parquet")
    pairs = []
    for version in ("phase2", "phase3"):
        x = pd.read_parquet(f"reports/{version}/final_speaker_labels.parquet")
        if "audio_id" not in x:
            x = x.reset_index()
        x = x.merge(truth[["audio_id", "speaker"]], on="audio_id", validate="one_to_one")

        def same(counts):
            return int((counts * (counts - 1) // 2).sum())

        def total(data):
            return same(data.groupby("speaker").size())

        for status in ("INSUFFICIENT_SPEECH", "NEW_SPEAKER_CANDIDATE", "UNCERTAIN"):
            kept = x[x.status.ne(status)]
            pairs.append(
                dict(version=version, mechanism=status, missed_pairs=total(x) - total(kept))
            )
            x = kept
        assert x.label_index.ge(0).all()
        correct = same(x.groupby(["speaker", "label_index"]).size())
        pairs.append(
            dict(
                version=version,
                mechanism="accepted fragmentation including contaminants",
                missed_pairs=total(x) - correct,
            )
        )
        pairs.append(
            dict(
                version=version,
                mechanism="accepted false positive pairs",
                false_pairs=same(x.groupby("label_index").size()) - correct,
            )
        )
    pd.DataFrame(pairs).to_csv(OUT / "pair_error_taxonomy.csv", index=False)


if __name__ == "__main__":
    main()
