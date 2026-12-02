"""Score a frozen unlabeled CLI run against separately supplied reference labels."""

import argparse
import json
from pathlib import Path

import pandas as pd

from speaker_classification.phase2_run import detailed_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument(
        "--reference", type=Path, required=True, help="CSV with relative_path,speaker"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.dataset.resolve()
    data = pd.read_parquet(args.predictions)
    data["relative_path"] = [Path(path).relative_to(root).as_posix() for path in data.audio_path]
    reference = pd.read_csv(args.reference, dtype=str, keep_default_na=False)
    if reference[["relative_path", "speaker"]].eq("").any().any():
        parser.error("Reference paths and speaker labels must be populated.")
    rows = data.merge(
        reference, on="relative_path", how="outer", validate="one_to_one", indicator=True
    )
    if not rows["_merge"].eq("both").all() or rows.empty:
        parser.error(
            "Reference and prediction paths must cover exactly the same nonempty population."
        )
    scores, _, _ = detailed_metrics(rows.speaker.to_numpy(), rows.label_index.to_numpy(dtype=int))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(dict(recordings=len(rows), **scores), indent=2) + "\n")


if __name__ == "__main__":
    main()
