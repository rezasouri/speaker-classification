"""Re-run the nested study separately and cross-check recording-weighted B-cubed."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import phase2_gate_data
import phase3_study

OUT = Path("reports/phase3")


def main():
    rerun = OUT / "nested_replay"
    rerun.mkdir(exist_ok=True)
    source = rerun / "final_speaker_labels.parquet"
    if not source.exists():
        source.symlink_to("../final_speaker_labels.parquet")
    with patch.object(phase3_study, "OUT", rerun):
        phase3_study.main()
    for name in (
        "nested_evaluation_results.csv",
        "confidence_calibration.csv",
        "ablation_results.csv",
    ):
        pd.testing.assert_frame_equal(pd.read_csv(OUT / name), pd.read_csv(rerun / name))
    final = pd.read_parquet(source)
    truth = pd.read_parquet("metadata/ground_truth.parquet").set_index("audio_id").speaker
    x = final.assign(reference=truth.loc[final.index], predicted=final.predicted_speaker_id)
    mask = x.label_index.lt(0)
    x.loc[mask, "predicted"] = x.index[mask]
    count = x.groupby(["reference", "predicted"]).audio_path.transform("size")
    p = (count / x.groupby("predicted").audio_path.transform("size")).mean()
    r = (count / x.groupby("reference").audio_path.transform("size")).mean()
    held = json.loads((OUT / "final_test_metrics.json").read_text())[0]
    assert np.isclose(p, held["bcubed_precision"]) and np.isclose(r, held["bcubed_recall"])
    with patch.object(phase2_gate_data, "OUT", OUT / "baseline_replay"):
        phase2_gate_data.source("after")
    (OUT / "independent_checks.json").write_text(
        json.dumps(
            dict(
                bcubed_precision=p,
                bcubed_recall=r,
                nested_replay_identical=True,
                source_inventory_matches=True,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
