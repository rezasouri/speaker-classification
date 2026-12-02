"""Validate the completed real-data run and refresh its implementation status."""

import json
import re
from pathlib import Path

import pandas as pd

reports = Path("reports")
doc = Path("docs/IMPLEMENTATION_STATUS.md")


def read_csv(name: str) -> pd.DataFrame:
    path = reports / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def read_json(name: str) -> dict:
    path = reports / name
    return json.loads(path.read_text()) if path.exists() else {}


audit = read_json("dataset_audit.json")
source = read_json("source_integrity.json")
test = read_json("final_test_metrics.json")
full = read_json("descriptive_clustering_summary.json")
models = read_csv("extraction_status.csv")
benchmark = read_csv("benchmark_results.csv")
counts = read_csv("unknown_speaker_count.csv")
robustness = read_csv("robustness_results.csv")
preprocessing = read_csv("preprocessing_comparison.csv")
splits = [
    pd.read_parquet(f"metadata/splits/{split}.parquet")
    for split in ("calibration", "validation", "test")
]
speaker_sets = [set(split.speaker) for split in splits]
hash_sets = [set(split.fingerprint) for split in splits]
checks = {
    "Dataset audit": bool(audit and audit["decoded"] == 21187 and audit["speakers"] == 20),
    "Split and leakage screening": sum(map(len, speaker_sets)) == len(set.union(*speaker_sets))
    and sum(map(len, hash_sets)) == len(set.union(*hash_sets)),
    "Six-model extraction": len(models) == 6 and bool(models.status.eq("OK").all()),
    "Score verification and clustering": len(benchmark) == 198,
    "Held-out evaluation": test.get("test_recordings") == len(splits[-1]) == 600,
    "Unknown speaker counts": len(counts) == 81
    and set(counts.true_speakers) == {2, 3, 5, 10, 15, 20},
    "Full-dataset descriptive evaluation": bool(full and full["recordings"] == audit["files"]),
    "Robustness evaluation": len(robustness) == 20
    and robustness.groupby("condition").size().eq(2).all(),
    "Preprocessing ablation": len(preprocessing) == 8,
    "Unlabeled CLI": read_json("clustering_summary.json").get("recordings") == 10,
    "Source integrity": bool(
        source and source["inventory_equal"] and source["audio_content_hash_mismatches"] == 0
    ),
    "Unit tests, lint and types": bool(
        re.search(r"\b\d+ passed\b", (reports / "pytest.log").read_text())
    )
    and "All checks passed!" in (reports / "ruff.log").read_text()
    and "0 errors" in (reports / "pyright.log").read_text(),
}
status = doc.read_text()
for phase, passed in checks.items():
    if passed:
        status = status.replace(f"| {phase} | IN_PROGRESS |", f"| {phase} | PASSED |")
doc.write_text(status)
(reports / "evaluation_checks.json").write_text(
    json.dumps({key: bool(value) for key, value in checks.items()}, indent=2) + "\n"
)
print({key: bool(value) for key, value in checks.items()})
