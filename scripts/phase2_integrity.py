"""Confirm the original dataset and phase-one output files remained intact."""

import subprocess
from hashlib import file_digest
from pathlib import Path

import pandas as pd
import yaml

from speaker_classification.benchmark import save_json
from speaker_classification.phase2_study import OUT

ROOT = Path(yaml.safe_load(Path("configs/benchmark.yaml").read_text())["dataset"])
ARTIFACTS = [
    "configs/production.yaml",
    "experiments/frozen.yaml",
    "reports/final_test_metrics.json",
    "reports/descriptive_speaker_labels.parquet",
    "reports/descriptive_clustering_summary.json",
]


def run():
    dataset = subprocess.run(
        ["find", str(ROOT), "-type", "f", "-printf", "%P\t%s\t%T@\n"],
        check=True,
        stdout=subprocess.PIPE,
    ).stdout
    current = b"\n".join(sorted(dataset.splitlines())) + b"\n"
    original = (
        b"\n".join(sorted(Path("metadata/before-stat.tsv").read_bytes().splitlines())) + b"\n"
    )
    audio = pd.read_parquet("metadata/audio_manifest.parquet").dropna(subset=["fingerprint"])
    sample = audio.sample(n=200, random_state=20262)
    mismatches = 0
    for row in sample.itertuples(index=False):
        with Path(row.audio_path).open("rb") as stream:
            mismatches += file_digest(stream, "sha256").hexdigest() != row.fingerprint
    signatures = {}
    for item in ARTIFACTS:
        with Path(item).open("rb") as stream:
            signatures[item] = file_digest(stream, "sha256").hexdigest()
    prior = dict(
        line.split("  ", 1)[::-1]
        for line in (OUT / "phase1_baseline_before.sha256").read_text().splitlines()
    )
    options = subprocess.check_output(
        ["findmnt", "-n", "-T", str(ROOT), "-o", "OPTIONS"], text=True
    ).strip()
    result = {
        "read_only_mount": "ro" in options.split(","),
        "mount_options": options,
        "unchanged_inventory": current == original,
        "total_paths": len(current.splitlines()),
        "rechecked_content_hashes": len(sample),
        "content_mismatches": mismatches,
        "phase1_artifacts_unchanged": signatures == prior,
        "phase1_artifact_sha256": signatures,
    }
    save_json(str(OUT / "source_integrity.json"), result)
    print(result, flush=True)
    if current != original or mismatches or signatures != prior:
        raise SystemExit(1)


if __name__ == "__main__":
    run()
