"""Verify the source inventory and hash a deterministic sample against the audit."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("dataset", type=Path)
args = parser.parse_args()
before, after = [Path(f"metadata/{stage}-stat.tsv").read_bytes() for stage in ("before", "after")]
manifest = pd.read_parquet("metadata/audio_manifest.parquet").dropna(subset=["fingerprint"])
sample = manifest.sample(n=min(200, len(manifest)), random_state=2026)
mismatches = 0
for row in sample.itertuples(index=False):
    with (args.dataset / row.relative_path).open("rb") as stream:
        mismatches += hashlib.file_digest(stream, "sha256").hexdigest() != row.fingerprint
result = {
    "inventory_equal": before == after,
    "inventory_size": len(before.splitlines()),
    "inventory_sha256_before": hashlib.sha256(before).hexdigest(),
    "inventory_sha256_after": hashlib.sha256(after).hexdigest(),
    "audio_content_hashes_rechecked": len(sample),
    "audio_content_hash_mismatches": mismatches,
}
Path("reports/source_integrity.json").write_text(json.dumps(result, indent=2) + "\n")
print(result)
if before != after or mismatches:
    raise SystemExit(1)
