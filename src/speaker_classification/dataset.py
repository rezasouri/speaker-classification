"""Labeled dataset preparation. Labels are exported separately from the audio manifest."""

import json
from pathlib import Path

from .audio import manifest


def audit(root: Path, minimum: float) -> dict:
    audio = manifest(root, minimum)
    truth = audio[["audio_id", "relative_path", "fingerprint"]].copy()
    truth["speaker"] = truth.relative_path.map(lambda path: Path(path).parts[0])
    truth.loc[truth.relative_path.map(lambda path: len(Path(path).parts) < 2), "speaker"] = None
    labeled = audio.merge(truth.loc[:, ["audio_id", "speaker"]], on="audio_id")
    duplicate = labeled[labeled.fingerprint.notna() & labeled.fingerprint.duplicated(False)]
    conflicting = duplicate.groupby("fingerprint").speaker.nunique()
    decoded = audio[audio.decode_status == "OK"]
    counts = labeled.groupby("speaker").duration.agg(["size", "sum"])
    summary = {
        "files": len(audio),
        "speakers": len(counts),
        "decoded": len(decoded),
        "duration_hours": float(decoded.duration.sum() / 3600),
        "duration_seconds_quantiles": decoded.duration.quantile(
            [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]
        ).to_dict(),
        "exclusions": audio.loc[audio.exclusion_reason != "", "exclusion_reason"]
        .value_counts()
        .to_dict(),
        "empty_files": int((audio.file_size == 0).sum()),
        "duplicate_files": len(duplicate),
        "duplicate_groups": duplicate.fingerprint.nunique(),
        "cross_speaker_duplicate_groups": int((conflicting > 1).sum()),
        "sample_rates": decoded.sample_rate.value_counts().to_dict(),
        "recording_count_imbalance": float(counts["size"].max() / counts["size"].min()),
        "speakers_detail": counts.rename(columns={"size": "recordings", "sum": "seconds"}).to_dict(
            "index"
        ),
    }
    audio.to_parquet("metadata/audio_manifest.parquet", index=False)
    truth.to_parquet("metadata/ground_truth.parquet", index=False)
    truth.to_csv("metadata/ground_truth.csv", index=False)
    Path("reports/dataset_audit.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    lines = [
        "# Dataset audit",
        "",
        f"- Recordings: {len(audio):,}",
        f"- Decoded: {len(decoded):,}",
        f"- Labeled speakers: {len(counts)}",
        f"- Duration: {summary['duration_hours']:.2f} h",
        f"- Duplicate files: {len(duplicate)}",
        f"- Cross-speaker duplicate groups: {summary['cross_speaker_duplicate_groups']}",
        f"- Exclusions: {summary['exclusions']}",
        "",
        "See dataset_audit.json for details.",
    ]
    Path("reports/dataset_audit.md").write_text("\n".join(lines) + "\n")
    return summary
