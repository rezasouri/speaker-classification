"""Index the Phase 2 checkpoint after a successful local gate run."""

import csv
import hashlib
import json
from pathlib import Path

DOCS = Path("docs/gates/phase2")
RUN = Path("reports/gates/phase2")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main():
    with (RUN / "commands.tsv").open() as stream:
        commands = list(csv.DictReader(stream, delimiter="\t"))
    assert len(commands) == 9 and all(item["exit_code"] == "0" for item in commands)
    results = {
        name: json.loads((RUN / name).read_text())
        for name in (
            "replay_verification.json",
            "source_before.json",
            "source_after.json",
            "regression_recomputed.json",
            "phase1_regression_recomputed.json",
            "embedding_integrity.json",
        )
    }
    for item in commands:
        item["exit_code"] = int(item["exit_code"])
        item["elapsed_ms"] = int(item["elapsed_ms"])
    results["commands"] = commands
    results["pytest_summary"] = (RUN / "pytest.log").read_text().splitlines()[-1]
    write_json(DOCS / "verification_summary.json", results)
    (DOCS / "verified_metrics.csv").write_bytes(
        (RUN / "replay_1/baseline_vs_improved.csv").read_bytes()
    )
    (DOCS / "retained_outer_folds.csv").write_bytes((RUN / "retained_outer_folds.csv").read_bytes())
    phase1 = [
        "reports/FINAL_BENCHMARK_REPORT.md",
        "reports/dataset_audit.json",
        "reports/descriptive_clustering_summary.json",
        "reports/descriptive_extraction.csv",
        "reports/descriptive_speaker_labels.parquet",
        "reports/extraction_status.csv",
        "reports/final_test_metrics.json",
        "reports/test_assignments.parquet",
        "reports/verification_test.csv",
        "reports/wespeaker_torch_parity.json",
        "experiments/frozen.yaml",
    ]
    metadata = [
        "metadata/audio_manifest.parquet",
        "metadata/ground_truth.parquet",
        "metadata/ground_truth.csv",
        "metadata/before-stat.tsv",
        *[str(p) for p in Path("metadata/splits").glob("*.parquet")],
    ]
    models = [
        "models/wespeaker293/avg_model.pt",
        "models/wespeaker293/model.onnx",
        "models/titanet/model.nemo",
        "models/eres2netv2/weights.pt",
        "models/campp/weights.pt",
        "models/ecapa/embedding_model.ckpt",
        "models/ecapa/classifier.ckpt",
        "models/ecapa/mean_var_norm_emb.ckpt",
        "models/ecapa/label_encoder.txt",
        "models/ecapa/hyperparams.yaml",
        "models/wavlm/pytorch_model.bin",
        "models/wavlm/config.json",
        "models/wavlm/preprocessor_config.json",
    ]
    categories = {
        "Frozen code and environment": [
            Path("pyproject.toml"),
            Path("uv.lock"),
            *Path("configs").rglob("*"),
            *Path("src").rglob("*.py"),
            *Path("tests").rglob("*.py"),
            *Path("scripts").glob("phase2*"),
        ],
        "Gate companion files": list(DOCS.iterdir()),
        "Original evaluation inputs and Phase 1": [Path(x) for x in metadata + phase1],
        "Model files and replay vector archives": [Path(x) for x in models]
        + [Path(x["path"]) for x in results["embedding_integrity.json"]],
        "Phase 2 original evidence": list(Path("reports/phase2").rglob("*")),
        "Gate-generated evidence": list(RUN.rglob("*")),
    }
    entries = []
    document = [
        "# Phase 2 artifact index",
        "",
        "Paths are relative to the project root. Sizes are bytes. Git preserves the source and small gate companions. Original reports, replay outputs, weights, vector archives and dataset metadata remain workspace artifacts.",
        "",
        "This index and the manifest form a paired catalog. Their bytes are authenticated by the Git checkpoint rather than by a self-referential entry.",
    ]
    for kind, paths in categories.items():
        document.extend(
            ["", f"## {kind}", "", "| Path | Bytes | SHA-256 |", "| --- | ---: | --- |"]
        )
        for path in sorted(set(paths)):
            if (
                not path.is_file()
                or path.suffix == ".pyc"
                or path.name
                in {
                    "evidence_manifest.json",
                    "PHASE2_ARTIFACT_INDEX.md",
                }
            ):
                continue
            row = {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
                "category": kind,
            }
            entries.append(row)
            document.append(f"| `{path}` | {row['bytes']} | `{row['sha256']}` |")
    (DOCS / "PHASE2_ARTIFACT_INDEX.md").write_text("\n".join(document) + "\n")
    write_json(DOCS / "evidence_manifest.json", {"hash_algorithm": "SHA-256", "entries": entries})
    print(f"Indexed {len(entries)} artifacts")


if __name__ == "__main__":
    main()
