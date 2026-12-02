"""Verify retained Phase 2 evidence using the frozen implementation."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from speaker_classification.benchmark import load_vectors
from speaker_classification.evaluation import clustering_metrics
from speaker_classification.phase2 import MODELS, refine
from speaker_classification.phase2_run import (
    checkpoint_status,
    evaluate_full,
    predict,
    sources_for_full,
)
from speaker_classification.phase2_study import align, read_panel

OUT = Path("reports/gates/phase2")
BASE = Path("reports/phase2")
CONFIG = Path("configs/production_phase2.yaml")


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source(stage):
    root = yaml.safe_load(Path("configs/benchmark.yaml").read_text())["dataset"]
    opts = subprocess.check_output(
        ["findmnt", "-n", "-T", root, "-o", "OPTIONS"], text=True
    ).strip()
    assert "ro" in opts.split(","), opts
    rows = subprocess.check_output(["find", root, "-type", "f", "-printf", "%P\t%s\t%T@\n"])
    current = b"\n".join(sorted(rows.splitlines())) + b"\n"
    old = Path("metadata/before-stat.tsv").read_bytes()
    assert sorted(old.splitlines()) == sorted(rows.splitlines())
    audio = pd.read_parquet("metadata/audio_manifest.parquet").dropna(subset=["fingerprint"])
    sample = audio.sample(n=200, random_state=20262)
    for row in sample.itertuples(index=False):
        assert digest(row.audio_path) == row.fingerprint, row.audio_id
    value = {
        "paths": len(rows.splitlines()),
        "audio_manifest_rows": len(audio),
        "inventory_sha256": hashlib.sha256(current).hexdigest(),
        "checked_audio_sha256": len(sample),
        "sample_seed": 20262,
        "mismatches": 0,
        "mount_options": opts,
    }
    save(f"source_{stage}.json", value)
    if stage == "after":
        assert json.loads((OUT / "source_before.json").read_text()) == value


def partition(values):
    return pd.factorize(pd.Series(values), sort=False)[0]


def compare_outputs(first, second):
    a = first.sort_values("audio_id").reset_index(drop=True)
    b = second.sort_values("audio_id").reset_index(drop=True)
    for key in ("audio_id", "status", "model_support", "cluster_size"):
        pd.testing.assert_series_equal(a[key], b[key], check_dtype=False)
    for key in ("predicted_speaker_id", "candidate_id"):
        assert np.array_equal(partition(a[key]), partition(b[key])), key
    for key in ("pair_verification_evidence", "cluster_cohesion_cosine"):
        np.testing.assert_allclose(a[key], b[key], rtol=0, atol=1e-7, equal_nan=True)
    return len(a)


def replay():
    cfg = yaml.safe_load(CONFIG.read_text())
    calibration_file = Path(cfg["calibration"])
    assert (
        calibration_file.read_bytes()
        == Path("docs/gates/phase2/frozen_calibration.json").read_bytes()
    )
    subprocess.run(["sha256sum", "-c", str(BASE / "frozen_config.sha256")], check=True)
    cal = json.loads(calibration_file.read_text())
    assert cfg["strategy"] == "wespeaker" and cfg["prototype"] == "robust"
    assert cfg["core_method"] == "sparse" and cfg["merge_multimodel"] and cfg["seed"] == 2026
    audio = pd.read_parquet("metadata/audio_manifest.parquet")
    ids = set(audio.audio_id)
    expected_ids = None
    archive_checks = []
    import torch

    from speaker_classification.models import SPECS, WEIGHTS
    from speaker_classification.wespeaker_torch import CHECKPOINT, SOURCE_REVISION, load

    assert load.__module__ == "speaker_classification.wespeaker_torch"
    for checkpoint, model in [
        (CHECKPOINT, "wespeaker_native"),
        *[(p, n) for n, p in WEIGHTS.items()],
    ]:
        scope = (
            "reports/descriptive_extraction.csv"
            if model == "wespeaker_native"
            else "reports/extraction_status.csv"
        )
        lookup = "wespeaker" if model == "wespeaker_native" else model
        recorded = pd.read_csv(scope).set_index("model").loc[lookup]
        assert digest(checkpoint) == recorded.sha256
    for model in MODELS:
        full_scope = "descriptive" if model == "wespeaker" else "phase2_full"
        for scope in ("", full_scope):
            path = Path("embeddings") / scope / model / "vectors.npz"
            with np.load(path, allow_pickle=False) as archive:
                keys, vec = archive["ids"], archive["vectors"]
                maximum_error = float(np.max(np.abs(np.linalg.norm(vec, axis=1) - 1)))
                assert len(set(keys)) == len(keys) and set(keys) <= ids
                assert vec.shape == (len(keys), SPECS[model][2])
                assert np.isfinite(vec).all() and maximum_error < 0.001
                assert len(keys) == (20600 if scope else 2307)
                if scope:
                    if expected_ids is None:
                        expected_ids = set(keys)
                    assert set(keys) == expected_ids
                archive_checks.append(
                    {
                        "path": str(path),
                        "sha256": digest(path),
                        "count": len(keys),
                        "dimension": vec.shape[1],
                        "max_norm_error": maximum_error,
                    }
                )
    availability = checkpoint_status(sources_for_full(), audio)
    assert availability.checksum_matches.all()
    availability.to_csv(OUT / "checkpoint_verification.csv", index=False)
    save("embedding_integrity.json", archive_checks)
    sources = sources_for_full()
    archived = pd.read_parquet(BASE / "final_speaker_labels.parquet")
    for run in (1, 2):
        output = OUT / f"replay_{run}"
        current, stats = predict(audio, sources, cfg, cal, output)
        assert compare_outputs(archived, current) == 21187
        assert stats["confirmed_clusters"] == 24
        assert stats["unresolved"] == 67 and stats["unresolved_candidate_clusters"] == 4
        for kind in ("merge", "reassignment"):
            pd.testing.assert_frame_equal(
                pd.read_parquet(BASE / f"{kind}_history.parquet"),
                pd.read_parquet(output / f"{kind}_history.parquet"),
                check_dtype=False,
                atol=1e-7,
            )
        evaluate_full(current, output)
        computed = pd.read_csv(output / "baseline_vs_improved.csv")
        recorded = pd.read_csv(BASE / "baseline_vs_improved.csv")
        pd.testing.assert_frame_equal(computed, recorded, check_dtype=False, atol=1e-12)
    assert (
        compare_outputs(
            p1 := pd.read_parquet(OUT / "replay_1/final_speaker_labels.parquet"),
            pd.read_parquet(OUT / "replay_2/final_speaker_labels.parquet"),
        )
        == 21187
    )
    assert int(p1.status.eq("ACCEPTED").sum()) == 20533
    panel = read_panel()
    panel = panel.loc[panel.original_split.eq("test")].reset_index(drop=True)
    vectors = align(panel, {name: load_vectors(name) for name in MODELS})
    result = refine(
        vectors,
        panel.speech_duration.to_numpy(),
        panel.quality_flags.fillna("").eq("").to_numpy(),
        cal,
        cfg,
    )
    metrics = clustering_metrics(panel.speaker.to_numpy(), result.labels)
    stored = json.loads((BASE / "final_test_metrics.json").read_text())["refined"]
    assert all(abs(metrics[k] - stored[k]) < 1e-12 for k in metrics)
    save("regression_recomputed.json", metrics)
    splits = pd.read_parquet(BASE / "cv_splits.parquet")
    for _, fold in splits.groupby("fold"):
        for field in ("speaker", "audio_id", "fingerprint"):
            parts = [set(group[field]) for _, group in fold.groupby("part")]
            assert len(parts) == 3 and sum(map(len, parts)) == len(set.union(*parts))
    outer = pd.read_csv(BASE / "cross_validation_results.csv")
    outer.loc[outer.fold.str.startswith("outer_")].to_csv(
        OUT / "retained_outer_folds.csv", index=False
    )
    save(
        "replay_verification.json",
        {
            "recordings": 21187,
            "runs": 2,
            "partitions_match_archive": True,
            "partitions_match_each_other": True,
            "candidate_partitions_match": True,
            "decision_logs_match": True,
            "original_regression_recomputed": True,
            "outer_split_disjointness_verified": True,
            "outer_fold_metrics_source": "retained",
            "torch_version": torch.__version__,
            "wespeaker_source_revision": SOURCE_REVISION,
        },
    )


def phase1_regression():
    frozen = Path("experiments/frozen.yaml")
    assert frozen.read_bytes() == Path("docs/gates/phase2/frozen_phase1.yaml").read_bytes()
    archived = pd.read_parquet("reports/test_assignments.parquet")
    held = pd.read_parquet("metadata/splits/test.parquet").set_index("audio_id")
    assert len(archived) == 600 and archived.audio_id.is_unique
    assert set(archived.audio_id) == set(held.index)
    assert np.array_equal(archived.speaker, held.loc[archived.audio_id, "speaker"])
    metrics = clustering_metrics(archived.speaker.to_numpy(), archived.predicted_cluster.to_numpy())
    original = json.loads(Path("reports/final_test_metrics.json").read_text())["all"]
    assert all(abs(metrics[k] - original[k]) < 1e-12 for k in metrics)
    save("phase1_regression_recomputed.json", metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("before", "after", "replay", "phase1_regression"))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if args.stage == "replay":
        replay()
    elif args.stage == "phase1_regression":
        phase1_regression()
    else:
        source(args.stage)
