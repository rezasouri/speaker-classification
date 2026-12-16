import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from speaker_classification.phase2 import (
    initial_core,
    merge_cores,
    normalized,
    prototypes,
    refine,
    update_prototypes,
    verify,
)


def settings(**overrides):
    return {
        "core_seconds": 2,
        "core_method": "average",
        "seed": 2026,
        "minimum_core": 2,
        "strategy": "super4",
        "prototype": "robust",
        "margin": 0.05,
        "merge": "off",
        "iterations": 3,
        **overrides,
    }


def calibrate(names=("wespeaker", "titanet", "eres2netv2", "campp", "ecapa", "wavlm")):
    return {
        "models": {
            name: {
                "floors": [0.5] * 7,
                "logistic": [[10, -5]] * 7,
                "weights": [1] * 7,
                "weight": 1,
                "global_floor": 0.5,
            }
            for name in names
        },
        "fusion": [[2] * len(names), -len(names)],
    }


def test_core_excludes_quality_and_short_audio():
    matrix = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    labels = initial_core(
        matrix, np.array([5, 6, 1, 5]), np.array([1, 1, 1, 0], dtype=bool), settings(), 0.5
    )
    assert labels[0] == labels[1] >= 0
    assert (labels[2:] == -1).all()


@pytest.mark.parametrize("kind", ["single", "robust", "medoid", "weighted", "multiple"])
def test_prototype_vector_geometry(kind):
    x = normalized(np.array([[1.0, 0.0], [1.0, 0.01], [1.0, 0.02], [1.0, -0.01], [0.0, 1.0]]))
    p = prototypes(x, kind, np.arange(1, 6))
    assert np.isclose(np.linalg.norm(p, axis=1), 1).all()
    assert p.shape[1] == x.shape[1]
    if kind == "robust":
        assert p[0, 0] > 0.99
    if kind == "medoid":
        assert any(np.array_equal(p[0], row) for row in x)


def test_missing_models_and_reassignment_margin():
    rule = calibrate()
    x = np.tile([[[0.95, 0.60], [0.85, 0.83]]], (6, 1, 1)).astype(float)
    x[3:, 0] = np.nan
    _, ok, _, votes, _, _ = verify(x, np.array([1.0, 2.0]), rule, "super4", 0.05)
    assert not ok.any()
    assert votes[:, 0].sum() == 3
    x[3, 0] = [0.93, 0.6]
    _, ok, _, _, _, _ = verify(x, np.array([1.0, 2.0]), rule, "super4", 0.05)
    assert list(ok) == [True, False]


def test_fusion_handles_missing_and_does_not_count_it_as_agreement():
    calibration = calibrate(("wespeaker", "titanet", "campp"))
    raw = np.array([[[0.9, 0.3]], [[0.92, 0.4]], [[np.nan, np.nan]]])
    choice, accept, score, votes, _, _ = verify(raw, np.array([3.0]), calibration, "logistic", 0.05)
    assert choice[0] == 0 and accept[0] and votes[:, 0].sum() == 2
    assert 0 < score[0] < 1


def test_transitive_merge_is_blocked_by_original_anchor_evidence():
    angles = np.repeat(np.deg2rad([0, 40, 80]), 3)
    x = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    before = np.repeat(np.arange(3), 3)
    out, history = merge_cores(
        before, x, {"wespeaker": x}, calibrate(("wespeaker",)), settings(merge="aggressive")
    )
    assert out[0] != out[-1]
    assert len(set(out)) == 2 and any(row["decision"] == "reject" for row in history)


def test_rollback_prevents_outlier_from_updating_prototypes():
    anchors = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    reliable = np.array([0, 0, -1])
    labels = np.zeros(3, dtype=int)
    update, rolled_back = update_prototypes(
        reliable, labels, np.array([False, False, True]), anchors
    )
    assert np.array_equal(reliable, update)
    assert rolled_back == [2]


def test_novel_group_and_singleton_are_distinguished():
    x = np.array([[1.0, 0.0, 0.0]] * 2 + [[0.0, 1.0, 0.0]] * 3 + [[0.0, 0.0, 1.0]])
    vectors = {name: x for name in ("wespeaker", "titanet", "campp")}
    d = np.array([3, 4, 1, 1, 1, 1], dtype=float)
    options = settings(strategy="unanimous")
    quality = np.ones(6, bool)
    result = refine(vectors, d, quality, calibrate(tuple(vectors)), options)
    assert result.details["confirmed_new_clusters"] == 1
    assert result.labels[2] == result.labels[4] >= 0
    assert result.labels[-1] == -1 and result.status[-1] == "UNCERTAIN"
    assert result.details["iterations"] < options["iterations"]
    assert np.array_equal(
        result.labels, refine(vectors, d, quality, calibrate(tuple(vectors)), options).labels
    )


def test_phase2_real_cached_audio_without_label_inputs():
    from speaker_classification.benchmark import load_vectors
    from speaker_classification.evaluation import clustering_metrics
    from speaker_classification.phase2_study import align

    config_path = Path("configs/production_phase2.yaml")
    panel_path = Path("metadata/splits/test.parquet")
    if not (config_path.exists() and panel_path.exists()):
        pytest.skip("local audited real-data cache is unavailable")
    config = yaml.safe_load(config_path.read_text())
    calibration_path = Path(config["calibration"])
    if not calibration_path.is_file() or not Path("metadata/audio_manifest.parquet").is_file():
        pytest.skip("local Phase 2 calibration or audio manifest unavailable")
    calibration = json.loads(calibration_path.read_text())
    missing = [
        name
        for name in calibration["models"]
        if not (Path("embeddings") / name / "vectors.npz").is_file()
    ]
    if missing:
        pytest.skip(f"Phase 2 embedding archives unavailable: {missing}")
    truth = pd.read_parquet(panel_path).groupby("speaker", group_keys=False).head(30)
    features = truth[["audio_id"]].merge(
        pd.read_parquet("metadata/audio_manifest.parquet")[["audio_id", "speech_duration"]],
        on="audio_id",
        validate="one_to_one",
    )
    vectors = align(features, {name: load_vectors(name) for name in calibration["models"]})
    d = features.speech_duration.to_numpy()
    labels = refine(vectors, d, np.ones(len(d), bool), calibration, config).labels
    gold = truth.set_index("audio_id").loc[features.audio_id, "speaker"].to_numpy()
    assert clustering_metrics(gold, labels)["pairwise_precision"] >= 0.95
