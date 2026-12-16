from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from speaker_classification.audio import audio_segments, manifest
from speaker_classification.clustering import cluster, coassociation, confidence, cosine
from speaker_classification.dataset import audit
from speaker_classification.evaluation import clustering_metrics, split_groups, trials
from speaker_classification.models import unit


def test_audit_and_immutability(tmp_path, monkeypatch):
    root = tmp_path / "source"
    for name in ("alice", "bob"):
        folder = root / name
        folder.mkdir(parents=True)
        sf.write(folder / "same.wav", 0.2 * np.sin(np.arange(16000) / 10), 16000)
    (root / "broken.wav").write_bytes(b"bad")
    before = {
        p: (p.stat().st_mtime_ns, sha256(p.read_bytes()).digest()) for p in root.rglob("*.wav")
    }
    monkeypatch.chdir(tmp_path)
    Path("metadata").mkdir()
    Path("reports").mkdir()
    details = audit(root, 0.6)
    assert details["cross_speaker_duplicate_groups"] == 1
    assert details["decoded"] == 2
    assert details["exclusions"] == {"INVALID_AUDIO": 1}
    metadata = pd.read_parquet("metadata/audio_manifest.parquet")
    assert "speaker" not in metadata
    assert len(set(metadata.audio_id)) == 3
    assert before == {
        p: (p.stat().st_mtime_ns, sha256(p.read_bytes()).digest()) for p in root.rglob("*.wav")
    }


def test_preprocess_and_unlabeled(tmp_path):
    p = tmp_path / "valid.wav"
    sf.write(p, np.repeat(np.sin(np.arange(16000) / 12)[:, None], 2, axis=1), 8000)
    audio = manifest(tmp_path, 0.6)
    assert audio.channels.iloc[0] == 2
    segments = audio_segments(p, {"minimum_seconds": 0.6, "segment_seconds": 1, "segments": 2})
    assert len(segments) == 2 and all(len(segment) == 16000 for segment in segments)


@pytest.mark.parametrize(
    ("pred", "precision", "recall", "coverage"),
    [
        ([3, 3, 7, 7], 1, 1, 1),
        ([0, 0, 0, 0], 1 / 3, 1, 1),
        ([0, 3, 1, 1], 1, 0.5, 1),
        ([0, 1, 2, 3], 0, 0, 1),
        ([-1, -1, -1, -1], 0, 0, 0),
        ([0, 1, 0, 1], 0, 0, 1),
    ],
)
def test_known_metrics(pred, precision, recall, coverage):
    result = clustering_metrics(np.array(["a", "a", "b", "b"]), np.array(pred))
    assert result["pairwise_precision"] == pytest.approx(precision)
    assert result["pairwise_recall"] == pytest.approx(recall)
    assert result["coverage"] == coverage


def test_unknown_k_and_consensus():
    embeddings = unit(np.array([[1.0, 0], [1.0, 0.01], [0, 1.0], [0.01, 1.0], [-1.0, 0]]))
    scores = cosine(embeddings)
    first = cluster(scores, "complete", 0.9, 1, 2)
    second = cluster(scores, "average", 0.9, 1, 2)
    assert first[0] == first[1] and first[2] == first[3]
    assert len(set(first)) == 3
    assert np.array_equal(coassociation([first, second]) >= 0.5, first[:, None] == first[None, :])
    assert np.all((confidence(scores, first, 0.9) >= 0) & (confidence(scores, first, 0.9) <= 1))
    with pytest.raises(ValueError):
        unit(np.array([1.0, np.nan]))


def test_speaker_disjoint_and_balanced_trials():
    y = np.repeat(np.arange(20), 8)
    partitions = split_groups(y, 2026)
    assert all(
        np.array_equal(indices, split_groups(y, 2026)[name]) for name, indices in partitions.items()
    )
    speaker_sets = [set(y[indices]) for indices in partitions.values()]
    assert [len(group) for group in speaker_sets] == [10, 5, 5]
    assert len(set.union(*speaker_sets)) == sum(map(len, speaker_sets))
    a, b, same = trials(y[partitions["test"]], 2026, 9)
    labels = y[partitions["test"]]
    assert np.array_equal(labels[a] == labels[b], same.astype(bool))


def test_cache_resume_and_invalidation(tmp_path, monkeypatch):
    import torch

    from speaker_classification import models

    root = tmp_path / "input"
    root.mkdir()
    path = root / "audio.wav"
    sf.write(path, 0.1 * np.sin(np.arange(32000) / 9), 16000)
    audio = manifest(root, 0.6)
    monkeypatch.chdir(tmp_path)
    checkpoint = Path("checkpoint.pt")
    checkpoint.write_bytes(b"weight revision 1")
    monkeypatch.setitem(models.WEIGHTS, "ecapa", checkpoint)
    calls = []

    def fixture_adapter(name, device):
        def forward(waves):
            calls.append(tuple(waves.shape))
            return torch.ones((len(waves), 192))

        return forward

    monkeypatch.setattr(models, "adapter", fixture_adapter)
    settings = {"minimum_seconds": 0.6, "segment_seconds": 1, "segments": 2, "batch_size": 8}
    assert models.extract_one(audio, "ecapa", settings, "cpu")["count"] == 1
    assert len(calls) == 1
    models.extract_one(audio, "ecapa", settings, "cpu")
    assert len(calls) == 1
    models.extract_one(audio, "ecapa", {**settings, "segment_seconds": 2}, "cpu")
    assert len(calls) == 2
    checkpoint.write_bytes(b"weight revision 2")
    models.extract_one(audio, "ecapa", settings, "cpu")
    assert len(calls) == 3


def test_voting_uses_model_calibration():
    from speaker_classification.benchmark import get_similarity

    data = {
        "a": np.array([[1.0, 0.4], [0.4, 1.0]]),
        "b": np.array([[1.0, 0.8], [0.8, 1.0]]),
        "c": np.array([[1.0, 0.75], [0.75, 1.0]]),
    }
    metadata = {"thresholds": {"a": 0.3, "b": 0.7, "c": 0.9}}
    candidate = {"model": "ensemble", "strategy": "majority"}
    decisions = get_similarity(data, candidate, metadata)
    assert decisions[0, 1] == pytest.approx(2 / 3)
    assert (
        cluster(decisions, "complete", 0.65, 1, 2026)[0]
        == cluster(decisions, "complete", 0.65, 1, 2026)[1]
    )


def test_sparse_neighbors_are_deterministic():
    from speaker_classification.scalability import sparse_labels

    rng = np.random.default_rng(2026)
    samples = np.r_[rng.normal((1, 0), 0.02, (12, 2)), rng.normal((0, 1), 0.02, (12, 2))]
    identifiers = np.asarray([str(i) for i in range(len(samples))])
    model = {"ecapa": dict(zip(identifiers, unit(samples), strict=True))}
    frozen = {
        "selection": {"model": "ecapa", "threshold": 0.7},
        "calibration": {},
        "sparse": {"neighbors": 15, "resolution": 1, "refine": True},
    }
    first, *_ = sparse_labels(model, identifiers, frozen, {"seed": 2026})
    second, *_ = sparse_labels(model, identifiers, frozen, {"seed": 2026})
    assert np.array_equal(first, second)
    assert len(np.unique(first)) == 2


def test_kaldi_batch_prefix_preserves_features():
    import torch
    from torchaudio.compliance.kaldi import fbank

    from speaker_classification.models import kaldi_frame_prefix

    rng = np.random.default_rng(2026)
    for length in (12261, 32127, 50433, 79919, 80000):
        wave = torch.from_numpy(rng.standard_normal((1, length), dtype=np.float32))
        original = fbank(wave, num_mel_bins=80, sample_frequency=16000, dither=0)
        prefix = fbank(
            wave[:, : kaldi_frame_prefix(length)], num_mel_bins=80, sample_frequency=16000, dither=0
        )
        assert torch.equal(original, prefix)


def test_production_writes_all_rejected_audio(tmp_path, monkeypatch):
    from speaker_classification.pipeline import production

    source = tmp_path / "input"
    source.mkdir()
    (source / "invalid.wav").write_bytes(b"broken")
    sf.write(source / "silence.wav", np.zeros(16000), 16000)
    monkeypatch.chdir(tmp_path)
    Path("reports").mkdir()
    Path("frozen.yaml").write_text(
        "selection: {model: ecapa}\nextraction: {}\nacceptance_threshold: 0.0\n"
    )
    summary = production(
        source, {"frozen": "frozen.yaml", "minimum_seconds": 0.6, "dense_limit": 50}, "cpu"
    )
    labels = pd.read_parquet(Path(summary["output"]) / "speaker_labels.parquet")
    assert summary["clusters"] == 0
    assert set(labels.status) == {"INVALID_AUDIO", "INSUFFICIENT_SPEECH"}
    assert labels.predicted_speaker_id.eq("UNKNOWN").all()


def test_silero_selected_callback_can_reject_energy_active_wave(tmp_path, monkeypatch):
    import silero_vad

    from speaker_classification import models

    root = tmp_path / "input"
    root.mkdir()
    sf.write(root / "tone.wav", 0.1 * np.sin(np.arange(32000) / 9), 16000)
    audio = manifest(root, 0.6)
    monkeypatch.chdir(tmp_path)
    checkpoint = Path("checkpoint.pt")
    checkpoint.write_bytes(b"fixture")
    monkeypatch.setitem(models.WEIGHTS, "ecapa", checkpoint)
    calls = []
    monkeypatch.setattr(silero_vad, "load_silero_vad", lambda **kwargs: object())

    def reject(wave, model, sampling_rate):
        calls.append(sampling_rate)
        return []

    monkeypatch.setattr(silero_vad, "get_speech_timestamps", reject)
    settings = dict(vad="silero", minimum_seconds=0.6, segment_seconds=2, segments=1, batch_size=1)
    assert models.extract_one(audio, "ecapa", settings, "cpu")["count"] == 0
    assert calls == [16000]
