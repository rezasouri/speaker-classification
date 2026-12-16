import numpy as np

from speaker_classification.blind import _compatible, _merge, _review


def group(similarities, count=10):
    views = []
    for width, cosine in zip((512, 192, 192, 256), similarities, strict=True):
        view = np.zeros((count, width))
        view[:, 0] = cosine
        view[:, 1] = np.sqrt(1 - cosine**2)
        views.append(view)
    return np.hstack(views) / 2


def test_distinct_subgroups_survive_centroid_merging():
    left = group([1] * 4)
    right = group([0.45, 0.9, 0.45, 0.45])
    matrix = np.vstack([left, right])
    assert left[0] @ right[0] > 0.5
    parts = list(_review(matrix, np.arange(20), 0.5, [0.5] * 4, 2026))
    assert len(parts) == 2
    assert len(_merge(matrix, parts, 0.5, [0.5] * 4)) == 2


def test_three_votes_and_cross_pair_distribution():
    left = group([1] * 4)
    right = group([0.8, 0.7, 0.6, 0.3])
    assert _compatible(left, right, 0.5, [0.7, 0.6, 0.55, 0.5])
    assert not _compatible(left, right, 0.5, [0.7, 0.6, 0.65, 0.5])
    outliers = np.vstack([left[:8], group([0.1] * 4, 2)])
    assert not _compatible(left, outliers, 0.5, [0.5] * 4)


def test_single_model_cli(tmp_path, monkeypatch):
    import json
    import sys
    from pathlib import Path

    import pandas as pd

    from speaker_classification import cli, pipeline

    config = Path("configs/production.yaml").resolve()
    monkeypatch.chdir(tmp_path)
    ids = np.array([f"recording{i:02}" for i in range(20)])
    audio = pd.DataFrame(
        {
            "audio_id": ids,
            "audio_path": ids,
            "duration": 3.0,
            "speech_duration": 2.5,
            "quality_flags": "",
            "exclusion_reason": "",
        }
    )

    for name in ids:
        Path(name).write_bytes(b"sample")

    def extract(rows, names, settings, device, status):
        assert names == ["wespeaker"]
        folder = Path("embeddings") / settings["output_scope"] / names[0]
        folder.mkdir(parents=True)
        vectors = np.random.default_rng(42).normal(0, 0.01, (20, 256))
        vectors[:10, 0] += 1
        vectors[10:, 1] += 1
        np.savez(folder / "vectors.npz", ids=ids, vectors=vectors)
        (folder / "failures.json").write_text("{}")
        return names

    monkeypatch.setattr(pipeline, "manifest", lambda root, minimum, **kwargs: audio)
    monkeypatch.setattr(pipeline, "extract", extract)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "speaker-classification",
            "cluster",
            "--dataset",
            ".",
            "--config",
            str(config),
            "--output",
            "results",
            "--model",
            "wespeaker",
            "--device",
            "cpu",
        ],
    )
    cli.main()
    run = next(Path("results").glob("run-*"))
    assert (run / "report.html").is_file()
    assert len(list(run.glob("SPK_*/*"))) == len(ids)
    summary = json.loads((run / "clustering_summary.json").read_text())
    assert summary["models"] == ["wespeaker"]
    assert summary["clusters"] == 2
