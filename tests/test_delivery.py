import json

import pandas as pd
import pytest

from speaker_classification import pipeline
from speaker_classification.audio import discover
from speaker_classification.delivery import create_run, export_audio


def test_output_collision_and_rescan(tmp_path):
    source = tmp_path / "input"
    paths = [source / name / "clip.wav" for name in ("a", "b")]
    for path in paths:
        path.parent.mkdir(parents=True)
        path.write_bytes(path.parent.name.encode())
    run = create_run(source / "results")
    rows = pd.DataFrame(
        {
            "audio_id": ["a", "b", "c"],
            "audio_path": [*paths, source / "missing.wav"],
            "predicted_speaker_id": ["SPK_0001", "SPK_0001", "UNKNOWN"],
        }
    )
    export_audio(rows, run, False)
    assert rows.copy_error.ne("").tolist() == [False, False, True]
    assert [(run / dest).read_bytes() for dest in rows.export_path[:2]] == [b"a", b"b"]
    assert discover(source) == paths
    assert create_run(source / "results") != run


def test_failed_model_records_error(tmp_path, monkeypatch):
    monkeypatch.setattr(
        pipeline, "manifest", lambda *a, **kw: pd.DataFrame({"exclusion_reason": [""]})
    )
    monkeypatch.setattr(pipeline, "extract", lambda *args: [])
    cfg = {
        "method": "blind_merged",
        "output": tmp_path,
        "minimum_seconds": 0.6,
        "embedding_model": "wespeaker",
    }
    with pytest.raises(RuntimeError, match="wespeaker"):
        pipeline.production(tmp_path, cfg, "cpu")
    failure = next(tmp_path.glob("run-*/error.json"))
    assert json.loads(failure.read_text())["status"] == "FAILED"
    assert not (failure.parent / "clustering_summary.json").exists()
