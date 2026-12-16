from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from speaker_classification import audio, models


def test_oom_limit_is_reused():
    sizes = []

    def forward(waves):
        sizes.append(len(waves))
        if len(waves) > 2:
            raise torch.cuda.OutOfMemoryError()
        return torch.ones((len(waves), 3))

    limit = models.BatchLimit(4)
    for _ in range(2):
        result = models.infer(forward, [np.ones(100)] * 8, 4, 3, limit=limit)
        assert all(item is not None for item in result)
    assert sizes == [4] + [2] * 8


def test_shared_audio_resume_and_bypass(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path("clips")
    root.mkdir()
    for i in range(2):
        sf.write(root / f"{i}.wav", np.sin(np.arange(32000) / (9 + i)), 16000)
    rows = audio.manifest(root, 0.6, resume=True)
    checkpoint = Path("weights")
    checkpoint.write_bytes(b"test")
    prepared = []
    calls = []
    original = models.audio_segments

    def prepare(*args):
        prepared.append(args[0])
        return original(*args)

    def adapter(name, device):
        def forward(waves):
            calls.append(len(waves))
            return torch.ones((len(waves), models.SPECS[name][2]))

        return forward

    monkeypatch.setattr(models, "adapter", adapter)
    monkeypatch.setattr(models, "audio_segments", prepare)
    config = {
        "minimum_seconds": 0.6,
        "segment_seconds": 2,
        "segments": 1,
        "batch_size": 8,
        "cache_segments": True,
    }
    for model in ["campp", "titanet"]:
        monkeypatch.setitem(models.WEIGHTS, model, checkpoint)
        models.extract_one(rows, model, config, "cpu")
    assert len(prepared) == 2
    assert calls == [2, 2]
    # Simulate interruption after one of the two TitaNet vectors reached disk.
    for path in Path("cache/vectors").glob("*/*.npy"):
        if np.load(path).shape == (192,):
            path.unlink()
            break
    stats = models.extract_one(rows, "titanet", config, "cpu")
    assert stats["cache_hits"] == 1 and calls[-1] == 1 and len(prepared) == 2
    stats = models.extract_one(
        rows, "titanet", {**config, "no_cache": True, "output_scope": "scratch"}, "cpu"
    )
    assert stats["cache_hits"] == 0 and calls[-1] == 2 and len(prepared) == 4
    monkeypatch.setattr(audio, "decode", lambda path: (_ for _ in ()).throw(AssertionError(path)))
    assert audio.manifest(root, 0.6, resume=True).equals(rows)
