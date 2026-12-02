import sys
import traceback
from pathlib import Path

import numpy as np
import torch

from speaker_classification.audio import audio_segments, discover
from speaker_classification.models import SPECS, adapter, infer

torch.set_num_threads(2)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(torch.__version__, torch.version.cuda, device, flush=True)
root = Path(sys.argv[1])
wave = None
config = {"minimum_seconds": 0.6, "segment_seconds": 3, "segments": 1}
for path in discover(root)[:50]:
    segments = audio_segments(path, config)
    if segments:
        wave = segments[0]
        break
if wave is None:
    raise RuntimeError("No decodable input")
for name in SPECS:
    try:
        model = adapter(name, device)
        output = infer(model, [wave], 1, SPECS[name][2])[0]
        assert output is not None and np.isclose(np.linalg.norm(output), 1)
        print(name, "PASS", output.shape, flush=True)
        del model
    except Exception:
        print(name, "FAILED", flush=True)
        traceback.print_exc()
    finally:
        if device == "cuda":
            torch.cuda.empty_cache()
