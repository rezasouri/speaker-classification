"""Binary inference worker for the official NeMo TitaNet checkpoint."""

import contextlib
import io
import os
import struct
import sys
import traceback

protocol = os.fdopen(os.dup(1), "wb", buffering=0)
os.dup2(2, 1)

with contextlib.redirect_stdout(sys.stderr):
    import numpy as np
    import torch
    from nemo.collections.asr.models import EncDecSpeakerLabelModel

    torch.set_num_threads(2)
    device = sys.argv[2]
    model = EncDecSpeakerLabelModel.restore_from(sys.argv[1], map_location=device)
    model = model.to(device).eval()
    model.preprocessor.featurizer.dither = 0.0
    protocol.write(b"R")
    while header := sys.stdin.buffer.read(8):
        if len(header) != 8:
            break
        data = sys.stdin.buffer.read(struct.unpack("<Q", header)[0])
        try:
            waves = torch.from_numpy(np.load(io.BytesIO(data), allow_pickle=False)).to(device)
            lengths = torch.full((len(waves),), waves.size(1), device=device, dtype=torch.long)
            with torch.inference_mode():
                _, embeddings = model(input_signal=waves, input_signal_length=lengths)
                output = io.BytesIO()
                np.save(output, embeddings.float().cpu().numpy(), allow_pickle=False)
                response = output.getvalue()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            response = b"OOM: TitaNet inference exceeded available CUDA memory"
        except Exception as error:
            traceback.print_exc()
            response = f"ERR: {error}".encode()
        protocol.write(struct.pack("<Q", len(response)))
        protocol.write(response)
