"""Use NVIDIA's official runtime in a separate locked environment."""

import io
import struct
import subprocess
from pathlib import Path

import numpy as np
import torch


class TitaNet:
    def __init__(self, path: Path, device: str, log_dir: Path = Path("reports")):
        python = Path("models/nemo-worker/.venv/bin/python")
        self.log_path = log_dir / "titanet-worker.log"
        with self.log_path.open("ab") as log:
            self.process = subprocess.Popen(
                [str(python), "-u", "scripts/titanet_worker.py", str(path.resolve()), device],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
            )
        assert self.process.stdout is not None
        if self.process.stdout.read(1) != b"R":
            self.close()
            raise RuntimeError(f"NeMo failed to initialize. See {self.log_path}")

    def __call__(self, waves: torch.Tensor) -> torch.Tensor:
        stdin, stdout = self.process.stdin, self.process.stdout
        assert stdin is not None and stdout is not None
        array = io.BytesIO()
        np.save(array, waves.numpy(), allow_pickle=False)
        stdin.write(struct.pack("<Q", array.tell()))
        stdin.write(array.getbuffer())
        stdin.flush()
        header = stdout.read(8)
        if len(header) != 8:
            raise RuntimeError(f"NeMo worker exited. See {self.log_path}")
        payload = stdout.read(struct.unpack("<Q", header)[0])
        if payload.startswith(b"OOM"):
            raise torch.cuda.OutOfMemoryError(payload.decode())
        if payload.startswith(b"ERR"):
            raise RuntimeError(payload.decode())
        return torch.from_numpy(np.load(io.BytesIO(payload), allow_pickle=False))

    def close(self):
        if self.process.stdin:
            self.process.stdin.close()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

    def __del__(self):
        if hasattr(self, "process") and self.process.poll() is None:
            self.close()


def load_titanet(path: Path, device: str, log_dir: Path = Path("reports")) -> TitaNet:
    return TitaNet(path, device, log_dir)
