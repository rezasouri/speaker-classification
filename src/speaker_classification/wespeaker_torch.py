"""Native PyTorch execution for the official WeSpeaker ResNet293-LM checkpoint."""

import importlib
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import torch

SOURCE_REVISION = "9fecd6cb4f47475d01761d87c826298dff4ef18c"
CHECKPOINT = Path("models/wespeaker293/avg_model.pt")


def load(device: str):
    source = Path("models/wespeaker").resolve()
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != SOURCE_REVISION:
        raise ValueError(f"Unexpected WeSpeaker source revision {revision}")
    if "wespeaker" not in sys.modules:
        # Import the model package without its CLI and diarization dependencies.
        package = ModuleType("wespeaker")
        package.__path__ = [str(source / "wespeaker")]
        sys.modules["wespeaker"] = package
    architecture = importlib.import_module("wespeaker.models.resnet")
    model = architecture.ResNet293(
        embed_dim=256, feat_dim=80, pooling_func="TSTP", two_emb_layer=False
    )
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    state.pop("projection.weight", None)  # Training classifier is outside the embedding graph.
    model.load_state_dict(state)
    model.eval().to(device, memory_format=torch.channels_last)
    return model
