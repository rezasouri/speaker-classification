"""Resolve caller paths, check the selected runtime, then run clustering."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import yaml
from setup_models import matches

from speaker_classification import cli
from speaker_classification.audio import discover
from speaker_classification.blind import MODELS
from speaker_classification.models import SPECS, THREED_COMMIT, WEIGHTS
from speaker_classification.wespeaker_torch import CHECKPOINT, SOURCE_REVISION

PROJECT = Path(__file__).resolve().parents[1]
GIB = 1024**3


def check_disk(requirements):
    disks = {}
    for path, amount in requirements:
        while not path.exists():
            path = path.parent
        device = path.stat().st_dev
        disks.setdefault(device, [path, 0])[1] += amount
    for path, needed in disks.values():
        free = shutil.disk_usage(path).free
        print(f"Disk {path}: {free / GIB:.1f} GiB free, estimated {needed / GIB:.1f} GiB needed")
        if free < needed:
            raise OSError(f"Insufficient space on {path}")


def check_runtime(names, device):
    for tool in ("git", "ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise RuntimeError(f"Missing {tool}")
    ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    print(f"RAM: {ram / GIB:.1f} GiB")
    if ram < 8 * GIB:
        print("Low RAM: use a small batch size and a small dataset.", file=sys.stderr)
    if device != "cpu" and torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"GPU: {torch.cuda.get_device_name()} ({free / GIB:.1f}/{total / GIB:.1f} GiB free)")
    elif device == "cuda":
        raise RuntimeError("CUDA unavailable. Check your driver or use --device cpu.")
    else:
        print("Device: CPU")
    hashes = json.loads(Path("configs/model_checksums.json").read_text())
    for name in names:
        path = CHECKPOINT if name == "wespeaker" else WEIGHTS[name]
        if not matches(path, hashes[name]):
            raise RuntimeError(f"Missing or invalid weights: {path}. Run install.sh.")
        print(f"{name} {SPECS[name][1]} SHA-256 OK")
    for folder, rev, uses in [
        ("3d-speaker", THREED_COMMIT, {"campp", "eres2netv2"}),
        ("wespeaker", SOURCE_REVISION, {"wespeaker"}),
    ]:
        if uses.intersection(names):
            current = subprocess.check_output(
                ["git", "-C", f"models/{folder}", "rev-parse", "HEAD"], text=True
            ).strip()
            if current != rev:
                raise RuntimeError(f"Unexpected {folder} revision. Run install.sh.")
    if "titanet" in names and not os.access("models/nemo-worker/.venv/bin/python", os.X_OK):
        raise RuntimeError("Missing TitaNet worker. Run install.sh.")


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--check", action="store_true")
    for key in ("dataset", "config", "output"):
        parser.add_argument("--" + key, type=lambda value: Path(value).expanduser().resolve())
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--model", choices=["all", *MODELS])
    opts, rest = parser.parse_known_args()
    os.chdir(PROJECT)
    if "--help" in rest or "-h" in rest:
        sys.argv = ["run.sh", "cluster", "--help"]
        cli.main()
        return
    config = yaml.safe_load((opts.config or Path("configs/production.yaml")).read_text())
    if config.get("method") != "blind_merged":
        parser.error("The customer launcher requires method: blind_merged")
    model = opts.model or config.get("embedding_model", "all")
    names = MODELS if model == "all" else (model,)
    if not opts.check and not opts.dataset:
        parser.error("--dataset is required")
    check_runtime(names, opts.device)
    requirements = [(PROJECT, 0)]
    if opts.dataset:
        files = discover(opts.dataset)
        if not files:
            parser.error("No supported recordings found")
        output = opts.output or Path(config.get("output", "reports")).expanduser().resolve()
        requirements.append((output, sum(p.stat().st_size for p in files)))
        if len(names) > 1:
            staging = PROJECT if "--resume" in rest else Path(tempfile.gettempdir())
            segments = config["segment_seconds"] * config["segments"] * 64000
            requirements.append((staging, len(files) * segments))
    check_disk(requirements)
    if opts.check:
        return
    sys.argv = ["run.sh", "cluster", "--device", opts.device, "--model", model, *rest]
    for key in ("dataset", "config", "output"):
        if path := getattr(opts, key):
            sys.argv.extend(["--" + key, str(path)])
    cli.main()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"Preflight failed: {error}")
