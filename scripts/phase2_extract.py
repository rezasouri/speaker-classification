"""Populate the separate phase-two embedding index using content-addressed resume."""

import argparse
import logging
from pathlib import Path

import pandas as pd
import torch
import yaml

from speaker_classification.pipeline import extract

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", nargs="+", default=["titanet", "eres2netv2", "campp", "ecapa", "wavlm"]
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(2)
    cfg = yaml.safe_load(Path("configs/benchmark.yaml").read_text())
    audio = pd.read_parquet("metadata/audio_manifest.parquet")
    if not Path(cfg["dataset"]).is_dir():
        parser.error(f"Source dataset is unavailable at {cfg['dataset']}")
    cfg.update(output_scope="phase2_full", cache_segments=True)
    completed = extract(
        audio,
        args.models,
        cfg,
        "cuda" if torch.cuda.is_available() else "cpu",
        "reports/phase2/extraction_status.csv",
    )
    print(completed, flush=True)
