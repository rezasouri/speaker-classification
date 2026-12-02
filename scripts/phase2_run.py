"""Run frozen phase-two refinement on the benchmark or a new audio directory."""

import argparse
from pathlib import Path

from speaker_classification.phase2_run import run_full, run_unlabeled

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/production_phase2.yaml"))
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    if args.dataset:
        run_unlabeled(
            args.dataset, args.config, args.output or Path("reports/phase2_production"), args.device
        )
    else:
        run_full(
            args.config, args.output or Path("reports/phase2"), require_full=not args.allow_partial
        )
