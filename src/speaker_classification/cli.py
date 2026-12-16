"""Command line entry points for the local speaker clustering workflow."""

import argparse
import logging
import platform
import sys
from pathlib import Path

import yaml

LOG = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in (
        "audit",
        "extract",
        "benchmark",
        "evaluate",
        "cluster",
        "report",
        "robustness",
        "describe",
    ):
        sub = commands.add_parser(command)
        sub.add_argument(
            "--config",
            type=Path,
            default=Path(
                "configs/production.yaml"
                if command in {"cluster", "describe"}
                else "configs/benchmark.yaml"
            ),
        )
        if command in {"audit", "extract", "cluster"}:
            sub.add_argument("--dataset", type=Path)
        if command in {"extract", "cluster", "robustness", "describe"}:
            sub.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        if command == "cluster":
            from .blind import MODELS

            sub.add_argument(
                "--model",
                choices=("all", *MODELS),
                help="Use one embedding model or all four (default) for blind clustering",
            )
        if command == "evaluate":
            sub.add_argument("--split", choices=["test"], default="test")
        if command == "extract":
            sub.add_argument("--models", nargs="+")
            sub.add_argument("--full", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for folder in ("metadata", "reports", "experiments", "cache", "models", "embeddings"):
        Path(folder).mkdir(exist_ok=True)
    config = yaml.safe_load(args.config.read_text())
    if args.command == "cluster" and args.model is not None:
        if config.get("method") != "blind_merged":
            parser.error("--model requires the blind_merged method")
        config["embedding_model"] = args.model
    root = Path(getattr(args, "dataset", None) or config.get("dataset", "."))
    if args.command == "audit":
        from .dataset import audit

        result = audit(root, config["minimum_seconds"])
        print({key: value for key, value in result.items() if key != "speakers_detail"})
        return
    if args.command == "benchmark":
        from .benchmark import benchmark

        benchmark(config)
        return
    if args.command == "evaluate":
        from .pipeline import evaluate

        evaluate(config)
        return
    if args.command == "report":
        from .pipeline import report

        report()
        return
    import torch

    torch.set_num_threads(2)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but PyTorch cannot access it")
    LOG.info("Python %s, torch %s, device %s", platform.python_version(), torch.__version__, device)
    if args.command == "extract":
        import pandas as pd

        from .benchmark import prepare
        from .pipeline import extract

        if args.dataset:
            from .dataset import audit

            audit(root, config["minimum_seconds"])
        rows = pd.read_parquet("metadata/audio_manifest.parquet") if args.full else prepare(config)
        extracted = extract(
            rows, args.models or config["models"], config, device, "reports/extraction_status.csv"
        )
        if not extracted:
            sys.exit(1)
    elif args.command in {"cluster", "describe"}:
        from .pipeline import production

        if args.command == "cluster" and args.dataset is None:
            parser.error("cluster requires --dataset")
        print(production(root, config, device, descriptive=args.command == "describe"))
    elif args.command == "robustness":
        from .pipeline import robustness

        robustness(config, device)


if __name__ == "__main__":
    main()
