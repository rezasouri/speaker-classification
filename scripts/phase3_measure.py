"""Measure replay costs for completed research stages using GNU time on Linux."""

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

OUT = Path("reports/phase3")
STAGES = ("oracle", "study", "residuals", "open_set", "stress", "fusion", "taxonomy", "evidence")


def main():
    directory = OUT / "timings"
    directory.mkdir(exist_ok=True)
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="2",
        OMP_NUM_THREADS="2",
        MPLCONFIGDIR=str(Path("cache/matplotlib").resolve()),
    )
    rows = []
    for stage in STAGES:
        file = directory / (stage + ".tsv")
        with (directory / (stage + ".log")).open("w") as log:
            subprocess.run(
                [
                    "/usr/bin/time",
                    "-o",
                    str(file),
                    "-f",
                    "%e\t%M",
                    sys.executable,
                    f"scripts/phase3_{stage}.py",
                ],
                check=True,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        elapsed, ram = file.read_text().strip().split("\t")
        rows.append(
            dict(
                stage=stage,
                elapsed_seconds=float(elapsed),
                peak_process_ram_mib=int(ram) / 1024,
                device="cpu",
                mode="replay using measured real-data embeddings",
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "research_runtime.csv", index=False)


if __name__ == "__main__":
    main()
