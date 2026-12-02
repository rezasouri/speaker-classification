"""Measure the frozen sparse clustering branch at high synthetic speaker counts."""

import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from speaker_classification.evaluation import clustering_metrics
from speaker_classification.scalability import sparse_labels


def normalize(values: np.ndarray) -> np.ndarray:
    return values / np.linalg.norm(values, axis=-1, keepdims=True)


frozen = yaml.safe_load(Path("experiments/frozen.yaml").read_text())
seed = frozen["calibration"]["seed"]
rng = np.random.default_rng(seed)
results = []
for k in (100, 1000):
    y = np.repeat(np.arange(k), 6)
    y = y[rng.permutation(len(y))]
    data = {}
    ids = np.asarray([f"recording-{i:08d}" for i in range(len(y))])
    required = (
        frozen["models"]
        if frozen["selection"]["model"] == "ensemble"
        else [frozen["selection"]["model"]]
    )
    for name in required:
        directions = normalize(rng.normal(size=(k, 256)).astype(np.float32))
        emissions = normalize(
            directions[y] + rng.normal(0, 0.022, size=(len(y), 256)).astype(np.float32)
        )
        data[name] = dict(zip(ids, emissions, strict=True))
    start = time.monotonic()
    clusters, _, _, _ = sparse_labels(data, ids, frozen, {"seed": seed})
    results.append(
        {
            "recordings": len(y),
            "seconds": time.monotonic() - start,
            "peak_process_ram_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            **clustering_metrics(y, clusters),
        }
    )
pd.DataFrame(results).to_csv("reports/synthetic_scalability.csv", index=False)
