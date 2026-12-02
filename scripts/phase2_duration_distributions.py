"""Measure compact score distributions for the previously exposed regression set."""

import numpy as np
import pandas as pd

from speaker_classification.benchmark import load_vectors
from speaker_classification.phase2 import DURATION_BINS, MODELS
from speaker_classification.phase2_study import BINS, OUT, align, pair_panel, read_panel

panel = read_panel()
vectors = align(panel, {name: load_vectors(name) for name in MODELS})
indices = np.flatnonzero(panel.original_split.eq("test").to_numpy())
x, y, d = pair_panel(panel, vectors, indices, 2028)
buckets = np.searchsorted(DURATION_BINS, d, side="right")
rows = []
edges = np.linspace(-1, 1, 41)
for model_index, model in enumerate(vectors):
    finite = np.isfinite(x[:, model_index])
    for i, duration in enumerate(BINS):
        for same in (True, False):
            keep = finite & (buckets == i) & (y == same)
            counts = np.histogram(np.clip(x[keep, model_index], -1, 1), edges)[0]
            rows.extend(
                dict(
                    model=model,
                    duration=duration,
                    genuine=same,
                    left=left,
                    right=right,
                    count=count,
                )
                for left, right, count in zip(edges[:-1], edges[1:], counts, strict=True)
            )
pd.DataFrame(rows).to_csv(OUT / "duration_score_distributions.csv", index=False)
