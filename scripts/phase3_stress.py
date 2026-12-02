"""Descriptive population and signal stress tests. Counts only select evaluation subsets."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from speaker_classification.benchmark import load_vectors
from speaker_classification.phase2 import MODELS
from speaker_classification.phase2_study import align, evaluate, read_panel

OUT = Path("reports/phase3")


def main():
    panel = read_panel()
    cfg = yaml.safe_load(Path("configs/production_phase3.yaml").read_text())
    cal = json.loads(Path(cfg["calibration"]).read_text())
    data = align(panel, {name: load_vectors(name) for name in MODELS})
    rng = np.random.default_rng(2026)
    people = rng.permutation(panel.speaker.unique())
    rows = []
    for count in (2, 3, 5, 10, 15, 20):
        for style in ("balanced", "imbalanced", "singleton"):
            indices = []
            for i, person in enumerate(people[:count]):
                group = np.flatnonzero(panel.speaker.eq(person))
                n = 1 if style == "singleton" and i == 0 else 4 + i if style == "imbalanced" else 24
                indices.extend(rng.choice(group, min(n, len(group)), replace=False))
            rows.append(
                dict(
                    condition=style,
                    population="exposed size experiment",
                    **evaluate(panel, data, np.sort(indices), cal, cfg),
                )
            )
    held = pd.read_parquet("metadata/splits/test.parquet")
    panel_ids = (
        held.groupby("speaker", group_keys=False)
        .sample(n=min(12, held.speaker.value_counts().min()), random_state=2030)
        .audio_id
    )
    for path in sorted(Path("embeddings/robustness").iterdir()):
        if not all((path / name / "vectors.npz").exists() for name in MODELS):
            continue
        vectors = {name: load_vectors(name, f"robustness/{path.name}") for name in MODELS}
        sample = panel[panel.audio_id.isin(panel_ids)].copy()
        if path.name == "short":
            sample["speech_duration"] = np.minimum(sample.speech_duration, 2)
        rows.append(
            dict(
                condition=path.name,
                population="fixed 60 exposed clips, including missing embeddings",
                **evaluate(sample, align(sample, vectors), np.arange(len(sample)), cal, cfg),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "robustness_results.csv", index=False)


if __name__ == "__main__":
    main()
