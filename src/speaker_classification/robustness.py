"""Frozen-pipeline robustness evaluation with one shared held-out recording panel."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .benchmark import get_similarity, load_vectors, matrices, run_candidate
from .evaluation import clustering_metrics


def run(config: dict, device: str) -> None:
    from .pipeline import extract

    frozen = yaml.safe_load(Path("experiments/frozen.yaml").read_text())
    leaderboard = pd.read_csv("reports/benchmark_results.csv")
    targets = leaderboard.groupby(leaderboard.model.eq("ensemble"), sort=False).head(1)
    model_names = (
        frozen["models"] if (targets.model == "ensemble").any() else targets.model.tolist()
    )
    panel = (
        pd.read_parquet("metadata/splits/test.parquet")
        .groupby("speaker", group_keys=False)
        .sample(
            n=min(12, pd.read_parquet("metadata/splits/test.parquet").speaker.value_counts().min()),
            random_state=config["seed"] + 4,
        )
    )
    audio = pd.read_parquet("metadata/audio_manifest.parquet")
    audio = audio.loc[audio.audio_id.isin(panel.audio_id), :]
    results = []
    baseline = {}
    conditions = config.get(
        "robustness_conditions",
        [
            "clean",
            "short",
            "noise_5",
            "noise_10",
            "noise_20",
            "noise_30",
            "telephone",
            "8khz",
            "alaw",
            "reverb",
        ],
    )
    for condition in conditions:
        if condition == "clean":
            vectors = {name: load_vectors(name) for name in model_names}
        else:
            scope = f"robustness/{condition}"
            augmented = {
                **config,
                **frozen["extraction"],
                "augmentation": condition,
                "output_scope": scope,
            }
            path = Path("reports/robustness")
            path.mkdir(exist_ok=True)
            success = extract(audio, model_names, augmented, device, str(path / f"{condition}.csv"))
            if set(success) != set(model_names):
                continue
            vectors = {name: load_vectors(name, scope) for name in model_names}
        for row in targets.to_dict("records"):
            candidate = {
                key: row[key]
                for key in ("model", "strategy", "algorithm", "threshold", "tuning", "refine")
            }
            relevant = (
                vectors if row["model"] == "ensemble" else {row["model"]: vectors[row["model"]]}
            )
            present = np.logical_and.reduce(
                [panel.audio_id.isin(index) for index in relevant.values()]
            )
            components = matrices(relevant, panel.loc[present, "audio_id"].to_numpy())
            sim = get_similarity(components, candidate, frozen["calibration"])
            labels = np.full(len(panel), -1, dtype=int)
            labels[present] = run_candidate(sim, candidate, config["seed"])
            metrics = clustering_metrics(panel.speaker.to_numpy(), labels)
            if condition == "clean":
                baseline[row["model"]] = metrics["pairwise_f1"]
            results.append(
                dict(
                    condition=condition,
                    **candidate,
                    **metrics,
                    pairwise_f1_delta=metrics["pairwise_f1"] - baseline.get(row["model"], 0),
                )
            )
        pd.DataFrame(results).to_csv("reports/robustness_results.csv", index=False)
