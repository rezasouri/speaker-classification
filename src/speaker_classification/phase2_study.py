"""Research harness. Speaker labels are consumed by this module only."""

import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve

from .benchmark import load_vectors, save_json
from .clustering import cluster, cosine
from .evaluation import clustering_metrics, trials, verification_metrics
from .phase2 import DURATION_BINS, MODELS, STRATEGIES, refine

OUT = Path("reports/phase2")
BINS = ("below_0.5", "0.5-1", "1-2", "2-3", "3-5", "5-10", "10+")
DEFAULT = {
    "core_seconds": 3,
    "core_method": "sparse",
    "neighbors": 75,
    "resolution": 0.5,
    "prototype": "robust",
    "minimum_core": 2,
    "assign": True,
    "strategy": "cascade",
    "margin": 0.045,
    "merge": "moderate",
    "merge_multimodel": True,
    "iterations": 2,
    "update": False,
    "discover": True,
    "seed": 2026,
}


def read_panel() -> pd.DataFrame:
    files = pd.read_parquet("metadata/audio_manifest.parquet")
    panel = pd.concat(
        [
            pd.read_parquet(f"metadata/splits/{part}.parquet").assign(original_split=part)
            for part in ("calibration", "validation", "test")
        ]
    )
    return (
        panel.merge(files.drop(columns=["fingerprint"]), on="audio_id", validate="one_to_one")
        .sort_values("audio_id")
        .reset_index(drop=True)
    )


def align(panel: pd.DataFrame, sources: dict) -> dict[str, np.ndarray]:
    out = {}
    for name in MODELS:
        if name not in sources:
            continue
        index = sources[name]
        output = np.full((len(panel), len(next(iter(index.values())))), np.nan, np.float32)
        rows = [i for i, identifier in enumerate(panel.audio_id) if identifier in index]
        if rows:
            output[rows] = np.stack([index[panel.audio_id.iloc[i]] for i in rows])
        out[name] = output
    return out


def pair_panel(panel: pd.DataFrame, vectors: dict, indices: np.ndarray, seed: int):
    sample = panel.iloc[indices]
    truth = sample.speaker.to_numpy()
    left, right, labels = trials(truth, seed, per_group=450)
    # Enrich uncommon speech-duration bins while sampling both verification classes.
    rng = np.random.default_rng(seed)
    duration = sample.speech_duration.to_numpy()
    bins = np.searchsorted(DURATION_BINS, duration, side="right")
    for bucket in range(7):
        for same in (True, False):
            anchors, targets = [], []
            for item in np.flatnonzero(bins == bucket):
                friends = np.flatnonzero((bins >= bucket) & ((truth == truth[item]) == same))
                friends = friends[friends != item]
                if len(friends):
                    partner = rng.choice(friends, min(5, len(friends)), replace=False)
                    anchors.extend([item] * len(partner))
                    targets.extend(partner)
            left = np.r_[left, np.asarray(anchors, dtype=int)]
            right = np.r_[right, np.asarray(targets, dtype=int)]
            labels = np.r_[labels, np.full(len(anchors), int(same))]
    unique = np.unique(np.sort(np.stack([left, right], axis=1), axis=1), axis=0)
    left, right = unique.T
    labels = (truth[left] == truth[right]).astype(int)
    scores = np.stack(
        [
            np.sum(matrix[indices[left]] * matrix[indices[right]], axis=1)
            for matrix in vectors.values()
        ],
        axis=1,
    )
    return scores, labels, np.minimum(duration[left], duration[right])


def fit_rule(values: np.ndarray, labels: np.ndarray) -> tuple[float, list[float], float]:
    fpr, _, thresholds = roc_curve(labels, values)
    safe = thresholds[(fpr <= 0.01) & np.isfinite(thresholds)]
    cutoff = float(safe[-1]) if len(safe) else float(values.max())
    model = LogisticRegression(C=20, class_weight="balanced").fit(values[:, None], labels)
    scale, bias = float(model.coef_[0, 0]), float(model.intercept_[0])
    result = verification_metrics(labels, values, expit(scale * values + bias))
    return cutoff, [scale, bias], max(0.025, 0.5 - result["eer"])


def calibration_fit(x: np.ndarray, y: np.ndarray, d: np.ndarray, names: list[str]) -> dict:
    by_model = {}
    duration = np.searchsorted(DURATION_BINS, d, side="right")
    for i, name in enumerate(names):
        finite = np.isfinite(x[:, i])
        overall = fit_rule(x[finite, i], y[finite])
        variants = []
        for bucket in range(7):
            small = finite & (duration == bucket)
            sufficient = min(np.bincount(y[small], minlength=2)) >= 30
            variants.append(fit_rule(x[small, i], y[small]) if sufficient else overall)
        floors, logistics, weights = zip(*variants, strict=True)
        by_model[name] = {
            "global_floor": overall[0],
            "floors": list(floors),
            "logistic": list(logistics),
            "weights": list(weights),
            "weight": overall[2],
        }
    complete = np.isfinite(x).all(axis=1)
    model = LogisticRegression(C=10, class_weight="balanced").fit(x[complete], y[complete])
    return {"models": by_model, "fusion": [model.coef_[0].tolist(), float(model.intercept_[0])]}


def measure_verification(x, y, d, calibration, partition):
    duration = np.searchsorted(DURATION_BINS, d, side="right")
    records, mistakes = [], {}
    for i, (name, rules) in enumerate(calibration["models"].items()):
        finite = np.isfinite(x[:, i])
        guesses = x[:, i] >= np.asarray(rules["floors"])[duration]
        mistakes[name] = np.where(finite, guesses != y, np.nan)
        for group, bucket in [("all", -1), *zip(BINS, range(7), strict=True)]:
            keep = finite if bucket == -1 else finite & (duration == bucket)
            labels = y[keep]
            values = x[keep, i]
            row: dict[str, object] = dict(
                model=name,
                partition=partition,
                duration_bin=group,
                trials=len(labels),
                genuine=int(labels.sum()),
                impostor=int((labels == 0).sum()),
            )
            if len(np.unique(labels)) == 2:
                weights = np.asarray(rules["logistic"])[duration[keep]]
                p = expit(values * weights[:, 0] + weights[:, 1])
                bins = np.minimum((p * 10).astype(int), 9)
                ece = sum(
                    float(np.mean(bins == g))
                    * abs(float(p[bins == g].mean()) - float(labels[bins == g].mean()))
                    for g in np.unique(bins)
                )
                predicted = guesses[keep]
                tp = int(np.sum(predicted & (labels == 1)))
                row.update(
                    verification_metrics(labels, values, p),
                    ece=ece,
                    precision=tp / max(int(predicted.sum()), 1),
                    recall=tp / int(labels.sum()),
                    far=float(predicted[labels == 0].mean()),
                    frr=float(1 - predicted[labels == 1].mean()),
                    genuine_mean=float(values[labels == 1].mean()),
                    impostor_mean=float(values[labels == 0].mean()),
                    genuine_p10=float(np.quantile(values[labels == 1], 0.1)),
                    impostor_p90=float(np.quantile(values[labels == 0], 0.9)),
                )
            records.append(row)
    return records, pd.DataFrame(mistakes).corr()


def benchmark_candidates() -> list[tuple[str, dict]]:
    out = []
    for seconds, method in product(
        (2, 3, 5, 8), ("spectral", "average", "complete", "hdbscan", "leiden", "sparse")
    ):
        out.append(
            (
                "core",
                {
                    **DEFAULT,
                    "core_seconds": seconds,
                    "core_method": method,
                    "assign": False,
                    "merge": "off",
                },
            )
        )
    for seconds, strategy in product((2, 3, 5, 8), STRATEGIES):
        out.append(("ensemble", {**DEFAULT, "core_seconds": seconds, "strategy": strategy}))
    for kind in ("single", "robust", "medoid", "multiple", "weighted"):
        out.append(("prototype", {**DEFAULT, "prototype": kind}))
    for merge, neighbors, margin in product(
        ("off", "conservative", "moderate", "aggressive"), (75, 150), (0.025, 0.045, 0.075)
    ):
        out.append(("merge", {**DEFAULT, "merge": merge, "neighbors": neighbors, "margin": margin}))
    for strategy, method, neighbors in product(
        ("wespeaker", "cascade", "adaptive"), ("sparse", "spectral"), (75, 150)
    ):
        out.append(
            (
                "joint",
                {
                    **DEFAULT,
                    "strategy": strategy,
                    "core_method": method,
                    "neighbors": neighbors,
                    "core_seconds": 2,
                    "merge": "moderate",
                    "margin": 0.025,
                },
            )
        )
    ablations = [
        ("A1", {"core_seconds": 0.6, "assign": False, "neighbors": 150}),
        ("A2", {"assign": False, "merge": "off"}),
        ("A3", {"prototype": "single", "assign": False}),
        ("A4", {"prototype": "robust", "assign": False}),
        ("A5", {"prototype": "multiple", "assign": False}),
        ("A6", {"strategy": "wespeaker", "merge": "off", "prototype": "single"}),
        ("A7", {"strategy": "weighted", "merge": "off"}),
        ("A8", {"strategy": "logistic", "merge": "off"}),
        ("A9", {"iterations": 1}),
        ("A10", {"iterations": 3, "update": True}),
        ("A11", {}),
    ]
    out.extend((label, {**DEFAULT, **updates}) for label, updates in ablations)
    return out


def evaluate(panel, vectors, indices, calibration, config):
    sampled = panel.iloc[indices]
    data = {key: value[indices] for key, value in vectors.items()}
    start = time.monotonic()
    result = refine(
        data,
        sampled.speech_duration.to_numpy(),
        sampled.quality_flags.fillna("").eq("").to_numpy(),
        calibration,
        config,
        log=False,
    )
    return {
        "seconds": time.monotonic() - start,
        **clustering_metrics(sampled.speaker.to_numpy(), result.labels),
    }


def selection_key(result):
    return (
        result["pairwise_precision"] >= 0.99,
        result["coverage"] >= 0.95,
        result["pairwise_f1"]
        * result["bcubed_f1"]
        * result["coverage"]
        * result["pairwise_precision"],
        result["ari"],
    )


def roc_group_runs(panel, vectors, indices, calibration, config, seed, fold):
    rng = np.random.default_rng(seed)
    rows = []
    identities = panel.speaker.to_numpy()
    population = np.unique(identities[indices])
    for n, style, repeat in product((2, 3, 5), ("balanced", "imbalanced", "singleton"), range(2)):
        if n > len(population):
            continue
        people = rng.choice(population, n, replace=False)
        selected = []
        for i, name in enumerate(people):
            group = indices[identities[indices] == name]
            count = (
                24
                if style == "balanced"
                else 5 + i * 8
                if style == "imbalanced"
                else (1 if i == 0 else 24)
            )
            selected.extend(rng.choice(group, min(len(group), count), replace=False))
        rows.append(
            {
                "fold": fold,
                "trial": repeat,
                "design": style,
                **evaluate(panel, vectors, np.sort(selected), calibration, config),
            }
        )
    return rows


def baseline_labels(data, frozen):
    v = data["wespeaker"]
    valid = np.isfinite(v).all(axis=1)
    labels = np.full(len(v), -1)
    labels[valid] = cluster(cosine(v[valid]), "spectral", frozen["selection"]["threshold"], 1, 2026)
    return labels


def run_validation():
    OUT.mkdir(exist_ok=True, parents=True)
    p = read_panel()
    v = align(p, {name: load_vectors(name) for name in MODELS})
    classic = yaml.safe_load(Path("experiments/frozen.yaml").read_text())
    indices = {
        part: np.flatnonzero(p.original_split.to_numpy() == part)
        for part in ("calibration", "validation", "test")
    }
    rng = np.random.default_rng(20261)
    all_people = rng.permutation(p.speaker.unique())
    folds = []
    for i, held in enumerate(np.array_split(all_people, 4)):
        outside = rng.permutation(np.setdiff1d(all_people, held))
        sets = tuple(
            np.flatnonzero(p.speaker.isin(group).to_numpy())
            for group in (outside[5:], outside[:5], held)
        )
        folds.append((f"outer_{i}", *sets))
    folds.append(
        ("exposed_regression", indices["calibration"], indices["validation"], indices["test"])
    )
    cv, dev, verifications, unknown, folds_manifest = [], [], [], [], []
    outer_strategies = []
    configs = benchmark_candidates()
    for fold, cal, val, test in folds:
        for part, ids in zip(("calibration", "validation", "outer"), (cal, val, test), strict=True):
            folds_manifest.append(
                p.iloc[ids][["audio_id", "speaker", "fingerprint"]].assign(fold=fold, part=part)
            )
        scores, same, length = pair_panel(p, v, cal, 2026)
        fitted = calibration_fit(scores, same, length, list(v))
        trials_val = pair_panel(p, v, val, 2027)
        trials_test = pair_panel(p, v, test, 2028)
        val_measures, _ = measure_verification(*trials_val, fitted, f"{fold}_validation")
        for name, metadata in fitted["models"].items():
            summary = {row["duration_bin"]: row for row in val_measures if row["model"] == name}
            overall = summary["all"]
            metadata["weight"] = max(0.025, 0.5 - float(overall["eer"]))
            for index, bucket in enumerate(BINS):
                row = summary[bucket]
                if "eer" in row and min(int(row["genuine"]), int(row["impostor"])) >= 30:
                    metadata["weights"][index] = max(0.025, 0.5 - float(row["eer"]))
                else:
                    metadata["weights"][index] = metadata["weight"]
        out_measures, corr = measure_verification(*trials_test, fitted, fold)
        verifications.extend(val_measures + out_measures)
        candidates = []
        for name, cfg in configs:
            record = {"experiment": name, "fold": fold, **cfg, **evaluate(p, v, val, fitted, cfg)}
            dev.append(record)
            if cfg["assign"]:
                candidates.append((cfg, record))
        chosen, inner = max(candidates, key=lambda item: selection_key(item[1]))
        for strategy in STRATEGIES:
            options = [(cfg, row) for cfg, row in candidates if cfg["strategy"] == strategy]
            if not options:
                continue
            best_config, best_validation = max(options, key=lambda item: selection_key(item[1]))
            outer_strategies.append(
                dict(
                    fold=fold,
                    strategy=strategy,
                    inner_validation_f1=best_validation["pairwise_f1"],
                    **evaluate(p, v, test, fitted, best_config),
                )
            )
        outer = evaluate(p, v, test, fitted, chosen)
        cv.append(
            {
                "fold": fold,
                "population": "phase1_exposed",
                "config": json.dumps(chosen),
                "validation_f1": inner["pairwise_f1"],
                **outer,
            }
        )
        unknown.extend(roc_group_runs(p, v, test, fitted, chosen, 2026, fold))
        if fold == "exposed_regression":
            baseline = baseline_labels({name: matrix[test] for name, matrix in v.items()}, classic)
            cv.append(
                {
                    "fold": "phase1_regression_baseline",
                    **clustering_metrics(p.speaker.to_numpy()[test], baseline),
                }
            )
            corr.to_csv(OUT / "model_error_correlation.csv")
            save_json(
                str(OUT / "final_test_metrics.json"),
                {
                    "scope": "previously_exposed_regression",
                    "refined": outer,
                    "baseline": clustering_metrics(p.speaker.to_numpy()[test], baseline),
                },
            )
            save_json(str(OUT / "calibration.json"), fitted)
            config = {
                **chosen,
                "calibration": "reports/phase2/calibration.json",
                "frozen_from": "phase1_original_calibration_and_validation",
            }
            Path("configs/production_phase2.yaml").write_text(
                yaml.safe_dump(config, sort_keys=False)
            )
        pd.DataFrame(cv).to_csv(OUT / "cross_validation_results.csv", index=False)
        pd.DataFrame(unknown).to_csv(OUT / "unknown_count_trials.csv", index=False)
        print(
            f"{fold}: {outer['estimated_speakers']} clusters, F1 {outer['pairwise_f1']:.6f}, {chosen['strategy']}",
            flush=True,
        )

    pd.concat(folds_manifest).to_parquet(OUT / "cv_splits.parquet", index=False)
    pd.DataFrame(outer_strategies).to_csv(OUT / "ensemble_outer_results.csv", index=False)
    measures = pd.DataFrame(verifications)
    measures.to_csv(OUT / "duration_benchmark.csv", index=False)
    measures.loc[measures.duration_bin == "all"].to_csv(
        OUT / "model_verification_benchmark.csv", index=False
    )
    table = pd.DataFrame(dev)
    table.to_csv(OUT / "validation_grid.csv", index=False)
    table.loc[table.experiment == "prototype"].to_csv(OUT / "prototype_comparison.csv", index=False)
    table.loc[table.experiment == "ensemble"].to_csv(OUT / "ensemble_comparison.csv", index=False)
    table.loc[table.experiment == "core"].to_csv(OUT / "core_comparison.csv", index=False)
    a0 = {
        **clustering_metrics(
            p.speaker.to_numpy()[indices["validation"]],
            baseline_labels({n: x[indices["validation"]] for n, x in v.items()}, classic),
        ),
        "experiment": "A0",
        "fold": "exposed_regression",
    }
    pd.concat([pd.DataFrame([a0]), table.loc[table.experiment.str.match(r"A\d+")]]).to_csv(
        OUT / "ablation_results.csv", index=False
    )
