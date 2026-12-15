"""Fit on calibration speakers, rank on validation speakers, and freeze before testing."""

import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import expit
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_curve

from .clustering import METHODS, cluster, coassociation, confidence, cosine
from .evaluation import clustering_metrics, split_groups, trials, verification_metrics


def save_json(path: str, data: dict) -> None:
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def pool() -> pd.DataFrame:
    audio = pd.read_parquet("metadata/audio_manifest.parquet")
    truth = pd.read_parquet("metadata/ground_truth.parquet")[["audio_id", "speaker"]]
    pool = audio.merge(truth, on="audio_id")
    pool = pool[(pool.exclusion_reason == "") & pool.speaker.notna()].copy()
    ambiguous = pool.groupby("fingerprint").speaker.nunique()
    pool = pool.loc[~pool.fingerprint.isin(ambiguous[ambiguous > 1].index), :]
    return pool.drop_duplicates("fingerprint").sort_values("audio_id").reset_index(drop=True)


def select_subset(rows: pd.DataFrame, per_speaker: int, seed: int) -> pd.DataFrame:
    parts = [
        group.sample(n=min(len(group), per_speaker), random_state=seed)
        for _, group in rows.groupby("speaker", sort=True)
    ]
    return pd.concat(parts).sort_values("audio_id").reset_index(drop=True)


def load_vectors(model: str, scope: str = "") -> dict:
    with np.load(Path("embeddings") / scope / model / "vectors.npz", allow_pickle=False) as archive:
        return dict(zip(archive["ids"], archive["vectors"], strict=True))


def matrices(vectors: dict[str, dict], ids: np.ndarray) -> dict[str, np.ndarray]:
    return {
        name: cosine(np.stack([index[audio_id] for audio_id in ids]))
        for name, index in vectors.items()
    }


def trial_scores(similarity: dict, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.column_stack([matrix[left, right] for matrix in similarity.values()])


def parameters(method: str, threshold: float):
    if method == "hdbscan":
        yield from product([threshold], [3, 5, 9])
    elif method == "dbscan":
        yield from product([threshold, threshold + 0.08], [2, 4])
    elif method == "leiden":
        yield from product([threshold, threshold + 0.08], [0.65, 1, 1.5])
    elif method == "spectral":
        yield from product([threshold, threshold + 0.12], [1])
    else:
        yield from product([threshold - 0.08, threshold, threshold + 0.08, threshold + 0.16], [1])


def get_similarity(matrices: dict, candidate: dict, calibration: dict) -> np.ndarray:
    model = candidate["model"]
    if model != "ensemble":
        return matrices[model]
    strategy = candidate["strategy"]
    if strategy in {"unanimous", "supermajority", "majority", "weighted_agreement"}:
        weights = (
            calibration["weights"]
            if strategy == "weighted_agreement"
            else [1 / len(matrices)] * len(matrices)
        )
        similarity = sum(
            w * (matrix >= calibration["thresholds"][name])
            for w, (name, matrix) in zip(weights, matrices.items(), strict=True)
        )
    elif strategy in {"equal_calibrated", "weighted_calibrated"}:
        weights = (
            calibration["weights"]
            if strategy == "weighted_calibrated"
            else [1 / len(matrices)] * len(matrices)
        )
        similarity = sum(
            w
            * expit(matrix * calibration["logistics"][name][0] + calibration["logistics"][name][1])
            for w, (name, matrix) in zip(weights, matrices.items(), strict=True)
        )
    elif strategy == "logistic_fusion":
        similarity = expit(
            sum(
                w * matrix
                for w, matrix in zip(calibration["fusion"][0], matrices.values(), strict=True)
            )
            + calibration["fusion"][1]
        )
    elif strategy == "consensus":
        partitions = [
            cluster(matrix, method, calibration["thresholds"][name], 1, calibration["seed"])
            for name, matrix in matrices.items()
            for method in ("average", "complete")
        ]
        similarity = coassociation(partitions)
    else:
        raise ValueError(strategy)
    similarity = np.asarray(similarity)
    np.fill_diagonal(similarity, 1)
    return similarity


def risk_coverage(
    labels: np.ndarray,
    scores: np.ndarray,
    speakers: np.ndarray,
    *,
    operating_threshold: float | None = None,
) -> pd.DataFrame:
    records = []
    eligible = (labels >= 0) & np.isfinite(scores)
    finite_scores = scores[eligible]
    thresholds = [0.0]
    if finite_scores.size:
        thresholds.extend(np.quantile(finite_scores, np.linspace(0, 1, 21)))
        thresholds.append(np.nextafter(finite_scores.max(), np.inf))
    if operating_threshold is not None:
        thresholds.append(operating_threshold)
    for threshold in np.unique(thresholds):
        chosen = np.where(eligible & (scores >= threshold), labels, -1)
        support = chosen >= 0
        all_metrics = clustering_metrics(speakers, chosen)
        accepted = clustering_metrics(speakers[support], chosen[support])
        records.append(
            {
                "threshold": float(threshold),
                "coverage": all_metrics.get("coverage", np.nan),
                "false_merge_rate": accepted.get("false_merge_rate"),
                "all_bcubed_f1": all_metrics.get("bcubed_f1", np.nan),
            }
        )
    return pd.DataFrame(records).drop_duplicates()


def run_candidate(similarity: np.ndarray, candidate: dict, seed: int):
    intermediate = cluster(
        similarity, candidate["algorithm"], candidate["threshold"], candidate["tuning"], seed
    )
    if candidate.get("refine"):
        refined = intermediate.copy()
        for label in np.unique(intermediate[intermediate >= 0]):
            indices = np.flatnonzero(intermediate == label)
            sub = similarity[np.ix_(indices, indices)]
            labels = cluster(sub, "complete", candidate["threshold"] - 0.08, 1, seed)
            refined[indices] = labels + refined.max() + 1
        return refined
    return intermediate


def prepare(config: dict):
    selected = select_subset(pool(), config["benchmark_per_speaker"], config["seed"])
    selected[["audio_id", "speaker", "fingerprint"]].to_parquet(
        "metadata/benchmark_sample.parquet", index=False
    )
    return selected


def calibrate(available: dict, calibration: pd.DataFrame, validation: pd.DataFrame, seed: int):
    ca = matrices(available, calibration.audio_id.to_numpy())
    va = matrices(available, validation.audio_id.to_numpy())
    model_names = list(available)
    li, ri, y = trials(calibration.speaker.to_numpy(), seed)
    lv, rv, vy = trials(validation.speaker.to_numpy(), seed + 1)
    x, vx = trial_scores(ca, li, ri), trial_scores(va, lv, rv)
    metadata = {
        "seed": seed,
        "thresholds": {},
        "logistics": {},
        "weights": [],
        "fusion": [],
    }
    verification, weights = [], []
    for i, name in enumerate(model_names):
        train, held = x[:, i], vx[:, i]
        model = LogisticRegression(C=20).fit(train[:, None], y)
        fpr, _, thresholds = roc_curve(y, train)
        eligible = thresholds[(fpr <= 0.01) & np.isfinite(thresholds)]
        threshold = float(eligible[-1]) if len(eligible) else float(np.nextafter(train.max(), 1))
        metadata["thresholds"][name] = threshold
        metadata["logistics"][name] = [float(model.coef_[0, 0]), float(model.intercept_[0])]
        probabilities = model.predict_proba(held[:, None])[:, 1]
        verification.append(
            dict(model=name, threshold=threshold, **verification_metrics(vy, held, probabilities))
        )
        weights.append(max(0.001, 0.5 - verification[-1]["eer"]))
    fusion = LogisticRegression(C=5).fit(x, y)
    metadata["fusion"] = [fusion.coef_[0].tolist(), float(fusion.intercept_[0])]
    metadata["weights"] = (np.array(weights) / sum(weights)).tolist()
    return metadata, verification, va, vx, vy


def repeated_development(
    config: dict,
    calibration: pd.DataFrame,
    validation: pd.DataFrame,
    available: dict,
    candidates: list[dict],
    original: dict,
) -> None:
    data = pd.concat([calibration, validation], ignore_index=True)
    speakers = data.speaker.to_numpy()
    results = []
    rng = np.random.default_rng(config["seed"] + 7)
    for repeat in range(2):
        groups = rng.permutation(np.unique(speakers))
        k = len(groups) * 2 // 3
        training = data.loc[np.isin(speakers, groups[:k]), :]
        held = data.loc[np.isin(speakers, groups[k:]), :]
        for name, split in (("calibration", training), ("validation", held)):
            split.loc[:, ["audio_id", "speaker", "fingerprint"]].to_parquet(
                f"metadata/splits/repeat_{repeat}_{name}.parquet",
                index=False,
            )
        seed = config["seed"] + repeat + 20
        recalibrated, _, similarities, _, _ = calibrate(available, training, held, seed)
        for previous in candidates:
            candidate = previous.copy()
            individual = candidate["model"]
            if individual != "ensemble":
                difference = (
                    recalibrated["thresholds"][individual] - original["thresholds"][individual]
                )
                candidate["threshold"] = float(
                    np.clip(candidate["threshold"] + difference, 0.01, 0.99)
                )
            scores = get_similarity(similarities, candidate, recalibrated)
            labels = run_candidate(scores, candidate, seed)
            results.append(
                {
                    **candidate,
                    "repeat": repeat,
                    **clustering_metrics(held.speaker.to_numpy(), labels),
                }
            )
    pd.DataFrame(results).to_csv("reports/repeated_development.csv", index=False)


def benchmark(config: dict) -> None:
    from .duplicates import near_duplicates

    selected = prepare(config)
    suspected = near_duplicates(selected)
    excluded = set(suspected.first_audio_id) | set(suspected.second_audio_id)
    selected = selected[~selected.audio_id.isin(excluded)].reset_index(drop=True)
    stats = pd.read_csv("reports/extraction_status.csv")
    models = [
        name for name in config["models"] if ((stats.model == name) & (stats.status == "OK")).any()
    ]
    if not models:
        raise RuntimeError("No executed embedding models")
    available = {name: load_vectors(name) for name in models}
    splits = split_groups(selected.speaker.to_numpy(), config["seed"])
    split_dir = Path("metadata/splits")
    split_dir.mkdir(exist_ok=True)
    for name, indices in splits.items():
        selected.iloc[indices][["audio_id", "speaker", "fingerprint"]].to_parquet(
            split_dir / f"{name}.parquet", index=False
        )
    calibration, validation = [
        selected.iloc[splits[name]].loc[
            lambda chunk: chunk.audio_id.map(
                lambda identifier: all(identifier in index for index in available.values())
            )
        ]
        for name in ("calibration", "validation")
    ]
    metadata, verification, va, vx, vy = calibrate(
        available, calibration, validation, config["seed"]
    )
    pd.DataFrame(verification).to_csv("reports/verification_results.csv", index=False)
    np.savez("experiments/verification_validation.npz", y=vy, scores=vx, models=models)
    errors = vx >= np.array([metadata["thresholds"][name] for name in models])
    pd.DataFrame((errors != vy[:, None]).astype(float), columns=models).corr().to_csv(
        "reports/model_error_correlation.csv"
    )
    candidates = []
    for name in models:
        for method in METHODS:
            candidates.extend(
                {
                    "model": name,
                    "algorithm": method,
                    "strategy": "individual",
                    "threshold": float(np.clip(threshold, 0.01, 0.99)),
                    "tuning": tuning,
                }
                for threshold, tuning in parameters(method, metadata["thresholds"][name])
            )
    if len(models) >= 3:
        for strategy in (
            "unanimous",
            "supermajority",
            "majority",
            "weighted_agreement",
            "equal_calibrated",
            "weighted_calibrated",
            "logistic_fusion",
            "consensus",
        ):
            if strategy in {"unanimous", "supermajority", "majority"}:
                votes = {
                    "unanimous": len(models),
                    "supermajority": int(np.ceil(len(models) * 2 / 3)),
                    "majority": len(models) // 2 + 1,
                }[strategy]
                thresholds = [(votes - 0.25) / len(models)]
            else:
                thresholds = [0.51, 0.65, 0.8, 0.9]
            for threshold, linkage in product(thresholds, ("average", "complete")):
                candidates.append(
                    {
                        "model": "ensemble",
                        "strategy": strategy,
                        "algorithm": linkage,
                        "threshold": threshold,
                        "tuning": 1,
                    }
                )
    records = []
    similarities = {}
    for candidate in candidates:
        key = candidate["model"], candidate["strategy"]
        if key not in similarities:
            similarities.clear()
            similarities[key] = get_similarity(va, candidate, metadata)
        sim = similarities[key]
        start = time.monotonic()
        predictions = run_candidate(sim, candidate, config["seed"])
        metrics = clustering_metrics(validation.speaker.to_numpy(), predictions)
        records.append(
            {**candidate, **metrics, "seconds": time.monotonic() - start, "refine": False}
        )
    table = pd.DataFrame(records)

    def rank(data: pd.DataFrame) -> pd.DataFrame:
        # Reward high precision while penalizing the all-singleton and high-rejection solutions.
        score = (
            data.pairwise_precision**2 * data.pairwise_f1 * data.bcubed_f1 * data.coverage
        ) ** 0.2
        return data.assign(selection_score=score).sort_values(
            ["selection_score", "ari", "count_error", "seconds"],
            ascending=[False, False, True, True],
            kind="stable",
        )

    initial = rank(table)
    for _, row in initial.groupby("model", sort=False).head(2).iterrows():
        candidate = {
            key: row[key] for key in ("model", "strategy", "algorithm", "threshold", "tuning")
        }
        candidate["refine"] = True
        start = time.monotonic()
        sim = get_similarity(va, candidate, metadata)
        pred = run_candidate(sim, candidate, config["seed"])
        records.append(
            {
                **candidate,
                **clustering_metrics(validation.speaker.to_numpy(), pred),
                "seconds": time.monotonic() - start,
            }
        )
    table = rank(pd.DataFrame(records))
    table.to_csv("reports/benchmark_results.csv", index=False)
    table.to_parquet("reports/benchmark_results.parquet", index=False)
    single = table[table.model != "ensemble"]
    ensembles = table[table.model == "ensemble"]
    single.groupby("model", sort=False).head(1).merge(
        pd.DataFrame(verification), on="model"
    ).to_csv("reports/model_comparison.csv", index=False)
    ensembles.groupby("strategy", sort=False).head(1).to_csv(
        "reports/ensemble_comparison.csv", index=False
    )
    chosen = single.iloc[0]
    if not ensembles.empty:
        challenger = ensembles.iloc[0]
        if (
            challenger.selection_score > chosen.selection_score
            and challenger.pairwise_precision >= chosen.pairwise_precision
            and challenger.pairwise_f1 > chosen.pairwise_f1
        ):
            chosen = challenger
    keys = ("model", "strategy", "algorithm", "threshold", "tuning", "refine")
    candidate = {key: chosen.to_dict()[key] for key in keys}
    finalists = [
        single.iloc[0].to_dict(),
        *([] if ensembles.empty else [ensembles.iloc[0].to_dict()]),
    ]
    repeated_development(
        config,
        calibration,
        validation,
        available,
        [{key: row[key] for key in keys} for row in finalists],
        metadata,
    )
    vis = get_similarity(va, candidate, metadata)
    vlabels = run_candidate(vis, candidate, config["seed"])
    support = confidence(vis, vlabels, candidate["threshold"])
    val_risk = risk_coverage(vlabels, support, validation.speaker.to_numpy())
    val_risk.to_csv("reports/validation_risk_coverage.csv", index=False)
    viable = val_risk.loc[val_risk.coverage >= 0.95, :].sort_values(
        ["all_bcubed_f1", "coverage", "threshold"], ascending=[False, False, True]
    )
    acceptance = float(viable.threshold.iloc[0]) if len(viable) else 0.0
    frozen = {
        "selection": candidate,
        "calibration": metadata,
        "models": models,
        "acceptance_threshold": acceptance,
        "extraction": {
            key: config[key]
            for key in ("segment_seconds", "segments", "minimum_seconds", "batch_size")
        },
    }
    from .scalability import sparse_labels

    alternatives = []
    identifiers = validation.audio_id.to_numpy()
    truth = validation.speaker.to_numpy()
    for neighbors, resolution, refine in product((35, 75), (0.5, 1.0), (False, True)):
        sparse_config = {"neighbors": neighbors, "resolution": resolution, "refine": refine}
        labels, _, _, _ = sparse_labels(
            available, identifiers, {**frozen, "sparse": sparse_config}, config
        )
        alternatives.append({**sparse_config, **clustering_metrics(truth, labels), "seconds": 0.0})
    sparse_rank = rank(pd.DataFrame(alternatives))
    sparse_rank.to_csv("reports/sparse_validation.csv", index=False)
    frozen["sparse"] = {
        key: sparse_rank.iloc[0].to_dict()[key] for key in ("neighbors", "resolution", "refine")
    }
    Path("experiments/frozen.yaml").write_text(yaml.safe_dump(frozen, sort_keys=False))
    figures(vx, vy, models, metadata)


def figures(scores: np.ndarray, labels: np.ndarray, models: list[str], metadata: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    location = Path("reports/figures")
    location.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    for index, name in enumerate(models):
        score = scores[:, index]
        fpr, tpr, _ = roc_curve(labels, score)
        axes[0, 0].plot(fpr, tpr, label=name)
        precision, recall, _ = precision_recall_curve(labels, score)
        axes[0, 1].plot(recall, precision, label=name)
        axes[1, 0].hist(
            score[labels == 0], bins=30, density=True, histtype="step", label=f"{name} impostor"
        )
        axes[1, 0].hist(
            score[labels == 1],
            bins=30,
            density=True,
            histtype="step",
            linestyle="--",
            label=f"{name} genuine",
        )
        coeff, intercept = metadata["logistics"][name]
        observed, predicted = calibration_curve(labels, expit(coeff * score + intercept), n_bins=10)
        axes[1, 1].plot(predicted, observed, marker=".", label=name)
    axes[1, 1].plot([0, 1], [0, 1], color="black", linestyle=":")
    for ax, title, xlabel, ylabel in zip(
        axes.flat,
        ["ROC", "Precision–recall", "Cosine distributions", "Reliability on balanced trials"],
        ["False acceptance", "Recall", "Cosine", "Estimated probability"],
        ["True acceptance", "Precision", "Density", "Observed fraction"],
        strict=True,
    ):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.legend(fontsize=7)
    fig.savefig(location / "verification_validation.png", dpi=150)
    plt.close(fig)
