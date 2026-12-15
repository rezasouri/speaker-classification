"""Generate held-out diagnostics and grouped uncertainty estimates."""

from collections.abc import Callable
from pathlib import Path
from warnings import warn

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.manifold import TSNE
from sklearn.metrics.cluster import contingency_matrix

from .evaluation import clustering_metrics


def _validate_assignments(truth: np.ndarray, labels: np.ndarray) -> None:
    if truth.ndim != 1 or labels.ndim != 1 or truth.shape != labels.shape:
        raise ValueError("Truth and labels must be one-dimensional arrays of equal length")
    if pd.isna(truth).any() or not np.isfinite(labels).all():
        raise ValueError("Truth and labels must contain valid speaker and cluster identifiers")


def speaker_jackknife(
    truth: np.ndarray,
    labels: np.ndarray,
    *,
    refit: Callable[[np.ndarray], np.ndarray] | None = None,
    max_groups: int | None = None,
    seed: int = 0,
) -> dict:
    _validate_assignments(truth, labels)
    speakers = np.unique(truth)
    if len(speakers) < 3:
        warn("Speaker jackknife requires at least three speakers", stacklevel=2)
        return {}
    if max_groups is not None and max_groups < 3:
        raise ValueError("Jackknife requires at least three groups")
    n = len(speakers) if max_groups is None else min(len(speakers), max_groups)
    if n < len(speakers):
        speakers = np.random.default_rng(seed).permutation(speakers)
    blocks = np.array_split(speakers, n)
    weights = np.asarray([len(block) / len(speakers) for block in blocks])
    full = clustering_metrics(truth, labels, basic=True)
    omitted = []
    for block in blocks:
        keep = ~np.isin(truth, block)
        predictions = labels[keep] if refit is None else refit(keep)
        omitted.append(clustering_metrics(truth[keep], predictions, basic=True))
    intervals = {}
    for metric in (
        "pairwise_precision",
        "pairwise_recall",
        "pairwise_f1",
        "bcubed_f1",
        "ari",
        "coverage",
    ):
        values = np.asarray([row[metric] for row in omitted])
        # Weight pseudovalues by the fraction of speakers each block omits.
        pseudovalues = full[metric] + (1 - weights) / weights * (full[metric] - values)
        center = np.average(pseudovalues, weights=weights)
        error = np.sqrt(np.average((pseudovalues - center) ** 2, weights=weights) / (n - 1))
        margin = float(t.ppf(0.975, n - 1) * error)
        lower = -1 if metric == "ari" else 0
        intervals[metric] = [
            float(max(lower, full[metric] - margin)),
            float(min(1, full[metric] + margin)),
        ]
    return {
        "method": (
            ("delete-one-speaker" if n == len(speakers) else "delete-one-speaker-block")
            + " jackknife t interval, "
            + ("rerunning clustering with frozen settings" if refit else "conditional on frozen assignments")
        ),
        "groups": n,
        "speakers": len(speakers),
        "group_sizes": [len(block) for block in blocks],
        "nominal_95_intervals": intervals,
    }


def heldout_figures(
    truth: np.ndarray,
    labels: np.ndarray,
    vectors: np.ndarray,
    seed: int,
    *,
    risk: pd.DataFrame,
    location: Path = Path("reports/figures"),
    embedding_truth: np.ndarray | None = None,
    precomputed: bool = False,
) -> None:
    _validate_assignments(truth, labels)
    embedding_truth = truth if embedding_truth is None else embedding_truth
    if (
        vectors.ndim != 2
        or len(vectors) != len(embedding_truth)
        or not vectors.shape[1]
        or not np.isfinite(vectors).all()
        or (precomputed and (vectors.shape[0] != vectors.shape[1] or (vectors < 0).any()))
    ):
        raise ValueError("Expected finite vectors or a square nonnegative distance matrix")
    required = {"coverage", "false_merge_rate", "all_bcubed_f1"}
    if missing := required - set(risk.columns):
        raise ValueError(f"Risk-coverage report is missing columns: {sorted(missing)}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    location.mkdir(parents=True, exist_ok=True)
    mask = labels >= 0
    predicted = np.unique(labels[mask])
    actual = np.unique(truth)
    groups = np.where(mask, labels, -1)
    columns = np.unique(groups)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    try:
        if truth.size:
            table = contingency_matrix(truth, groups)
            heat = axes[0].imshow(table, aspect="auto", interpolation="nearest", cmap="Blues")
            ticks = np.unique(np.linspace(0, len(columns) - 1, min(25, len(columns)), dtype=int))
            tick_labels = ["Rejected" if columns[i] < 0 else str(columns[i]) for i in ticks]
            axes[0].set_xticks(ticks, tick_labels, rotation=60, ha="right")
            axes[0].set_xlabel("Predicted cluster")
            pd.DataFrame(
                table, index=actual, columns=["Rejected" if c < 0 else str(c) for c in columns]
            ).to_csv(location / "heldout_contingency.csv", index_label="speaker")
            ticks = np.unique(np.linspace(0, len(actual) - 1, min(25, len(actual)), dtype=int))
            axes[0].set_yticks(ticks, actual[ticks])
            fig.colorbar(heat, ax=axes[0], shrink=0.8)
        axes[0].set(title=f"Held-out contingency ({len(predicted)} clusters)", ylabel="True speaker")
        risk = risk.sort_values("coverage", kind="stable")
        axes[1].plot(
            risk.coverage, risk.false_merge_rate.astype(float), marker=".",
            label="False merge rate among accepted pairs",
        )
        axes[1].plot(risk.coverage, risk.all_bcubed_f1, marker=".", label="All-recording B-Cubed F1")
        axes[1].set(title="Held-out risk and coverage", xlabel="Coverage", ylim=(-0.03, 1.03))
        axes[1].legend()
        fig.savefig(location / "heldout_diagnostics.png", dpi=150)
    finally:
        plt.close(fig)

    if len(vectors) <= 5:
        return
    if len(vectors) > 2000:
        indices = np.random.default_rng(seed).choice(len(vectors), 2000, replace=False)
        vectors = vectors[np.ix_(indices, indices)] if precomputed else vectors[indices]
        embedding_truth = embedding_truth[indices]
    points = TSNE(
        n_components=2,
        perplexity=min(30, (len(vectors) - 1) // 2),
        metric="precomputed" if precomputed else "euclidean",
        init="random" if precomputed or vectors.shape[1] < 2 else "pca",
        learning_rate="auto",
        random_state=seed,
    ).fit_transform(vectors)
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    try:
        speakers, color_indices = np.unique(embedding_truth, return_inverse=True)
        if len(speakers) <= 12:
            for index, speaker in enumerate(speakers):
                ax.scatter(*points[color_indices == index].T, s=12, alpha=0.7, label=str(speaker))
            ax.legend()
        else:
            ax.scatter(*points.T, c=color_indices, cmap="turbo", s=12, alpha=0.7)
        ax.set(title="Held-out t-SNE", xlabel="t-SNE 1", ylabel="t-SNE 2")
        fig.savefig(location / "heldout_tsne.png", dpi=150)
    finally:
        plt.close(fig)


def merge_split_details(
    truth: np.ndarray, labels: np.ndarray, *, location: Path = Path("reports")
) -> None:
    _validate_assignments(truth, labels)
    location.mkdir(parents=True, exist_ok=True)
    table = pd.crosstab(pd.Series(truth, name="speaker"), pd.Series(labels, name="cluster"))
    assigned = table.loc[:, table.columns >= 0]
    merges = pd.DataFrame(
        {
            "recordings": assigned.sum(axis=0),
            "true_speakers_present": (assigned > 0).sum(axis=0),
            "outside_largest_speaker": assigned.sum(axis=0) - assigned.max(axis=0),
        }
    )
    splits = pd.DataFrame(
        {
            "recordings": table.sum(axis=1),
            "assigned_clusters": (assigned > 0).sum(axis=1),
            "rejected_recordings": table.sum(axis=1) - assigned.sum(axis=1),
            "outside_largest_cluster": assigned.sum(axis=1) - assigned.max(axis=1).fillna(0),
        }
    )
    merges.sort_values("outside_largest_speaker", ascending=False).to_csv(
        location / "heldout_false_merges.csv"
    )
    splits.sort_values("outside_largest_cluster", ascending=False).to_csv(
        location / "heldout_false_splits.csv"
    )
