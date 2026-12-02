"""Generate held-out diagnostics and grouped uncertainty estimates."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.manifold import TSNE
from sklearn.metrics.cluster import contingency_matrix

from .evaluation import clustering_metrics


def speaker_jackknife(truth: np.ndarray, labels: np.ndarray) -> dict:
    speakers = np.unique(truth)
    if len(speakers) < 3:
        return {}
    full = clustering_metrics(truth, labels)
    omitted = [
        clustering_metrics(truth[truth != speaker], labels[truth != speaker])
        for speaker in speakers
    ]
    intervals = {}
    n = len(speakers)
    for metric in (
        "pairwise_precision",
        "pairwise_recall",
        "pairwise_f1",
        "bcubed_f1",
        "ari",
        "coverage",
    ):
        values = np.asarray([row[metric] for row in omitted])
        error = np.sqrt((n - 1) / n * np.sum((values - values.mean()) ** 2))
        margin = float(t.ppf(0.975, n - 1) * error)
        lower = -1 if metric == "ari" else 0
        intervals[metric] = [
            float(max(lower, full[metric] - margin)),
            float(min(1, full[metric] + margin)),
        ]
    return {
        "method": "delete-one-speaker jackknife t interval, conditional on frozen assignments",
        "groups": n,
        "nominal_95_intervals": intervals,
    }


def heldout_figures(truth: np.ndarray, labels: np.ndarray, vectors: np.ndarray, seed: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    location = Path("reports/figures")
    location.mkdir(exist_ok=True)
    mask = labels >= 0
    predicted = np.unique(labels[mask])
    actual = np.unique(truth)
    main = pd.DataFrame({"truth": truth, "label": labels})
    top = main.loc[mask, "label"].value_counts().head(18).index
    group = np.where(np.isin(labels, top), labels, -1)
    group[(labels >= 0) & (group == -1)] = -2
    table = contingency_matrix(truth, group)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    heat = axes[0].imshow(table, aspect="auto", interpolation="nearest", cmap="Blues")
    axes[0].set(
        title=f"Held-out contingency ({len(predicted)} predicted clusters)",
        xlabel="Predicted groups (with small clusters pooled for display)",
        ylabel="True speaker index",
        yticks=np.arange(len(actual)),
    )
    fig.colorbar(heat, ax=axes[0], shrink=0.8)
    risk = pd.read_csv("reports/test_risk_coverage.csv")
    axes[1].plot(
        risk.coverage, risk.false_merge_rate, marker=".", label="False merge rate among accepted"
    )
    axes[1].plot(risk.coverage, risk.all_bcubed_f1, marker=".", label="All-recording B-Cubed F1")
    axes[1].set(title="Held-out risk and coverage", xlabel="Coverage", ylim=(-0.03, 1.03))
    axes[1].legend()
    fig.savefig(location / "heldout_diagnostics.png", dpi=150)
    plt.close(fig)
    if len(vectors) > 5:
        points = TSNE(
            n_components=2,
            perplexity=min(30, (len(vectors) - 1) // 2),
            init="pca",
            learning_rate="auto",
            random_state=seed,
        ).fit_transform(vectors)
        fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
        for i, speaker in enumerate(actual):
            selected = truth == speaker
            ax.scatter(*points[selected].T, s=12, alpha=0.7, label=f"True speaker {i + 1}")
        ax.set(title="Held-out embedding visualization", xlabel="t-SNE 1", ylabel="t-SNE 2")
        ax.legend()
        fig.savefig(location / "heldout_tsne.png", dpi=150)
        plt.close(fig)


def merge_split_details(truth: np.ndarray, labels: np.ndarray) -> None:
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
            "outside_largest_cluster": table.sum(axis=1) - assigned.max(axis=1).fillna(0),
        }
    )
    merges.sort_values("outside_largest_speaker", ascending=False).to_csv(
        "reports/heldout_false_merges.csv"
    )
    splits.sort_values("outside_largest_cluster", ascending=False).to_csv(
        "reports/heldout_false_splits.csv"
    )
