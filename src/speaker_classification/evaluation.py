"""Speaker-disjoint experiment preparation and rejection-aware metrics."""

from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    average_precision_score,
    brier_score_loss,
    homogeneity_completeness_v_measure,
    normalized_mutual_info_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.metrics.cluster import contingency_matrix


def harmonic(precision: float, recall: float) -> float:
    return float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0


def clustering_metrics(
    truth: np.ndarray, predicted: np.ndarray, *, basic: bool = False
) -> dict:
    if not len(truth):
        return {}
    accepted = predicted >= 0
    effective = predicted.copy()
    effective[~accepted] = -1 - np.arange((~accepted).sum())
    table = np.asarray(contingency_matrix(truth, effective), dtype=float)
    rows, cols = table.sum(axis=1), table.sum(axis=0)

    def pairs(counts):
        return float(np.sum(counts * (counts - 1) / 2))

    tp, actual, assigned = pairs(table), pairs(rows), pairs(cols)
    precision = tp / assigned if assigned else float(actual == 0)
    recall = tp / actual if actual else 1.0
    point_p = np.sum(table**2 / cols, axis=1) / rows
    point_r = np.sum(table**2 / rows[:, None], axis=1) / rows
    bp, br = np.average(point_p, weights=rows), np.average(point_r, weights=rows)
    metrics = {
        "pairwise_precision": precision,
        "pairwise_recall": recall,
        "pairwise_f1": harmonic(precision, recall),
        "bcubed_precision": float(bp),
        "bcubed_recall": float(br),
        "bcubed_f1": harmonic(bp, br),
        "speaker_balanced_bcubed_f1": harmonic(point_p.mean(), point_r.mean()),
        "ari": float(adjusted_rand_score(truth, effective)),
        "false_merge_rate": 1 - precision if assigned else None,
        "false_split_rate": 1 - recall,
        "coverage": float(accepted.mean()),
        "rejection_rate": float((~accepted).mean()),
    }
    if basic:
        return metrics
    h, c, v = homogeneity_completeness_v_measure(truth, effective)
    matching = linear_sum_assignment(table, maximize=True)
    estimated = int(np.unique(predicted[accepted]).size)
    true = len(rows)
    return {
        **metrics,
        "ami": float(adjusted_mutual_info_score(truth, effective)),
        "nmi": float(normalized_mutual_info_score(truth, effective)),
        "homogeneity": float(h),
        "completeness": float(c),
        "v_measure": float(v),
        "purity": float(table.max(axis=0).sum() / len(truth)),
        "inverse_purity": float(table.max(axis=1).sum() / len(truth)),
        "hungarian_accuracy": float(table[matching].sum() / len(truth)),
        "true_speakers": true,
        "estimated_speakers": estimated,
        "count_error": abs(true - estimated),
        "relative_count_error": abs(true - estimated) / true,
    }


def split_groups(speakers: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    identities = rng.permutation(np.unique(speakers))
    if len(identities) < 6:
        raise ValueError("At least six labels required for three speaker-disjoint partitions")
    middle = len(identities) // 2
    tail = middle + (len(identities) - middle) // 2
    return {
        key: np.flatnonzero(np.isin(speakers, group))
        for key, group in zip(
            ("calibration", "validation", "test"),
            (identities[:middle], identities[middle:tail], identities[tail:]),
            strict=True,
        )
    }


def trials(speakers: np.ndarray, seed: int, per_group: int = 180):
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(speakers == speaker) for speaker in np.unique(speakers)]
    left, right, labels = [], [], []
    for group in members:
        i, j = np.triu_indices(len(group), 1)
        pick = rng.choice(len(i), min(len(i), per_group), replace=False)
        left.extend(group[i[pick]])
        right.extend(group[j[pick]])
        labels.extend([1] * len(pick))
    target = max(1, per_group * len(members) // max(1, len(list(combinations(members, 2)))))
    for first, second in combinations(members, 2):
        pick = rng.choice(
            len(first) * len(second), min(target, len(first) * len(second)), replace=False
        )
        left.extend(first[pick // len(second)])
        right.extend(second[pick % len(second)])
        labels.extend([0] * len(pick))
    return np.asarray(left, dtype=int), np.asarray(right, dtype=int), np.asarray(labels)


def verification_metrics(labels: np.ndarray, scores: np.ndarray, probabilities: np.ndarray) -> dict:
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    equal = np.argmin(np.abs(fpr - fnr))
    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "eer": float((fpr[equal] + fnr[equal]) / 2),
        "far_at_eer": float(fpr[equal]),
        "frr_at_eer": float(fnr[equal]),
        "min_dcf_0.01": float(np.min(fnr * 0.01 + fpr * 0.99) / 0.01),
        "brier": float(brier_score_loss(labels, probabilities)),
        **{f"tar_at_far_{far}": float(tpr[fpr <= far].max()) for far in (0.001, 0.01, 0.05)},
    }
