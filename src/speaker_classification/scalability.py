"""Memory-bounded reciprocal nearest-neighbor clustering."""

from collections import Counter

import numpy as np

from .clustering import graph_edges, leiden


def merge_communities(
    labels: np.ndarray, vectors: list[np.ndarray], floors: list[float], required: int
) -> np.ndarray:
    groups = {label: np.flatnonzero(labels == label) for label in np.unique(labels)}
    members = list(groups.values())
    if len(members) < 2:
        return labels
    means = [np.stack([matrix[group].mean(axis=0) for group in members]) for matrix in vectors]
    proposals = {}
    for model, centers in enumerate(means):
        directions = centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-8)
        for left, right, score in graph_edges(directions, 16, max(0.05, floors[model])):
            proposals[left, right] = max(score, proposals.get((left, right), 0.0))

    parents = list(range(len(members)))
    reps = [
        group[np.linspace(0, len(group) - 1, num=min(16, len(group)), dtype=int)]
        for group in members
    ]
    sizes = [len(group) for group in members]

    def root(index: int) -> int:
        while index != parents[index]:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for (first, second), _ in sorted(proposals.items(), key=lambda item: (-item[1], item[0])):
        left, right = root(first), root(second)
        if left == right:
            continue
        approvals = 0
        for model, matrix in enumerate(vectors):
            cross = matrix[reps[left]] @ matrix[reps[right]].T
            if (
                float(means[model][left] @ means[model][right]) >= floors[model]
                and float(np.quantile(cross, 0.10)) >= floors[model] - 0.12
            ):
                approvals += 1
        if approvals < required:
            continue
        for centers in means:
            centers[left] = (centers[left] * sizes[left] + centers[right] * sizes[right]) / (
                sizes[left] + sizes[right]
            )
        sizes[left] += sizes[right]
        combined = np.sort(np.r_[reps[left], reps[right]])
        reps[left] = combined[
            np.linspace(0, len(combined) - 1, num=min(16, len(combined)), dtype=int)
        ]
        parents[right] = left
    output = np.empty_like(labels)
    for i, group in enumerate(members):
        output[group] = root(i)
    return output


def sparse_labels(vectors: dict, identifiers: np.ndarray, frozen: dict, config: dict):
    sparse = frozen.get("sparse", {})
    calibration = frozen["calibration"]
    candidate = frozen["selection"]
    selected = list(vectors) if candidate["model"] == "ensemble" else [candidate["model"]]
    votes = Counter()
    similarities: dict[tuple[int, int], float] = {}
    for model in selected:
        index = vectors[model]
        data = np.stack([index[audio_id] for audio_id in identifiers])
        floor = candidate["threshold"] if len(selected) == 1 else calibration["thresholds"][model]
        floor += sparse.get("threshold_offset", 0.0)
        for left, right, similarity in graph_edges(
            data, sparse.get("neighbors", config.get("neighbors", 35)), floor
        ):
            votes[left, right] += 1
            similarities[left, right] = similarities.get((left, right), 0.0) + similarity
    required = 1 if len(selected) == 1 else len(selected) // 2 + 1
    edges = [
        (*key, similarities[key] / count)
        for key, count in sorted(votes.items())
        if count >= required
    ]
    labels = leiden(len(identifiers), edges, sparse.get("resolution", 1.0), config["seed"])
    if sparse.get("refine", False):
        vector_arrays = [
            np.stack([vectors[model][audio_id] for audio_id in identifiers]) for model in selected
        ]
        floors = [
            candidate["threshold"] if len(selected) == 1 else calibration["thresholds"][model]
            for model in selected
        ]
        labels = merge_communities(labels, vector_arrays, floors, required)
    internal = np.zeros(len(labels))
    external = np.zeros(len(labels))
    support = np.zeros(len(labels), dtype=int)
    for left, right, similarity in edges:
        if labels[left] == labels[right]:
            internal[left] = max(internal[left], similarity)
            internal[right] = max(internal[right], similarity)
            support[left] = max(support[left], votes[left, right])
            support[right] = max(support[right], votes[left, right])
        else:
            external[left] = max(external[left], similarity)
            external[right] = max(external[right], similarity)
    scores = np.clip(0.5 + (internal - external) / 2, 0, 1)
    return labels, scores, support, "sparse_leiden"
