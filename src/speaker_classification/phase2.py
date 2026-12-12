"""Unknown-K core clustering and evidence-gated prototype refinement."""

from dataclasses import dataclass
from math import ceil

import numpy as np
from scipy.special import expit

from .clustering import cluster, cosine, graph_edges, leiden
from .probabilistic_prototypes import (
    ProtoBank,
    VMFPrototype,
    estimate_vmf,
    estimate_vmf_multiple,
    estimate_vmf_robust,
    estimate_vmf_weighted,
    prototype_likelihood_scores,
    uncertainty_weighted_scores,
    update_prototypes_probabilistic,
)

MODELS = ("wespeaker", "titanet", "eres2netv2", "campp", "ecapa", "wavlm")
DURATION_BINS = np.array([0.5, 1, 2, 3, 5, 10])
STRATEGIES = (
    "unanimous",
    "super4",
    "super5",
    "weighted",
    "equal_calibrated",
    "weighted_calibrated",
    "logistic",
    "adaptive",
    "cascade",
    "wespeaker",  # kept for backwards compatibility
)


@dataclass
class Refinement:
    labels: np.ndarray
    raw_evidence: np.ndarray
    support: np.ndarray
    status: np.ndarray
    candidates: np.ndarray
    assignments: list
    merges: list
    details: dict


def normalized(values: np.ndarray) -> np.ndarray:
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-8)


def groups(labels: np.ndarray) -> dict[int, np.ndarray]:
    return {int(label): np.flatnonzero(labels == label) for label in np.unique(labels[labels >= 0])}


def prototypes(values: np.ndarray, kind: str, duration: np.ndarray) -> np.ndarray:
    """Summarize one model's finite vectors. Every representative stays in its native space."""
    if not len(values):
        return np.empty((0, values.shape[1]), dtype=np.float32)
    center = normalized(values.mean(axis=0))
    affinity = values @ center
    if kind == "medoid":
        return values[[int(affinity.argmax())]]
    if kind == "robust" and len(values) >= 5:
        center = normalized(values[affinity >= np.quantile(affinity, 0.20)].mean(axis=0))
    if kind == "weighted":
        center = normalized(np.average(values, axis=0, weights=np.clip(duration, 1, 8)))
    if kind == "multiple" and len(values) >= 4:
        anchors = [int(affinity.argmax())]
        for _ in range(min(2, len(values) - 1)):
            remaining = values @ values[anchors].T
            anchors.append(int(remaining.max(axis=1).argmin()))
        partition = (values @ values[anchors].T).argmax(axis=1)
        return np.stack(
            [
                center,
                *[normalized(values[partition == j].mean(axis=0)) for j in np.unique(partition)],
            ]
        )
    return center[None, :]


def initial_core(
    primary: np.ndarray, seconds: np.ndarray, quality: np.ndarray, config: dict, floor: float
):
    eligible = np.flatnonzero(
        np.isfinite(primary).all(axis=1) & (seconds >= config["core_seconds"]) & quality
    )
    output = np.full(len(primary), -1, dtype=int)
    if len(eligible) < 2:
        return output
    values = primary[eligible]
    method = config["core_method"]

    # Soft dense/sparse transition
    dense_limit = config.get("dense_limit", 2500)
    transition_zone = config.get("dense_transition_zone", 1000)  # size of transition region
    use_sparse = method == "sparse"

    if not use_sparse and len(eligible) <= dense_limit:
        # Dense regime: full cosine similarity + clustering
        tuning = 3 if method == "hdbscan" else 0.5 if method == "leiden" else 1
        labels = cluster(cosine(values), method, floor, tuning, config["seed"])
    elif use_sparse or len(eligible) > dense_limit + transition_zone:
        # Sparse regime: k-NN graph + Leiden
        edges = graph_edges(values, config.get("neighbors", 75), floor, threads=1)
        labels = leiden(len(values), edges, config.get("resolution", 0.5), config["seed"])
    else:
        # Transition zone: blend dense and sparse
        # Run both and combine via co-association
        tuning = 3 if method == "hdbscan" else 0.5 if method == "leiden" else 1
        dense_labels = cluster(cosine(values), method, floor, tuning, config["seed"])
        edges = graph_edges(values, config.get("neighbors", 75), floor, threads=1)
        sparse_labels = leiden(len(values), edges, config.get("resolution", 0.5), config["seed"])

        # Weight based on position in transition zone
        t = (len(eligible) - dense_limit) / transition_zone
        t = np.clip(t, 0, 1)
        # Use co-association matrix to blend
        from .clustering import coassociation
        coassoc = coassociation([dense_labels, sparse_labels])
        # Cluster the co-association matrix
        labels = cluster(coassoc, "average", 0.5, 1, config["seed"])

    for label, rows in groups(labels).items():
        if len(rows) >= config.get("minimum_core", 2):
            output[eligible[rows]] = label
    return output


def bank(
    vectors: dict[str, np.ndarray], members: dict[int, np.ndarray], seconds: np.ndarray, kind: str
):
    """Build prototype bank.

    For probabilistic kinds (vmf, vmf_robust, vmf_weighted, vmf_multiple),
    returns a ProtoBank object. For backward compatibility, also supports
    legacy kinds by wrapping in a compatible format.
    """
    probabilistic_kinds = {"vmf", "vmf_robust", "vmf_weighted", "vmf_multiple"}

    if kind in probabilistic_kinds:
        return ProtoBank.from_clusters(vectors, members, seconds, kind)

    # Legacy mode: return list of centers per cluster per model
    output = {}
    for name, matrix in vectors.items():
        by_cluster = []
        for rows in members.values():
            good = rows[np.isfinite(matrix[rows]).all(axis=1)]
            by_cluster.append(prototypes(matrix[good], kind, seconds[good]))
        output[name] = by_cluster
    return output


def model_scores_probabilistic(
    queries: np.ndarray,
    matrix: np.ndarray,
    proto_bank: ProtoBank,
    model_name: str,
) -> np.ndarray:
    """Score queries against probabilistic prototypes for one model.

    Uses hybrid scoring: cosine similarity weighted by prototype confidence (kappa-based).
    This keeps scores in [-1, 1] range compatible with existing cosine-based calibration.
    """
    n_queries = len(queries)
    clusters = sorted(proto_bank.models.get(model_name, {}).keys())
    n_clusters = len(clusters)
    scores = np.full((n_queries, n_clusters), np.nan, dtype=np.float32)

    for j, cluster_id in enumerate(clusters):
        proto = proto_bank.models[model_name].get(cluster_id)
        if proto is None or proto.kappa <= 0:
            continue
        finite = np.isfinite(matrix[queries]).all(axis=1)
        if not finite.any():
            continue
        # Cosine similarity
        cos_sims = matrix[queries[finite]] @ proto.mu
        # Weight by confidence (derived from kappa, mapped to [0, 1])
        # This keeps scores compatible with cosine-based calibration
        scores[finite, j] = cos_sims * proto.confidence

    return scores


def model_scores(queries: np.ndarray, matrix: np.ndarray, centers: list[np.ndarray]) -> np.ndarray:
    scores = np.full((len(queries), len(centers)), np.nan, dtype=np.float32)
    finite = np.isfinite(matrix[queries]).all(axis=1)
    available = [i for i, reps in enumerate(centers) if len(reps)]
    if not available or not finite.any():
        return scores
    all_centers = np.concatenate([centers[i] for i in available])
    features = matrix[queries[finite]]
    products = features @ all_centers.T
    i = 0
    for j in available:
        width = len(centers[j])
        scores[finite, j] = products[:, i : i + width].max(axis=1)
        i += width
    return scores


def score_details(raw: np.ndarray, seconds: np.ndarray, calibration: dict):
    buckets = np.searchsorted(DURATION_BINS, seconds, side="right")
    floors = np.stack(
        [np.asarray(meta["floors"])[buckets] for meta in calibration["models"].values()]
    )
    logistics = np.stack(
        [np.asarray(meta["logistic"])[buckets] for meta in calibration["models"].values()]
    )
    probability = expit(raw * logistics[:, :, 0, None] + logistics[:, :, 1, None])
    weights = np.stack(
        [np.asarray(meta["weights"])[buckets] for meta in calibration["models"].values()]
    )
    return floors, probability, weights


def verify(raw: np.ndarray, seconds: np.ndarray, calibration: dict, strategy: str, margin: float):
    """Return a winning prototype and evidence. Missing models cast no vote."""
    floors, probability, duration_weights = score_details(raw, seconds, calibration)
    availability = np.isfinite(raw)
    safe = np.where(availability, raw, -np.inf)
    best = safe.argmax(axis=2)
    top = np.take_along_axis(safe, best[:, :, None], axis=2)[:, :, 0]
    runner = np.sort(safe, axis=2)[:, :, -2] if raw.shape[2] > 1 else np.full(top.shape, -np.inf)
    separation = np.subtract(top, runner, out=np.zeros_like(top), where=np.isfinite(top))
    individual = np.isfinite(top) & (top >= floors) & (separation >= margin / 2)
    votes = availability & individual[:, :, None] & (best[:, :, None] == np.arange(raw.shape[2]))
    total = votes.sum(axis=0)
    present = availability.any(axis=2).sum(axis=0)

    # Determine primary model index (first available in calibration order)
    primary = 0
    if strategy in {"wespeaker", "cascade"}:
        # For backwards compatibility, use first model as "primary"
        fused = probability[primary].copy()
    else:
        model_weights = np.asarray([m["weight"] for m in calibration["models"].values()])
        w = (
            duration_weights
            if strategy == "adaptive"
            else (
                model_weights[:, None]
                if strategy in {"weighted_calibrated", "weighted"}
                else np.ones((len(model_weights), 1))
            )
        )
        denominator = (availability * w[:, :, None]).sum(axis=0)
        fused = np.divide(
            (np.nan_to_num(probability) * w[:, :, None]).sum(axis=0), np.maximum(denominator, 1e-8)
        )
        fused[denominator == 0] = np.nan
        if strategy == "logistic":
            coef = np.asarray(calibration["fusion"][0])
            logits = np.sum(np.where(availability, raw, 0) * coef[:, None, None], axis=0)
            learned = expit(logits + calibration["fusion"][1])
            fused = np.where(availability.all(axis=0), learned, fused)
        if strategy in {"unanimous", "super4", "super5", "weighted"}:
            fused = fused + (votes * w[:, :, None]).sum(axis=0)
    ranking = np.where(np.isfinite(fused), fused, -np.inf)
    choice = ranking.argmax(axis=1)
    row = np.arange(len(choice))
    enough = total[row, choice] >= np.maximum(2, np.ceil(present * 2 / 3))
    if strategy == "unanimous":
        enough = (present >= 2) & (total[row, choice] == present)
    if strategy in {"super4", "super5"}:
        required = 4 if strategy == "super4" else 5
        enough = (present >= required) & (total[row, choice] >= required)
    # "wespeaker" strategy now uses multi-model consensus (same as weighted)
    if strategy == "cascade":
        # Cascade: require strong evidence from primary model OR multi-model consensus
        clear = (
            votes[primary, row, choice]
            & (raw[primary, row, choice] >= floors[primary] + 0.10)
            & (separation[primary] >= margin)
        )
        enough = clear | enough
    target_scores = raw[:, row, choice]
    chosen_support = votes[:, row, choice]
    excluded = safe.copy()
    excluded[:, row, choice] = -np.inf
    competitor = excluded.max(axis=2)
    gap = np.subtract(
        target_scores,
        competitor,
        out=np.zeros_like(target_scores),
        where=np.isfinite(target_scores),
    )
    apart = np.any(chosen_support & (gap >= margin), axis=0)
    # "wespeaker" strategy now uses multi-model separation check (same as others)
    apart &= ~np.any(individual & (best != choice[None, :]) & (separation > 2 * margin), axis=0)
    accepted = enough & apart
    if raw.shape[2] == 1:
        strong = chosen_support & (target_scores >= floors + 0.08)
        accepted &= strong.sum(axis=0) >= 2
    if strategy in {"unanimous", "super4", "super5", "weighted"}:
        evidence = np.nanmean(probability[:, row, choice], axis=0)
    else:
        evidence = fused[row, choice]

    return choice, accepted, evidence, chosen_support, gap, target_scores


def merge_cores(
    labels: np.ndarray, matrix: np.ndarray, models: dict, calibration: dict, config: dict
):
    """Use global core proposals and recheck all original centers to prevent chains."""
    history = []
    members = groups(labels)
    if len(members) < 2 or config.get("merge") == "off":
        return labels.copy(), history
    keys = list(members)
    centers = np.stack([normalized(matrix[rows].mean(axis=0)) for rows in members.values()])
    # Use primary model's floor from config, or first available model
    primary_name = config.get("primary_model", list(calibration["models"])[0])
    primary = calibration["models"][primary_name]["global_floor"]
    shift = {"conservative": 0.12, "moderate": 0.05, "aggressive": -0.01}[config["merge"]]
    floor = primary + shift
    if len(centers) <= 2000:
        comparisons = centers @ centers.T
        left, right = np.where(np.triu(comparisons >= floor, 1))
        ranked = comparisons[left, right]
    else:
        proposals = graph_edges(centers, 75, floor, threads=1)
        left = np.asarray([p[0] for p in proposals], dtype=int)
        right = np.asarray([p[1] for p in proposals], dtype=int)
        ranked = np.asarray([p[2] for p in proposals])
    order = np.lexsort((right, left, -ranked))
    original = {key: [i] for i, key in enumerate(keys)}
    parents = {key: key for key in keys}

    def root(key):
        while parents[key] != key:
            key = parents[key]
        return key

    for idx in order:
        a, b = root(keys[left[idx]]), root(keys[right[idx]])
        if a == b:
            continue
        cross = centers[original[a]] @ centers[original[b]].T
        rows_a, rows_b = members[a], members[b]
        scores = {}
        votes = {}
        for name, matrix_model in models.items():
            first = rows_a[np.isfinite(matrix_model[rows_a]).all(axis=1)]
            second = rows_b[np.isfinite(matrix_model[rows_b]).all(axis=1)]
            if len(first) < 2 or len(second) < 2:
                continue
            first = first[np.linspace(0, len(first) - 1, min(32, len(first)), dtype=int)]
            second = second[np.linspace(0, len(second) - 1, min(32, len(second)), dtype=int)]
            u, v = matrix_model[first], matrix_model[second]
            center_score = float(normalized(u.mean(axis=0)) @ normalized(v.mean(axis=0)))
            lower = float(np.quantile(u @ v.T, 0.10))
            base = calibration["models"][name]["global_floor"]
            scores[name] = [center_score, lower]
            votes[name] = center_score >= base + shift and lower >= base - 0.12 + shift
        # Multi-model consensus: require majority of available models to agree
        needed = max(1, ceil(len(votes) * 2 / 3)) if config.get("merge_multimodel", True) else 1
        # No single-model veto; use consensus across all available models
        consent = sum(votes.values()) >= needed and float(cross.min()) >= floor
        history.append(
            dict(
                source_cluster=b,
                target_cluster=a,
                model_scores=scores,
                model_votes=votes,
                decision_margin=float(cross.min() - floor),
                decision="merge" if consent else "reject",
                decision_reason="center_and_lower_quantile"
                if consent
                else "insufficient_cross_cluster_evidence",
            )
        )
        if consent:
            parents[b] = a
            members[a] = np.sort(np.r_[rows_a, rows_b])
            original[a].extend(original[b])
    return np.array([root(int(label)) if label >= 0 else -1 for label in labels]), history


def update_prototypes(
    reliable: np.ndarray, labels: np.ndarray, promoted: np.ndarray, primary: np.ndarray
):
    """Roll back an update as a whole for a cluster whose trusted anchor loses cohesion."""
    updated = reliable.copy()
    rolled_back = []
    for label, rows in groups(reliable).items():
        additions = np.flatnonzero(promoted & (labels == label) & (reliable < 0))
        if not len(additions):
            continue
        anchors = primary[rows]
        before = normalized(anchors.mean(axis=0))
        after = normalized(primary[np.r_[rows, additions]].mean(axis=0))
        if (
            float(before @ after) < 0.99
            or np.quantile(anchors @ after, 0.1) < np.quantile(anchors @ before, 0.1) - 0.025
            or np.min(primary[additions] @ before) < 0.40
        ):
            rolled_back.extend(additions.tolist())
            continue
        updated[additions] = label
    return updated, rolled_back


def refine(
    vectors: dict[str, np.ndarray],
    seconds: np.ndarray,
    quality: np.ndarray,
    calibration: dict,
    config: dict,
    *,
    log: bool = True,
) -> Refinement:
    """Run on a prepared anonymous feature panel. Ground truth is absent from this API."""
    # Use first available model from calibration as primary for core building
    model_names = list(calibration["models"])
    primary_name = config.get("primary_model", model_names[0] if model_names else "wespeaker")
    primary = vectors[primary_name]
    valid = np.isfinite(primary).all(axis=1)
    floor = calibration["models"][primary_name]["global_floor"]
    labels = initial_core(primary, seconds, quality, config, floor)
    original = labels.copy()
    merges, history = [], []
    raw_evidence = np.full(len(primary), np.nan)
    support = np.zeros(len(primary), dtype=int)
    status = np.where(valid, "UNCERTAIN", "INSUFFICIENT_SPEECH").astype("U32")
    core = labels >= 0
    status[core] = "ACCEPTED"
    iterations = 0
    rollbacks = 0
    confirmed_new = 0
    reliable = original.copy()
    for iteration in range(1, config.get("iterations", 1) + 1):
        iterations = iteration
        before = labels.copy()
        merged, changes = merge_cores(reliable, primary, vectors, calibration, config)
        merges.extend({**change, "iteration": iteration} for change in changes)
        for label in groups(reliable):
            target = int(merged[np.flatnonzero(reliable == label)[0]])
            labels[labels == label] = target
        reliable = merged
        reference = groups(reliable)
        if not reference or not config.get("assign", True):
            break
        ids = np.asarray(list(reference))
        banks = bank(vectors, reference, seconds, config["prototype"])
        strategy = config["strategy"]

        # Check if using probabilistic prototypes
        use_probabilistic = isinstance(banks, ProtoBank)

        for query in np.array_split(
            np.flatnonzero(valid & (labels < 0)), max(1, ceil(len(labels) / 512))
        ):
            if not len(query):
                continue
            if use_probabilistic:
                raw = np.stack(
                    [model_scores_probabilistic(query, vectors[name], banks, name)
                     for name in calibration["models"]]
                )
            else:
                raw = np.stack(
                    [model_scores(query, vectors[name], banks[name]) for name in calibration["models"]]
                )
            chosen, accept, evidence, votes, gap, scores = verify(
                raw, seconds[query], calibration, strategy, config["margin"]
            )
            winners = ids[chosen]
            labels[query[accept]] = winners[accept]
            status[query[accept]] = "ACCEPTED"
            raw_evidence[query] = evidence
            support[query] = votes.sum(axis=0)
            if log:
                for j, index in enumerate(query):
                    model_names = list(calibration["models"])
                    available = np.isfinite(scores[:, j])
                    history.append(
                        dict(
                            row=int(index),
                            source_cluster=-1,
                            target_cluster=int(winners[j]),
                            participating_models=[
                                name for k, name in enumerate(model_names) if available[k]
                            ],
                            model_scores={
                                name: float(scores[k, j])
                                for k, name in enumerate(model_names)
                                if available[k]
                            },
                            model_votes={
                                name: bool(votes[k, j])
                                for k, name in enumerate(model_names)
                                if available[k]
                            },
                            model_margins={
                                name: float(gap[k, j])
                                for k, name in enumerate(model_names)
                                if available[k] and np.isfinite(gap[k, j])
                            },
                            decision_margin=float(np.clip(np.max(gap[:, j][available]), -1, 2))
                            if available.any()
                            else None,
                            calibrated_fusion_score=float(evidence[j]),
                            decision="assign" if accept[j] else "defer",
                            decision_reason="prototype_evidence"
                            if accept[j]
                            else "insufficient_or_ambiguous_evidence",
                            iteration=iteration,
                        )
                    )
        if config.get("update") and iteration < config.get("iterations", 1):
            promote = (
                (original < 0)
                & (labels >= 0)
                & (support >= 3)
                & (raw_evidence >= 0.97)
                & (seconds >= 2)
            )
            if use_probabilistic and isinstance(banks, ProtoBank):
                reliable, declined = update_prototypes_probabilistic(
                    reliable, labels, promote, primary, primary_name, banks
                )
            else:
                reliable, declined = update_prototypes(reliable, labels, promote, primary)
            rollbacks += len(declined)
            if log:
                history.extend(
                    dict(
                        row=row,
                        source_cluster=int(labels[row]),
                        target_cluster=int(labels[row]),
                        decision="rollback",
                        decision_reason="prototype_cohesion_guard",
                        iteration=iteration,
                    )
                    for row in declined
                )
        if np.array_equal(before, labels):
            break
    unknown = np.flatnonzero(valid & (labels < 0))
    candidates = np.full(len(labels), -1, dtype=int)
    status[unknown[~quality[unknown]]] = "OUTLIER"
    if len(unknown) >= 2 and config.get("discover", True):
        new_edges = graph_edges(primary[unknown], 12, floor + 0.12, threads=1)
        proposed = leiden(len(unknown), new_edges, 1, config["seed"])
        for label, local in groups(proposed).items():
            if len(local) >= 2:
                rows = unknown[local]
                values = primary[rows]
                cohesions = values @ normalized(values.mean(axis=0))
                if float(np.quantile(cohesions, 0.1)) >= floor + 0.17:
                    candidates[rows] = label
                    status[rows] = "NEW_SPEAKER_CANDIDATE"
                    # Novelty requires agreement between model spaces and separation from every
                    # existing reference. If that evidence is unavailable, the group stays pending.
                    if len(rows) < 3 or not quality[rows].all():
                        continue
                    independent = 0
                    existing = groups(reliable)
                    for name, matrix in vectors.items():
                        group = matrix[rows]
                        if not np.isfinite(group).all():
                            continue
                        bound = calibration["models"][name]["global_floor"]
                        pair = group @ group.T
                        if float(pair[np.triu_indices(len(rows), 1)].min()) < bound + 0.10:
                            continue
                        known = [
                            matrix[ids][np.isfinite(matrix[ids]).all(axis=1)]
                            for ids in existing.values()
                        ]
                        centroids = [
                            normalized(values.mean(axis=0)) for values in known if len(values)
                        ]
                        if (
                            centroids
                            and float((group @ np.stack(centroids).T).max()) >= bound - 0.04
                        ):
                            continue
                        independent += 1
                    if independent >= 3:
                        labels[rows] = int(labels.max()) + 1
                        status[rows] = "ACCEPTED"
                        candidates[rows] = -1
                        confirmed_new += 1
    return Refinement(
        labels,
        raw_evidence,
        support,
        status,
        candidates,
        history,
        merges,
        {
            "initial_core_clusters": len(groups(original)),
            "prototype_update_rollbacks": rollbacks,
            "confirmed_new_clusters": confirmed_new,
            "initial_core_recordings": int(core.sum()),
            "reassigned_recordings": int(((original < 0) & (labels >= 0)).sum()),
            "iterations": iterations,
            "unresolved": int(np.sum(valid & (labels < 0))),
            "unresolved_candidate_clusters": len(groups(candidates)),
        },
    )
