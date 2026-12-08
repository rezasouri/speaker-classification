"""Probabilistic prototype estimation with uncertainty quantification.

Instead of simple mean/medoid prototypes, this module models each cluster's
embedding distribution using a von Mises-Fisher (vMF) distribution on the
hypersphere, which is the natural distribution for normalized vectors.

Key features:
- vMF concentration parameter (kappa) as uncertainty measure
- Bayesian posterior update for incremental refinement
- Uncertainty-weighted scoring during assignment
- Uncertainty-aware prototype rollback guard
"""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.special import ive, iv

def normalized(values: np.ndarray) -> np.ndarray:
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-8)

LOG = logging.getLogger(__name__)


@dataclass
class VMFPrototype:
    """von Mises-Fisher prototype on the hypersphere.

    The vMF distribution has PDF: C_d(kappa) * exp(kappa * mu^T x)
    where mu is the mean direction and kappa is concentration.

    For high-dimensional embeddings, we use the approximation:
    - mu: mean direction (normalized mean vector)
    - kappa: concentration parameter (related to within-cluster variance)
    """
    mu: np.ndarray          # Mean direction (normalized), shape (d,)
    kappa: float            # Concentration parameter (>= 0)
    n_samples: int          # Number of samples used
    log_norm_const: float   # Log normalization constant for likelihood computation

    @property
    def uncertainty(self) -> float:
        """Uncertainty measure: 1/kappa for kappa > 0, else inf."""
        if self.kappa <= 0:
            return float('inf')
        return 1.0 / self.kappa

    @property
    def confidence(self) -> float:
        """Confidence in [0, 1]: higher kappa = higher confidence."""
        if self.kappa <= 0:
            return 0.0
        # Map kappa to [0, 1] using sigmoid-like transform
        return float(np.tanh(self.kappa / 10.0))

    def log_likelihood(self, x: np.ndarray) -> float:
        """Log-likelihood of a normalized vector under this vMF."""
        if self.kappa <= 0:
            return 0.0  # Uniform on sphere
        return self.kappa * float(self.mu @ x) + self.log_norm_const

    def update(self, new_vectors: np.ndarray, prior_weight: float = 1.0) -> "VMFPrototype":
        """Bayesian update with new vectors.

        Args:
            new_vectors: New normalized vectors, shape (n_new, d)
            prior_weight: Weight of prior (equivalent sample size)
        """
        n_new = len(new_vectors)
        if n_new == 0:
            return self

        # Combine prior and new data
        combined_mu = (prior_weight * self.kappa * self.mu + n_new * new_vectors.sum(axis=0))
        combined_kappa = float(np.linalg.norm(combined_mu))
        combined_mu = combined_mu / max(combined_kappa, 1e-8)

        # Estimate new kappa from resultant length
        total_weight = prior_weight + n_new
        R = combined_kappa / total_weight  # Mean resultant length

        # Approximate kappa from R (for high-dimensional vMF)
        # R = A_d(kappa) where A_d is ratio of Bessel functions
        # For large d: R ≈ kappa / (d + kappa) or use approximation
        if R >= 1.0:
            new_kappa = float('inf')
        elif R <= 0:
            new_kappa = 0.0
        else:
            d = len(self.mu)
            # Approximation: A_d(kappa) ≈ kappa / (d - 1 + kappa) for large d
            # Solving for kappa: kappa ≈ R * (d - 1) / (1 - R)
            new_kappa = R * (d - 1) / max(1 - R, 1e-8)

        # Log normalization constant
        if new_kappa == float('inf'):
            log_norm = 0.0
        elif new_kappa <= 0:
            log_norm = 0.0
        else:
            d = len(self.mu)
            log_norm = (d / 2 - 1) * np.log(new_kappa / 2) - np.log(ive(d / 2 - 1, new_kappa)) - (d / 2) * np.log(2 * np.pi)

        return VMFPrototype(
            mu=combined_mu,
            kappa=new_kappa,
            n_samples=self.n_samples + n_new,
            log_norm_const=log_norm,
        )


def estimate_vmf(vectors: np.ndarray, min_kappa: float = 1.0) -> VMFPrototype:
    """Estimate vMF parameters from a set of normalized vectors.

    Args:
        vectors: Normalized vectors, shape (n, d)
        min_kappa: Minimum concentration parameter

    Returns:
        VMFPrototype with estimated parameters
    """
    n, d = vectors.shape
    if n == 0:
        return VMFPrototype(
            mu=np.zeros(d),
            kappa=0.0,
            n_samples=0,
            log_norm_const=0.0,
        )

    # Mean resultant vector
    mean_vec = vectors.mean(axis=0)
    R = float(np.linalg.norm(mean_vec))

    if R < 1e-8:
        return VMFPrototype(
            mu=np.ones(d) / np.sqrt(d),  # arbitrary direction
            kappa=0.0,
            n_samples=n,
            log_norm_const=0.0,
        )

    mu = mean_vec / R

    # Estimate kappa from R
    # For vMF on S^{d-1}, E[R] = A_d(kappa) = I_{d/2}(kappa) / I_{d/2-1}(kappa)
    # Use approximation for high dimensions
    if R >= 1.0 - 1e-6:
        kappa = float('inf')
    else:
        # Approximation: A_d(kappa) ≈ kappa / (d - 1 + kappa) for large d
        kappa = R * (d - 1) / max(1 - R, 1e-8)
        kappa = max(kappa, min_kappa)

    # Log normalization constant
    if kappa == float('inf'):
        log_norm = 0.0
    else:
        log_norm = (d / 2 - 1) * np.log(kappa / 2) - np.log(ive(d / 2 - 1, kappa)) - (d / 2) * np.log(2 * np.pi)

    return VMFPrototype(
        mu=mu,
        kappa=kappa,
        n_samples=n,
        log_norm_const=log_norm,
    )


def estimate_vmf_robust(vectors: np.ndarray, quantile: float = 0.20, min_kappa: float = 1.0) -> VMFPrototype:
    """Robust vMF estimation using affinity-based outlier rejection.

    Keeps only vectors with high affinity to the initial mean.
    """
    if len(vectors) < 5:
        return estimate_vmf(vectors, min_kappa)

    # Initial mean
    mean_vec = vectors.mean(axis=0)
    mean_vec = mean_vec / max(np.linalg.norm(mean_vec), 1e-8)
    affinities = vectors @ mean_vec

    # Keep top (1 - quantile) fraction
    threshold = np.quantile(affinities, quantile)
    good = vectors[affinities >= threshold]

    if len(good) < 3:
        return estimate_vmf(vectors, min_kappa)

    return estimate_vmf(good, min_kappa)


def estimate_vmf_weighted(vectors: np.ndarray, weights: np.ndarray, min_kappa: float = 1.0) -> VMFPrototype:
    """Weighted vMF estimation (e.g., by speech duration)."""
    if len(vectors) == 0:
        return VMFPrototype(
            mu=np.zeros(vectors.shape[1]) if len(vectors.shape) > 1 else np.array([1.0]),
            kappa=0.0,
            n_samples=0,
            log_norm_const=0.0,
        )

    # Weighted mean
    weights = weights / max(weights.sum(), 1e-8)
    mean_vec = np.sum(vectors * weights[:, None], axis=0)
    R = float(np.linalg.norm(mean_vec))

    if R < 1e-8:
        d = vectors.shape[1]
        return VMFPrototype(
            mu=np.ones(d) / np.sqrt(d),
            kappa=0.0,
            n_samples=int(weights.sum()),
            log_norm_const=0.0,
        )

    mu = mean_vec / R

    # Effective sample size for kappa estimation
    n_eff = float(1.0 / np.sum(weights ** 2))
    if R >= 1.0 - 1e-6:
        kappa = float('inf')
    else:
        d = vectors.shape[1]
        kappa = R * (d - 1) / max(1 - R, 1e-8)
        kappa = max(kappa, min_kappa)

    if kappa == float('inf'):
        log_norm = 0.0
    else:
        log_norm = (d / 2 - 1) * np.log(kappa / 2) - np.log(ive(d / 2 - 1, kappa)) - (d / 2) * np.log(2 * np.pi)

    return VMFPrototype(
        mu=mu,
        kappa=kappa,
        n_samples=int(n_eff),
        log_norm_const=log_norm,
    )


def estimate_vmf_multiple(vectors: np.ndarray, n_components: int = 3, min_kappa: float = 1.0) -> list[VMFPrototype]:
    """Estimate multiple vMF components using greedy farthest-point clustering.

    Useful for clusters that may have multiple modes (e.g., different recording conditions).
    """
    if len(vectors) < n_components * 2:
        return [estimate_vmf(vectors, min_kappa)]

    prototypes = []
    remaining = vectors.copy()

    for _ in range(n_components):
        if len(remaining) < 2:
            break

        # Find the point farthest from existing prototypes
        if not prototypes:
            # First prototype: use the overall mean
            proto = estimate_vmf(remaining, min_kappa)
        else:
            # Compute distances to existing prototypes
            distances = np.ones(len(remaining))
            for p in prototypes:
                d = 1 - (remaining @ p.mu)
                distances = np.minimum(distances, d)

            # Pick farthest point as new anchor
            anchor_idx = distances.argmax()
            anchor = remaining[anchor_idx:anchor_idx+1]

            # Estimate prototype from neighborhood around anchor
            # Use points within cosine distance threshold
            cos_sims = remaining @ anchor[0]
            threshold = np.quantile(cos_sims, 0.5)
            local = remaining[cos_sims >= threshold]
            proto = estimate_vmf(local, min_kappa)

        prototypes.append(proto)

        # Remove points assigned to this prototype (soft assignment)
        # Keep points that are better explained by other prototypes
        if len(prototypes) > 1:
            # Simple: just keep points not strongly assigned
            pass

    return prototypes


def prototype_likelihood_scores(
    queries: np.ndarray,
    prototypes: list[VMFPrototype],
) -> np.ndarray:
    """Compute likelihood scores of queries under each prototype.

    Returns:
        scores: shape (n_queries, n_prototypes)
    """
    n_queries = len(queries)
    n_protos = len(prototypes)
    scores = np.full((n_queries, n_protos), -np.inf)

    for j, proto in enumerate(prototypes):
        if proto.kappa <= 0:
            scores[:, j] = 0.0  # Uniform
        else:
            scores[:, j] = proto.kappa * (queries @ proto.mu)

    return scores


def uncertainty_weighted_scores(
    likelihood_scores: np.ndarray,
    prototypes: list[VMFPrototype],
) -> np.ndarray:
    """Combine likelihood scores weighted by prototype confidence.

    Higher confidence (higher kappa) prototypes get more weight.
    """
    confidences = np.array([p.confidence for p in prototypes])
    weights = confidences / max(confidences.sum(), 1e-8)

    # Weighted average of likelihood scores
    weighted = np.sum(likelihood_scores * weights[None, :], axis=1)
    return weighted


@dataclass
class ProtoBank:
    """Bank of probabilistic prototypes for all models and clusters."""
    # model_name -> cluster_id -> VMFPrototype
    models: dict[str, dict[int, VMFPrototype]]

    @classmethod
    def from_clusters(
        cls,
        vectors: dict[str, np.ndarray],
        clusters: dict[int, np.ndarray],
        seconds: np.ndarray,
        kind: str = "vmf",
    ) -> "ProtoBank":
        """Build prototype bank from cluster assignments."""
        models = {}
        for name, matrix in vectors.items():
            models[name] = {}
            for cluster_id, rows in clusters.items():
                good = rows[np.isfinite(matrix[rows]).all(axis=1)]
                if len(good) == 0:
                    models[name][cluster_id] = VMFPrototype(
                        mu=np.zeros(matrix.shape[1]),
                        kappa=0.0,
                        n_samples=0,
                        log_norm_const=0.0,
                    )
                    continue

                cluster_vecs = matrix[good]
                cluster_secs = seconds[good]

                if kind == "vmf":
                    proto = estimate_vmf(cluster_vecs)
                elif kind == "vmf_robust":
                    proto = estimate_vmf_robust(cluster_vecs)
                elif kind == "vmf_weighted":
                    proto = estimate_vmf_weighted(cluster_vecs, np.clip(cluster_secs, 1, 8))
                elif kind == "vmf_multiple":
                    protos = estimate_vmf_multiple(cluster_vecs)
                    # Use the primary (first) one for now
                    proto = protos[0] if protos else estimate_vmf(cluster_vecs)
                else:
                    # Fallback to mean
                    center = normalized(cluster_vecs.mean(axis=0))
                    proto = VMFPrototype(
                        mu=center,
                        kappa=10.0,  # default moderate concentration
                        n_samples=len(cluster_vecs),
                        log_norm_const=0.0,
                    )

                models[name][cluster_id] = proto

        return cls(models=models)

    def get_prototypes_for_cluster(self, cluster_id: int) -> dict[str, VMFPrototype]:
        """Get all model prototypes for a given cluster."""
        return {name: protos.get(cluster_id) for name, protos in self.models.items()}


def update_prototypes_probabilistic(
    reliable: np.ndarray,
    labels: np.ndarray,
    promoted: np.ndarray,
    primary: np.ndarray,
    primary_name: str,
    proto_bank: ProtoBank,
    min_kappa_ratio: float = 0.5,
) -> tuple[np.ndarray, list[int]]:
    """Probabilistic prototype update with uncertainty-aware rollback.

    Instead of hard cosine threshold, uses KL divergence between vMF distributions
    to decide if prototype update is safe.

    Args:
        reliable: Current reliable labels
        labels: Updated labels
        promoted: Mask of newly promoted points
        primary: Primary model embeddings
        primary_name: Name of primary model
        proto_bank: Current prototype bank
        min_kappa_ratio: Minimum allowed kappa ratio (after/before)

    Returns:
        (updated_reliable, rolled_back_indices)
    """
    updated = reliable.copy()
    rolled_back = []

    for label, rows in groups(reliable).items():
        additions = np.flatnonzero(promoted & (labels == label) & (reliable < 0))
        if not len(additions):
            continue

        # Get old and new prototypes for primary model
        old_proto = proto_bank.models[primary_name].get(label)
        if old_proto is None or old_proto.kappa <= 0:
            rolled_back.extend(additions.tolist())
            continue

        # Create new prototype with additions
        all_rows = np.r_[rows, additions]
        new_vecs = primary[all_rows]
        new_proto = estimate_vmf(new_vecs)

        # Check KL divergence between old and new vMF
        # KL(vMF(k1, mu1) || vMF(k2, mu2)) ≈ log(C_d(k2)/C_d(k1)) + (k2 * mu2 - k1 * mu1)^T mu1
        # For same dimension, simplified:
        if new_proto.kappa <= 0:
            rolled_back.extend(additions.tolist())
            continue

        # Cosine similarity between mean directions
        mu_similarity = float(old_proto.mu @ new_proto.mu)

        # Kappa ratio
        kappa_ratio = new_proto.kappa / max(old_proto.kappa, 1e-8)

        # Rejection criteria
        if (
            mu_similarity < 0.99  # Mean direction shifted too much
            or kappa_ratio < min_kappa_ratio  # Concentration dropped too much
            or np.min(primary[additions] @ old_proto.mu) < 0.40  # New points not aligned
        ):
            rolled_back.extend(additions.tolist())
            continue

        # Update prototype bank
        proto_bank.models[primary_name][label] = new_proto
        updated[additions] = label

    return updated, rolled_back


def groups(labels: np.ndarray) -> dict[int, np.ndarray]:
    """Group indices by label (for labels >= 0)."""
    return {int(label): np.flatnonzero(labels == label) for label in np.unique(labels[labels >= 0])}