"""Assignment probability calibration for cluster assignments.

Learns a mapping from assignment-time evidence features to the probability
that a cluster assignment is correct (i.e., the recording's true speaker
matches the dominant speaker of the assigned cluster).

This is distinct from pairwise verification calibration which operates on
pair trials. Assignment calibration operates on the cluster assignment decision
and requires held-out labeled data with known speaker identities.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

LOG = logging.getLogger(__name__)


@dataclass
class AssignmentCalibrator:
    """Calibrator for cluster assignment probabilities.

    Uses isotonic regression on a 1D evidence score by default, with an
    optional multi-feature logistic regression for richer calibration.
    """
    method: str = "isotonic"  # "isotonic" or "logistic"
    feature_names: tuple[str, ...] = ("evidence", "support", "cluster_size", "speech_duration", "cohesion")
    isotonic_regressor: Any = None
    logistic_regressor: Any = None
    scaler: Any = None
    fitted: bool = False

    def __post_init__(self):
        if self.method not in ("isotonic", "logistic"):
            raise ValueError(f"Unknown method {self.method}")

    def _prepare_features(self, df: pd.DataFrame) -> np.ndarray:
        """Extract and normalize features for calibration."""
        if self.method == "isotonic":
            # Use the primary evidence score for isotonic regression
            return df["evidence"].to_numpy(dtype=float).reshape(-1, 1)
        else:
            # Multi-feature logistic regression
            features = []
            for name in self.feature_names:
                if name in df.columns:
                    features.append(df[name].to_numpy(dtype=float))
                else:
                    features.append(np.zeros(len(df), dtype=float))
            X = np.column_stack(features)
            if self.scaler is not None:
                X = self.scaler.transform(X)  # type: ignore[attr-defined]
            return X

    def fit(self, evidence_df: pd.DataFrame, y: np.ndarray) -> "AssignmentCalibrator":
        """Fit the calibrator on labeled assignment data.

        Args:
            evidence_df: DataFrame with columns including 'evidence', 'support',
                         'cluster_size', 'speech_duration', 'cohesion', and 'correct'
            y: Binary labels (1 = assignment correct, 0 = incorrect)
        """
        # For isotonic, we need evidence and correctness
        if self.method == "isotonic":
            X = evidence_df["evidence"].to_numpy(dtype=float)
            # IsotonicRegression expects 1D input
            self.isotonic_regressor = IsotonicRegression(out_of_bounds="clip")
            self.isotonic_regressor.fit(X, y)
        else:
            # Multi-feature logistic regression
            X = self._prepare_features(evidence_df)
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
            self.logistic_regressor = LogisticRegression(
                C=1.0, max_iter=1000, class_weight="balanced", solver="lbfgs"
            )
            self.logistic_regressor.fit(X_scaled, y)

        self.fitted = True
        return self

    def predict_proba(self, evidence_df: pd.DataFrame) -> np.ndarray:
        """Predict calibrated assignment probabilities.

        Returns:
            Array of probabilities in [0, 1] for each row.
        """
        if not self.fitted:
            raise RuntimeError("Calibrator not fitted. Call fit() first.")

        if self.method == "isotonic":
            X = evidence_df["evidence"].to_numpy(dtype=float)
            probs = self.isotonic_regressor.predict(X)  # type: ignore[attr-defined]
            return np.clip(probs, 0.0, 1.0)
        else:
            X = self._prepare_features(evidence_df)
            if self.scaler is not None:
                X = self.scaler.transform(X)  # type: ignore[attr-defined]
            probs = self.logistic_regressor.predict_proba(X)[:, 1]  # type: ignore[attr-defined]
            return np.clip(probs, 0.0, 1.0)

    def to_dict(self) -> dict:
        """Serialize calibrator to dictionary for JSON storage."""
        data: dict[str, Any] = {
            "method": self.method,
            "feature_names": list(self.feature_names),
            "fitted": self.fitted,
        }
        if self.method == "isotonic" and self.isotonic_regressor is not None:
            # IsotonicRegression stores the fitted function in f_ which is an interp1d
            # We need to extract the knots and values
            iso = self.isotonic_regressor
            data["isotonic"] = {
                "X_min": float(iso.X_min_),  # type: ignore[attr-defined]
                "X_max": float(iso.X_max_),  # type: ignore[attr-defined]
                "x": iso.f_.x.tolist(),  # type: ignore[attr-defined]
                "y": iso.f_.y.tolist(),  # type: ignore[attr-defined]
            }
        elif self.method == "logistic" and self.logistic_regressor is not None:
            data["logistic"] = {
                "coef": self.logistic_regressor.coef_.tolist(),  # type: ignore[attr-defined]
                "intercept": self.logistic_regressor.intercept_.tolist(),  # type: ignore[attr-defined]
                "classes": self.logistic_regressor.classes_.tolist(),  # type: ignore[attr-defined]
            }
            if self.scaler is not None:
                data["scaler"] = {
                    "mean": self.scaler.mean_.tolist(),  # type: ignore[attr-defined]
                    "scale": self.scaler.scale_.tolist(),  # type: ignore[attr-defined]
                    "var": self.scaler.var_.tolist(),  # type: ignore[attr-defined]
                }
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "AssignmentCalibrator":
        """Deserialize calibrator from dictionary."""
        calibrator = cls(
            method=data["method"],
            feature_names=tuple(data.get("feature_names", ("evidence", "support", "cluster_size", "speech_duration", "cohesion"))),
            fitted=data.get("fitted", False),
        )
        if calibrator.method == "isotonic" and "isotonic" in data:
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.X_min_ = data["isotonic"]["X_min"]  # type: ignore[attr-defined]
            iso.X_max_ = data["isotonic"]["X_max"]  # type: ignore[attr-defined]
            # Reconstruct interp1d from knots
            x = np.array(data["isotonic"]["x"])
            y = np.array(data["isotonic"]["y"])
            iso.f_ = interp1d(x, y, kind="linear", bounds_error=False, fill_value=(float(y[0]), float(y[-1])))  # type: ignore[arg-type]
            calibrator.isotonic_regressor = iso
        elif calibrator.method == "logistic" and "logistic" in data:
            lr = LogisticRegression()
            lr.coef_ = np.array(data["logistic"]["coef"])  # type: ignore[attr-defined]
            lr.intercept_ = np.array(data["logistic"]["intercept"])  # type: ignore[attr-defined]
            lr.classes_ = np.array(data["logistic"]["classes"])  # type: ignore[attr-defined]
            calibrator.logistic_regressor = lr
            if "scaler" in data:
                scaler = StandardScaler()
                scaler.mean_ = np.array(data["scaler"]["mean"])  # type: ignore[attr-defined]
                scaler.scale_ = np.array(data["scaler"]["scale"])  # type: ignore[attr-defined]
                scaler.var_ = np.array(data["scaler"]["var"])  # type: ignore[attr-defined]
                scaler.n_samples_seen_ = 1000  # placeholder
                calibrator.scaler = scaler
        return calibrator

    def save(self, path: Path) -> None:
        """Save calibrator to JSON file."""
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: Path) -> "AssignmentCalibrator":
        """Load calibrator from JSON file."""
        data = json.loads(path.read_text())
        return cls.from_dict(data)


def build_calibration_dataset(
    predictions: pd.DataFrame,
    truth: pd.DataFrame,
    min_cluster_size: int = 2,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Build calibration dataset from predictions and ground truth.

    Args:
        predictions: Output from predict() with columns including
                     label_index, predicted_speaker_id, status,
                     pair_verification_evidence, model_support,
                     cluster_cohesion_cosine, cluster_size, speech_duration
        truth: Ground truth with columns audio_id, speaker
        min_cluster_size: Minimum cluster size to consider (avoid singleton noise)

    Returns:
        (evidence_df, y) where evidence_df has calibration features and y is binary correctness
    """
    # Merge predictions with ground truth
    merged = predictions.merge(truth[["audio_id", "speaker"]], on="audio_id", how="inner")

    # Only consider accepted assignments (label_index >= 0)
    accepted = merged[merged["label_index"] >= 0].copy()  # type: ignore[assignment]

    if len(accepted) == 0:
        return pd.DataFrame(), np.array([], dtype=int)

    # Determine dominant speaker per predicted cluster
    cluster_dominant = (
        accepted.groupby("predicted_speaker_id")["speaker"]
        .agg(lambda x: x.value_counts().index[0])
        .to_dict()
    )
    cluster_sizes = accepted.groupby("predicted_speaker_id").size().to_dict()

    # Filter by minimum cluster size
    valid_clusters: list[str] = [cid for cid, size in cluster_sizes.items() if size >= min_cluster_size]
    accepted = accepted[accepted["predicted_speaker_id"].isin(valid_clusters)].copy()  # type: ignore[assignment]

    if len(accepted) == 0:
        return pd.DataFrame(), np.array([], dtype=int)

    # Assignment is correct if true speaker matches cluster's dominant speaker
    accepted["dominant_speaker"] = accepted["predicted_speaker_id"].map(cluster_dominant)  # type: ignore[arg-type]
    accepted["correct"] = (accepted["speaker"] == accepted["dominant_speaker"]).astype(int)

    # Build feature dataframe
    evidence_df = pd.DataFrame({
        "evidence": accepted["pair_verification_evidence"].fillna(0.0),  # type: ignore[attr-defined]
        "support": accepted["model_support"].fillna(0).astype(int),  # type: ignore[attr-defined]
        "cluster_size": accepted["cluster_size"].fillna(0).astype(int),  # type: ignore[attr-defined]
        "speech_duration": accepted["speech_duration"].fillna(0.0),  # type: ignore[attr-defined]
        "cohesion": accepted["cluster_cohesion_cosine"].fillna(0.0),  # type: ignore[attr-defined]
        "correct": accepted["correct"],
    })

    y = evidence_df["correct"].to_numpy(dtype=int)
    return evidence_df, y


def train_assignment_calibrator(
    calibration_predictions: pd.DataFrame,
    calibration_truth: pd.DataFrame,
    method: str = "isotonic",
) -> AssignmentCalibrator:
    """Train an assignment calibrator on calibration split data.

    Args:
        calibration_predictions: Predictions on calibration split (from phase2 predict)
        calibration_truth: Ground truth for calibration split
        method: "isotonic" or "logistic"

    Returns:
        Fitted AssignmentCalibrator
    """
    evidence_df, y = build_calibration_dataset(calibration_predictions, calibration_truth)

    if len(evidence_df) == 0:
        raise ValueError("No valid calibration data after filtering")

    LOG.info(f"Training assignment calibrator on {len(evidence_df)} samples "
             f"(positive rate: {y.mean():.3f})")

    calibrator = AssignmentCalibrator(method=method)
    calibrator.fit(evidence_df, y)
    return calibrator


def evaluate_calibrator(
    calibrator: AssignmentCalibrator,
    test_predictions: pd.DataFrame,
    test_truth: pd.DataFrame,
) -> dict:
    """Evaluate calibrator on test data.

    Returns:
        Dictionary with calibration metrics (ECE, MCE, Brier, AUC)
    """
    evidence_df, y = build_calibration_dataset(test_predictions, test_truth)

    if len(evidence_df) == 0:
        return {"error": "No valid test data"}

    probs = calibrator.predict_proba(evidence_df)

    # Expected Calibration Error (ECE)
    n_bins = 10
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(probs, bin_edges) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    ece = 0.0
    mce = 0.0
    for i in range(n_bins):
        mask = bin_indices == i
        if mask.sum() > 0:
            bin_conf = probs[mask].mean()
            bin_acc = y[mask].mean()
            bin_weight = mask.sum() / len(y)
            ece += bin_weight * abs(bin_conf - bin_acc)
            mce = max(mce, abs(bin_conf - bin_acc))

    # Brier score
    brier = np.mean((probs - y) ** 2)

    # AUC
    from sklearn.metrics import roc_auc_score
    try:
        auc = roc_auc_score(y, probs)
    except ValueError:
        auc = float("nan")

    # Log loss
    eps = 1e-15
    probs_clipped = np.clip(probs, eps, 1 - eps)
    logloss = -np.mean(y * np.log(probs_clipped) + (1 - y) * np.log(1 - probs_clipped))

    return {
        "n_samples": int(len(y)),
        "positive_rate": float(y.mean()),
        "ece": float(ece),
        "mce": float(mce),
        "brier": float(brier),
        "auc": float(auc),
        "logloss": float(logloss),
    }