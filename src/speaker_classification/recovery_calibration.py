"""Recovery probability calibration for short-utterance recovery decisions.

Learns a mapping from recovery-time evidence features to the probability
that a short-utterance recovery decision is correct (i.e., the recording's
true speaker matches the assigned cluster).
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.interpolate import interp1d

LOG = logging.getLogger(__name__)


@dataclass
class RecoveryCalibrator:
    """Calibrator for short-utterance recovery probabilities.

    Uses isotonic regression on a 1D evidence score by default, with an
    optional multi-feature logistic regression for richer calibration.
    """
    method: str = "isotonic"  # "isotonic" or "logistic"
    feature_names: tuple[str, ...] = (
        "recovery_min_cosine",
        "recovery_margin",
        "recovery_speech_duration",
        "model_agreement",
    )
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
            return df["recovery_min_cosine"].to_numpy(dtype=float).reshape(-1, 1)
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
                X = self.scaler.transform(X)
            return X

    def fit(self, evidence_df: pd.DataFrame, y: np.ndarray) -> "RecoveryCalibrator":
        """Fit the calibrator on labeled recovery data.

        Args:
            evidence_df: DataFrame with columns including recovery evidence features and 'correct'
            y: Binary labels (1 = recovery correct, 0 = incorrect)
        """
        if self.method == "isotonic":
            X = evidence_df["recovery_min_cosine"].to_numpy(dtype=float)
            self.isotonic_regressor = IsotonicRegression(out_of_bounds="clip")
            self.isotonic_regressor.fit(X, y)
        else:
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
        """Predict calibrated recovery probabilities.

        Returns:
            Array of probabilities in [0, 1] for each row.
        """
        if not self.fitted:
            raise RuntimeError("Calibrator not fitted. Call fit() first.")

        if self.method == "isotonic":
            X = evidence_df["recovery_min_cosine"].to_numpy(dtype=float)
            probs = self.isotonic_regressor.predict(X)
            return np.clip(probs, 0.0, 1.0)
        else:
            X = self._prepare_features(evidence_df)
            if self.scaler is not None:
                X = self.scaler.transform(X)
            probs = self.logistic_regressor.predict_proba(X)[:, 1]
            return np.clip(probs, 0.0, 1.0)

    def to_dict(self) -> dict:
        """Serialize calibrator to dictionary for JSON storage."""
        data: dict[str, Any] = {
            "method": self.method,
            "feature_names": list(self.feature_names),
            "fitted": self.fitted,
        }
        if self.method == "isotonic" and self.isotonic_regressor is not None:
            iso = self.isotonic_regressor
            data["isotonic"] = {
                "X_min": float(iso.X_min_),
                "X_max": float(iso.X_max_),
                "x": iso.f_.x.tolist(),
                "y": iso.f_.y.tolist(),
            }
        elif self.method == "logistic" and self.logistic_regressor is not None:
            data["logistic"] = {
                "coef": self.logistic_regressor.coef_.tolist(),
                "intercept": self.logistic_regressor.intercept_.tolist(),
                "classes": self.logistic_regressor.classes_.tolist(),
            }
            if self.scaler is not None:
                data["scaler"] = {
                    "mean": self.scaler.mean_.tolist(),
                    "scale": self.scaler.scale_.tolist(),
                    "var": self.scaler.var_.tolist(),
                }
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "RecoveryCalibrator":
        """Deserialize calibrator from dictionary."""
        calibrator = cls(
            method=data["method"],
            feature_names=tuple(data.get("feature_names", ("recovery_min_cosine", "recovery_margin", "recovery_speech_duration", "model_agreement"))),
            fitted=data.get("fitted", False),
        )
        if calibrator.method == "isotonic" and "isotonic" in data:
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.X_min_ = data["isotonic"]["X_min"]
            iso.X_max_ = data["isotonic"]["X_max"]
            x = np.array(data["isotonic"]["x"])
            y = np.array(data["isotonic"]["y"])
            iso.f_ = interp1d(x, y, kind="linear", bounds_error=False, fill_value=(float(y[0]), float(y[-1])))
            calibrator.isotonic_regressor = iso
        elif calibrator.method == "logistic" and "logistic" in data:
            lr = LogisticRegression()
            lr.coef_ = np.array(data["logistic"]["coef"])
            lr.intercept_ = np.array(data["logistic"]["intercept"])
            lr.classes_ = np.array(data["logistic"]["classes"])
            calibrator.logistic_regressor = lr
            if "scaler" in data:
                scaler = StandardScaler()
                scaler.mean_ = np.array(data["scaler"]["mean"])
                scaler.scale_ = np.array(data["scaler"]["scale"])
                scaler.var_ = np.array(data["scaler"]["var"])
                scaler.n_samples_seen_ = 1000
                calibrator.scaler = scaler
        return calibrator

    def save(self, path: Path) -> None:
        """Save calibrator to JSON file."""
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: Path) -> "RecoveryCalibrator":
        """Load calibrator from JSON file."""
        data = json.loads(path.read_text())
        return cls.from_dict(data)


def build_recovery_calibration_dataset(
    labels: pd.DataFrame,
    evidence: pd.DataFrame,
    truth: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Build calibration dataset from recovery decisions and ground truth.

    Args:
        labels: Phase 2 labels with audio_id, label_index, predicted_speaker_id, status
        evidence: Recovery evidence DataFrame with per-model cosine/margin columns
        truth: Ground truth with audio_id, speaker

    Returns:
        (evidence_df, y) where evidence_df has calibration features and y is binary correctness
    """
    # Only consider RECOVERED recordings
    recovered = evidence.loc[evidence.accepted].copy()
    if len(recovered) == 0:
        return pd.DataFrame(), np.array([], dtype=int)

    # Build cluster lookup: label_index -> predicted_speaker_id
    cluster_lookup = labels.loc[labels.label_index >= 0].groupby("label_index")["predicted_speaker_id"].first().to_dict()

    # Map target (cluster index) to predicted_speaker_id
    recovered["predicted_speaker_id"] = recovered["target"].map(cluster_lookup)

    # Merge with labels to get speech_duration
    recovered = recovered.merge(
        labels[["audio_id", "speech_duration"]].set_index("audio_id"),
        left_index=True, right_index=True, how="left"
    )

    # Merge with ground truth
    recovered = recovered.merge(
        truth[["audio_id", "speaker"]].set_index("audio_id"),
        left_index=True, right_index=True, how="inner"
    )

    # Determine dominant speaker per cluster from labels with ground truth
    labels_with_truth = labels.merge(
        truth[["audio_id", "speaker"]].set_index("audio_id"),
        left_on="audio_id", right_index=True, how="inner"
    )
    cluster_dominant = (
        labels_with_truth.loc[labels_with_truth.label_index >= 0]
        .groupby("predicted_speaker_id")["speaker"]
        .agg(lambda x: x.value_counts().index[0])
        .to_dict()
    )

    # Recovery is correct if assigned cluster's dominant speaker matches true speaker
    recovered["dominant_speaker"] = recovered["predicted_speaker_id"].map(cluster_dominant)
    recovered["correct"] = (recovered["speaker"] == recovered["dominant_speaker"]).astype(int)

    # Model agreement: number of models that voted for this recovery
    target_cols = [c for c in evidence.columns if c.endswith("_target")]
    recovered["model_agreement"] = recovered[target_cols].apply(
        lambda row: row.nunique() if row.notna().all() else 0, axis=1
    )

    # Compute min cosine and min margin across recovery models
    cosine_cols = [c for c in evidence.columns if c.endswith("_cosine")]
    margin_cols = [c for c in evidence.columns if c.endswith("_margin")]
    recovered["recovery_min_cosine"] = recovered[cosine_cols].min(axis=1)
    recovered["recovery_margin"] = recovered[margin_cols].min(axis=1)

    # Rename speech_duration column for clarity
    recovered["recovery_speech_duration"] = recovered["speech_duration"]

    # Build feature dataframe
    evidence_df = pd.DataFrame({
        "recovery_min_cosine": recovered["recovery_min_cosine"],
        "recovery_margin": recovered["recovery_margin"],
        "recovery_speech_duration": recovered["recovery_speech_duration"],
        "model_agreement": recovered["model_agreement"],
        "correct": recovered["correct"],
    })

    y = evidence_df["correct"].to_numpy(dtype=int)
    return evidence_df, y


def train_recovery_calibrator(
    labels: pd.DataFrame,
    evidence: pd.DataFrame,
    truth: pd.DataFrame,
    method: str = "isotonic",
) -> RecoveryCalibrator:
    """Train a recovery calibrator on archive data with ground truth.

    Args:
        labels: Phase 2 labels
        evidence: Recovery evidence
        truth: Ground truth
        method: "isotonic" or "logistic"

    Returns:
        Fitted RecoveryCalibrator
    """
    evidence_df, y = build_recovery_calibration_dataset(labels, evidence, truth)

    if len(evidence_df) == 0:
        raise ValueError("No valid calibration data after filtering")

    LOG.info(f"Training recovery calibrator on {len(evidence_df)} recovery decisions "
             f"(positive rate: {y.mean():.3f})")

    calibrator = RecoveryCalibrator(method=method)
    calibrator.fit(evidence_df, y)
    return calibrator


def evaluate_recovery_calibrator(
    calibrator: RecoveryCalibrator,
    labels: pd.DataFrame,
    evidence: pd.DataFrame,
    truth: pd.DataFrame,
) -> dict:
    """Evaluate recovery calibrator on test data."""
    evidence_df, y = build_recovery_calibration_dataset(labels, evidence, truth)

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