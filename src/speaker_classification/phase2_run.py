"""Phase-two production output and, when explicitly requested, labeled evaluation."""

import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .assignment_calibration import AssignmentCalibrator
from .audio import manifest
from .benchmark import load_vectors, save_json
from .diagnostics import speaker_jackknife
from .evaluation import clustering_metrics
from .phase2 import MODELS, groups, normalized, refine
from .phase2_study import OUT, align


def checkpoint_status(sources: dict, audio: pd.DataFrame) -> pd.DataFrame:
    from hashlib import file_digest

    from .models import SPECS, WEIGHTS
    from .wespeaker_torch import CHECKPOINT

    old = pd.read_csv("reports/extraction_status.csv").set_index("model")
    full_path = OUT / "extraction_status.csv"
    full = pd.read_csv(full_path).set_index("model") if full_path.exists() else pd.DataFrame()
    native = pd.read_csv("reports/descriptive_extraction.csv").set_index("model")
    out = []
    eligible = set(audio.loc[audio.exclusion_reason.eq(""), "audio_id"])
    for name in MODELS:
        saved = old.loc[name].to_dict()
        path = CHECKPOINT if name == "wespeaker" else WEIGHTS[name]
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        status = (
            native.loc[name]
            if name == "wespeaker"
            else full.loc[name]
            if name in full.index
            else None
        )
        index = sources[name]
        matrix = np.asarray(list(index.values()))
        row = dict(
            model=name,
            revision=SPECS[name][1],
            checkpoint=str(path),
            sha256=digest,
            dimension=len(matrix[0]),
            real_inference_sample_count=saved["count"],
            full_available=len(set(index) & eligible),
            full_missing=len(eligible - set(index)),
            finite=bool(np.isfinite(matrix).all()),
            l2_max_error=float(np.max(np.abs(np.linalg.norm(matrix, axis=1) - 1))),
            phase1_seconds=saved["seconds"],
            peak_ram_mib=saved["peak_cpu_mib"],
            peak_torch_vram_mib=saved["peak_vram_mib"],
        )
        if status is not None:
            row.update(
                phase2_seconds=status["seconds"],
                phase2_peak_ram_mib=status["peak_cpu_mib"],
                phase2_peak_torch_vram_mib=status["peak_vram_mib"],
                checksum_matches=digest == status["sha256"],
            )
        out.append(row)
    result = pd.DataFrame(out)
    assert result.finite.all() and result.l2_max_error.max() < 0.001
    return result


def sources_for_full():
    data = {}
    for model in MODELS:
        scope = "descriptive" if model == "wespeaker" else "phase2_full"
        phase1 = load_vectors(model)
        if (Path("embeddings") / scope / model / "vectors.npz").exists():
            phase1.update(load_vectors(model, scope))
        data[model] = phase1
    return data


def decisions(output: Path, label: str, log: list, identifiers: np.ndarray) -> None:
    rows = []
    for decision in log:
        entry = dict(decision)
        if "row" in entry:
            entry["recording_id"] = str(identifiers[entry.pop("row")])
        else:
            entry["recording_id"] = None
        entry.setdefault("participating_models", sorted(entry.get("model_scores", {})))
        entry.setdefault("calibrated_fusion_score", None)
        for key in ("model_scores", "model_votes", "model_margins"):
            entry[key] = json.dumps(entry.get(key, {}), sort_keys=True)
        rows.append(entry)
    fields = [
        "recording_id",
        "source_cluster",
        "target_cluster",
        "participating_models",
        "model_scores",
        "model_votes",
        "model_margins",
        "calibrated_fusion_score",
        "decision_margin",
        "decision",
        "decision_reason",
        "iteration",
    ]
    pd.DataFrame(rows, columns=fields).to_parquet(output / f"{label}_history.parquet", index=False)


def predict(
    audio: pd.DataFrame,
    sources: dict,
    settings: dict,
    calibration: dict,
    output: Path,
    *,
    history=True,
    assignment_calibrator: AssignmentCalibrator | None = None,
    assignment_calibrator_path: Path | str | None = None,
):
    """Export anonymous assignments. File paths and labels are outside refinement."""
    start = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    audio = audio.sort_values("audio_id").reset_index(drop=True)
    matrices = align(audio, sources)
    seconds = audio.speech_duration.to_numpy()
    quality = audio.quality_flags.fillna("").eq("").to_numpy()
    excluded = audio.exclusion_reason.ne("").to_numpy()
    for matrix in matrices.values():
        matrix[excluded] = np.nan
    result = refine(matrices, seconds, quality, calibration, settings, log=history)
    has_vector = np.isfinite(matrices["wespeaker"]).all(axis=1)
    result.status[~has_vector & ~excluded] = "INSUFFICIENT_SPEECH"
    result.status[audio.exclusion_reason.eq("INVALID_AUDIO").to_numpy()] = "INVALID_AUDIO"
    result.status[audio.exclusion_reason.eq("INSUFFICIENT_SPEECH").to_numpy()] = (
        "INSUFFICIENT_SPEECH"
    )
    assignments = groups(result.labels)
    cluster_ids = {key: f"SPK2_{i + 1:04d}" for i, key in enumerate(assignments)}
    sizes = {cluster_ids[key]: len(rows) for key, rows in assignments.items()}
    output_frame = audio.loc[
        :, ["audio_id", "audio_path", "duration", "speech_duration", "quality_flags"]
    ].copy()
    output_frame["label_index"] = result.labels
    output_frame["predicted_speaker_id"] = [
        cluster_ids.get(label, "UNKNOWN") for label in result.labels
    ]
    output_frame["status"] = result.status
    output_frame["candidate_id"] = [
        f"NEW_{label + 1:04d}" if label >= 0 else None for label in result.candidates
    ]
    output_frame["model_support"] = result.support
    output_frame["pair_verification_evidence"] = result.raw_evidence

    # Compute assignment probabilities if calibrator is available
    calibrator = assignment_calibrator
    if calibrator is None and assignment_calibrator_path is not None:
        calibrator = AssignmentCalibrator.load(Path(assignment_calibrator_path))

    if calibrator is not None and calibrator.fitted:
        # Build evidence dataframe for calibration
        evidence_df = pd.DataFrame({
            "evidence": output_frame["pair_verification_evidence"].fillna(0.0),
            "support": output_frame["model_support"].fillna(0).astype(int),
            "cluster_size": 0,  # Will be filled after cluster_size computation
            "speech_duration": output_frame["speech_duration"].fillna(0.0),
            "cohesion": 0.0,  # Will be filled after core_cohesion computation
        })
        # We need cluster_size and cohesion first, compute them
        core_cohesion = np.full(len(audio), np.nan)
        for indices in assignments.values():
            vector = matrices["wespeaker"][indices]
            core_cohesion[indices] = vector @ normalized(vector.mean(axis=0))
        output_frame["cluster_cohesion_cosine"] = core_cohesion
        output_frame["cluster_size"] = (
            output_frame.predicted_speaker_id.map(sizes).fillna(0).astype(int)
        )
        # Now update evidence_df with actual values
        evidence_df["cluster_size"] = output_frame["cluster_size"]
        evidence_df["cohesion"] = output_frame["cluster_cohesion_cosine"]
        # Predict probabilities
        probs = calibrator.predict_proba(evidence_df)
        output_frame["assignment_probability"] = probs
    else:
        output_frame["assignment_probability"] = np.nan
        core_cohesion = np.full(len(audio), np.nan)
        for indices in assignments.values():
            vector = matrices["wespeaker"][indices]
            core_cohesion[indices] = vector @ normalized(vector.mean(axis=0))
        output_frame["cluster_cohesion_cosine"] = core_cohesion
        output_frame["cluster_size"] = (
            output_frame.predicted_speaker_id.map(sizes).fillna(0).astype(int)
        )
    for indices in assignments.values():
        vector = matrices["wespeaker"][indices]
        core_cohesion[indices] = vector @ normalized(vector.mean(axis=0))
    output_frame["cluster_cohesion_cosine"] = core_cohesion
    output_frame["cluster_size"] = (
        output_frame.predicted_speaker_id.map(sizes).fillna(0).astype(int)
    )
    output_frame.to_csv(output / "final_speaker_labels.csv", index=False)
    output_frame.to_parquet(output / "final_speaker_labels.parquet", index=False)
    output_frame.loc[output_frame.label_index.lt(0)].to_csv(
        output / "uncertain_samples.csv", index=False
    )
    output_frame.loc[output_frame.label_index.ge(0)].groupby("predicted_speaker_id").agg(
        recordings=("audio_id", "size"),
        median_speech_seconds=("speech_duration", "median"),
        median_cosine_cohesion=("cluster_cohesion_cosine", "median"),
        median_pair_evidence=("pair_verification_evidence", "median"),
    ).to_csv(output / "final_cluster_summary.csv")
    if history:
        identifiers = audio.audio_id.to_numpy()
        decisions(output, "merge", result.merges, identifiers)
        decisions(output, "reassignment", result.assignments, identifiers)
    stats = {
        **result.details,
        "successful_merges": sum(row["decision"] == "merge" for row in result.merges),
        "rejected_merge_proposals": sum(row["decision"] == "reject" for row in result.merges),
        "confirmed_clusters": len(assignments),
        "confirmed_singletons": int(sum(len(rows) == 1 for rows in assignments.values())),
        "discovered_confirmed_clusters": int(result.details.get("confirmed_new_clusters", 0)),
        "statuses": output_frame.status.value_counts().to_dict(),
        "seconds": time.monotonic() - start,
        "peak_process_ram_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "peak_vram_mib": 0.0,
        "models_with_vectors": {
            name: int(np.isfinite(value).all(axis=1).sum()) for name, value in matrices.items()
        },
    }
    save_json(str(output / "run_summary.json"), stats)
    return output_frame, stats


def detailed_metrics(y: np.ndarray, labels: np.ndarray):
    metrics = clustering_metrics(y, labels)
    ok = labels >= 0
    table = pd.crosstab(pd.Series(y[ok], name="speaker"), pd.Series(labels[ok], name="cluster"))
    if table.size:
        merges = pd.DataFrame(
            {
                "recordings": table.sum(axis=0),
                "speakers": table.gt(0).sum(axis=0),
                "outside_dominant_speaker": table.sum(axis=0) - table.max(axis=0),
            }
        )
        splits = pd.DataFrame(
            {
                "recordings_labeled": table.sum(axis=1),
                "assigned_clusters": table.gt(0).sum(axis=1),
                "outside_dominant_cluster": table.sum(axis=1) - table.max(axis=1),
            }
        )
    else:
        merges = pd.DataFrame(columns=["recordings", "speakers", "outside_dominant_speaker"])
        splits = pd.DataFrame(
            columns=["recordings_labeled", "assigned_clusters", "outside_dominant_cluster"]
        )
    metrics.update(
        fragmented_speakers=int(splits.assigned_clusters.gt(1).sum()),
        incorrectly_merged_recordings=int(merges.outside_dominant_speaker.sum()),
        singleton_clusters=int(merges.recordings.eq(1).sum()),
    )
    return metrics, merges, splits


def evaluate_full(predictions: pd.DataFrame, output: Path):
    truth = pd.read_parquet("metadata/ground_truth.parquet")[["audio_id", "speaker"]]
    baseline = (
        pd.read_parquet("reports/descriptive_speaker_labels.parquet")
        .loc[:, ["audio_id", "status", "predicted_speaker_id"]]
        .rename(columns={"status": "baseline_status", "predicted_speaker_id": "baseline_cluster"})
    )
    rows = predictions.merge(truth, on="audio_id", validate="one_to_one").merge(
        baseline, on="audio_id", validate="one_to_one"
    )
    a0 = pd.factorize(rows.baseline_cluster)[0]
    old = rows.baseline_status.eq("ACCEPTED").to_numpy()
    a0[~old] = -1
    labels = rows.label_index.to_numpy()
    y = rows.speaker.to_numpy()
    comparison = []
    for cohort, mask in (
        ("complete", np.ones(len(rows), dtype=bool)),
        ("phase1_accepted_population", old),
    ):
        for version, value in (("baseline", a0), ("phase2", labels)):
            metrics, merges, splits = detailed_metrics(y[mask], value[mask])
            comparison.append(
                dict(version=version, cohort=cohort, recordings=int(mask.sum()), **metrics)
            )
            if version == "phase2" and cohort == "complete":
                merges.to_csv(output / "false_merges.csv")
                splits.to_csv(output / "false_splits.csv")
    for version, value in (("baseline", a0), ("phase2", labels)):
        mask = value >= 0
        metrics, _, _ = detailed_metrics(y[mask], value[mask])
        comparison.append(
            dict(version=version, cohort="own_accepted_only", recordings=int(mask.sum()), **metrics)
        )
    pd.DataFrame(comparison).to_csv(output / "baseline_vs_improved.csv", index=False)
    return comparison


def confidence_study(settings: dict, calibration: dict):
    from .phase2_study import read_panel

    p = read_panel()
    p = p.loc[p.original_split.eq("test")].reset_index(drop=True)
    sources = {name: load_vectors(name) for name in MODELS}
    data = align(p, sources)
    result = refine(
        data,
        p.speech_duration.to_numpy(),
        p.quality_flags.fillna("").eq("").to_numpy(),
        calibration,
        settings,
        log=True,
    )
    truth = p.speaker.to_numpy()
    decisions_frame = pd.DataFrame(result.assignments)
    if decisions_frame.empty:
        return
    decisions_frame = decisions_frame.sort_values("iteration").drop_duplicates("row", keep="last")
    tested_rows = decisions_frame.row.to_numpy()
    dominant = {}
    for label, rows in groups(result.labels).items():
        anchors = np.setdiff1d(rows, tested_rows)
        if len(anchors):
            dominant[label] = pd.Series(truth[anchors]).value_counts().index[0]
    decisions_frame = decisions_frame.loc[decisions_frame.target_cluster.isin(dominant)].copy()
    if decisions_frame.empty:
        return
    signal = decisions_frame.calibrated_fusion_score.to_numpy()
    targets = decisions_frame.target_cluster.to_numpy()
    selected = decisions_frame.row.to_numpy()
    correct = np.array(
        [dominant.get(label) == truth[i] for label, i in zip(targets, selected, strict=True)]
    )
    confidence = pd.DataFrame(
        {
            "evidence": signal,
            "right": correct,
            "decision": decisions_frame.decision,
            "support": decisions_frame.model_votes.map(lambda value: sum(value.values())),
        }
    )
    confidence["score_bin"] = pd.cut(
        confidence.evidence, np.linspace(0, 1, 11), include_lowest=True
    )
    reliability = (
        confidence.groupby("score_bin", observed=True)
        .agg(
            sample_count=("right", "size"),
            mean_pair_evidence=("evidence", "mean"),
            empirical_assignment_accuracy=("right", "mean"),
        )
        .reset_index()
    )
    reliability.to_csv(OUT / "assignment_reliability.csv", index=False)
    risk = []
    for threshold in np.linspace(0, 1, 21):
        keep = confidence.evidence >= threshold
        accepted = confidence.loc[keep]
        risk.append(
            dict(
                evidence_threshold=threshold,
                candidate_coverage=float(keep.mean()),
                assignment_error=float(1 - accepted.right.mean()) if len(accepted) else None,
            )
        )
    pd.DataFrame(risk).to_csv(OUT / "risk_coverage.csv", index=False)
    confidence.groupby(["support", "decision"]).right.agg(["size", "mean"]).to_csv(
        OUT / "agreement_reliability.csv"
    )
    held = json.loads((OUT / "final_test_metrics.json").read_text())
    held["confidence_interval"] = speaker_jackknife(truth, result.labels)
    held["accepted_only"] = clustering_metrics(
        truth[result.labels >= 0], result.labels[result.labels >= 0]
    )
    held["assignment_evidence_warning"] = (
        "Scores calibrate pair verification and are not probabilities of cluster assignment."
    )
    save_json(str(OUT / "final_test_metrics.json"), held)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].plot(reliability.mean_pair_evidence, reliability.empirical_assignment_accuracy, "o-")
    axes[0].set(
        xlabel="Mean pair evidence",
        ylabel="Observed assignment accuracy",
        title="Exposed regression",
    )
    frame = pd.DataFrame(risk)
    axes[1].plot(frame.candidate_coverage, frame.assignment_error, "o-")
    axes[1].set(xlabel="Candidate coverage", ylabel="Observed error", title="Risk and coverage")
    fig.savefig(OUT / "figures/confidence_diagnostics.png", dpi=160)
    plt.close(fig)


def run_full(config: Path, output=OUT, *, require_full=True):
    settings = yaml.safe_load(config.read_text())
    calibration = json.loads(Path(settings["calibration"]).read_text())
    audio = pd.read_parquet("metadata/audio_manifest.parquet")
    sources = sources_for_full()
    availability = checkpoint_status(sources, audio)
    output.mkdir(parents=True, exist_ok=True)
    availability.to_csv(output / "model_availability.csv", index=False)
    samples = int(audio.exclusion_reason.eq("").sum())
    if require_full and (availability.full_available >= samples * 0.95).sum() < 3:
        raise RuntimeError(
            "At least three full-model caches are required. See model_availability.csv."
        )
    calibrator_path = Path(settings.get("assignment_calibrator", "")) if settings.get("assignment_calibrator") else None
    predictions, stats = predict(audio, sources, settings, calibration, output, assignment_calibrator_path=calibrator_path)
    comparison = evaluate_full(predictions, output)
    if output == OUT:
        confidence_study(settings, calibration)
    print(json.dumps({"summary": stats, "comparison": comparison}, indent=2), flush=True)


def run_unlabeled(root: Path, config: Path, output: Path, device: str, *, audio=None, scope=None):
    from .pipeline import extract

    settings = yaml.safe_load(config.read_text())
    calibration = json.loads(Path(settings["calibration"]).read_text())
    phase1 = yaml.safe_load(
        Path(settings.get("extraction_config", "experiments/frozen.yaml")).read_text()
    )
    if audio is None:
        audio = manifest(root, phase1["extraction"]["minimum_seconds"])
    output.mkdir(parents=True, exist_ok=True)
    scope = scope or settings.get("embedding_scope", "phase2_production")
    extractor = {**phase1["extraction"], "output_scope": scope, "wespeaker_runtime": "torch"}
    sources = {}
    if audio.exclusion_reason.eq("").any():
        names = list(calibration["models"])
        complete = extract(audio, names, extractor, device, str(output / "extraction_status.csv"))
        if "wespeaker" not in complete:
            raise RuntimeError("Primary model could not produce embeddings")
        sources = {name: load_vectors(name, scope) for name in complete}
    else:
        from .models import SPECS

        sources = {
            name: {"ineligible-placeholder": np.zeros(SPECS[name][2])}
            for name in calibration["models"]
        }
    for name in calibration["models"]:
        if name not in sources:
            from .models import SPECS

            sources[name] = {"unavailable-placeholder": np.zeros(SPECS[name][2])}
    calibrator_path = Path(settings.get("assignment_calibrator", "")) if settings.get("assignment_calibrator") else None
    predict(audio, sources, settings, calibration, output, assignment_calibrator_path=calibrator_path)
