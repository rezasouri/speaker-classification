"""Speaker-isolated recovery evaluation and descriptive archive comparisons."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression

from speaker_classification.benchmark import load_vectors
from speaker_classification.evaluation import clustering_metrics
from speaker_classification.phase2 import refine
from speaker_classification.phase2_run import detailed_metrics, sources_for_full
from speaker_classification.phase2_study import align, calibration_fit, pair_panel, read_panel
from speaker_classification.phase3 import recovery_evidence

OUT = Path("reports/phase3")


def main():
    cfg = yaml.safe_load(Path("configs/production_phase3.yaml").read_text())
    truth = pd.read_parquet("metadata/ground_truth.parquet")[["audio_id", "speaker", "fingerprint"]]
    labels = (
        pd.read_parquet(OUT / "final_speaker_labels.parquet")
        .reset_index()
        .merge(truth, on="audio_id", validate="one_to_one")
    )
    initial = pd.read_parquet("reports/phase2/final_speaker_labels.parquet")
    short = initial.loc[initial.status.eq("INSUFFICIENT_SPEECH")].merge(truth, on="audio_id")
    fixed = set(initial.audio_id) - set(short.audio_id)
    metrics = []
    for cohort, subset in (
        ("complete", labels),
        ("phase1_accepted_population", labels[labels.audio_id.isin(fixed)]),
        ("own_accepted_only", labels[labels.label_index.ge(0)]),
    ):
        result, merges, splits = detailed_metrics(
            subset.speaker.to_numpy(), subset.label_index.to_numpy()
        )
        metrics.append(dict(version="phase3", cohort=cohort, recordings=len(subset), **result))
        if cohort == "complete":
            merges.to_csv(OUT / "false_merges.csv")
            splits.to_csv(OUT / "false_splits.csv")
    comparison = pd.concat(
        [pd.read_csv("docs/gates/phase2/verified_metrics.csv"), pd.DataFrame(metrics)]
    )
    comparison.to_csv(OUT / "baseline_vs_phase3.csv", index=False)
    ref = sources_for_full()
    models = cfg["recovery_models"]
    probes = {
        scope: {model: load_vectors(model, "phase3_" + scope) for model in models}
        for scope in ("wave", "trim")
    }
    votes = (
        initial.merge(truth, on="audio_id")
        .groupby("label_index")
        .speaker.agg(lambda x: x.mode()[0])
    )
    p = read_panel()
    vectors = align(p, ref)
    manifest = pd.read_parquet("reports/phase2/cv_splits.parquet")
    results, ablations, model_rows, errors = [], [], [], []
    for mode, probe in probes.items():
        evidence = recovery_evidence(initial, ref, probe, cfg).join(
            short.set_index("audio_id").speaker
        )
        for model in models:
            valid = evidence[f"{model}_target"].ge(0)
            correct = evidence[f"{model}_target"].map(votes).eq(evidence.speaker)
            model_rows.append(
                dict(
                    model=model,
                    preprocessing=mode,
                    scored=int(valid.sum()),
                    correct=int(correct[valid].sum()),
                    population="587 frozen rejects",
                )
            )
            if mode == "wave":
                errors.append((~correct[valid]).rename(model))
        keep = evidence.accepted
        correct = evidence.target.map(votes).eq(evidence.speaker)
        ablations.append(
            dict(mode=mode, recovered=int(keep.sum()), errors=int((keep & ~correct).sum()))
        )
    pd.DataFrame(ablations).to_csv(OUT / "ablation_results.csv", index=False)
    pd.DataFrame(model_rows).to_csv(OUT / "model_comparison.csv", index=False)
    pd.concat(errors, axis=1).astype(float).corr().to_csv(OUT / "model_error_correlation.csv")
    confidence_rows = []
    for fold, split in manifest.groupby("fold"):
        cal, val, test = [
            split.loc[split.part.eq(part)] for part in ("calibration", "validation", "outer")
        ]
        assert not (
            set(cal.speaker) & set(test.speaker)
            or set(val.speaker) & set(test.speaker)
            or set(cal.speaker) & set(val.speaker)
        )
        train = np.flatnonzero(p.audio_id.isin(cal.audio_id))
        fitted = calibration_fit(*pair_panel(p, vectors, train, 2026), list(vectors))
        selected = "wave"
        for part, sample in (("validation", val), ("outer", test)):
            indices = np.flatnonzero(p.audio_id.isin(sample.audio_id))
            population = p.iloc[indices].copy()
            base = refine(
                {k: v[indices] for k, v in vectors.items()},
                population.speech_duration.to_numpy(),
                population.quality_flags.fillna("").eq("").to_numpy(),
                fitted,
                cfg,
                log=False,
            )
            population["label_index"] = base.labels
            population["status"] = "BASE"
            rejected = short.loc[
                short.speaker.isin(sample.speaker) & ~short.fingerprint.isin(p.fingerprint)
            ].drop_duplicates("fingerprint")
            data = pd.concat([population, rejected], ignore_index=True)
            results.append(
                dict(
                    fold=fold,
                    part=part,
                    preprocessing="no_recovery",
                    selected=False,
                    recordings=len(data),
                    recovered=0,
                    **clustering_metrics(
                        data.speaker.to_numpy(), data.label_index.to_numpy(dtype=int)
                    ),
                )
            )
            candidates = {}
            for mode in probes:
                e = recovery_evidence(data, ref, probes[mode], cfg)
                labels_here = data.set_index("audio_id").label_index.copy()
                if mode == "wave":
                    modal = population.groupby("label_index").speaker.agg(lambda x: x.mode()[0])
                    scored = e.loc[e.target.ge(0)].copy()
                    correct = scored.target.map(modal).eq(
                        data.set_index("audio_id").speaker.reindex(scored.index)
                    )
                    x = scored.filter(regex="_(cosine|margin)$").fillna(-1)
                    if part == "validation":
                        calibrator = (
                            LogisticRegression().fit(x, correct) if correct.nunique() > 1 else None
                        )
                    elif calibrator is not None:
                        probability = calibrator.predict_proba(x)[:, 1]
                        confidence_rows.append(
                            pd.DataFrame(
                                dict(
                                    fold=fold,
                                    audio_id=scored.index,
                                    probability=probability,
                                    correct=correct.to_numpy(),
                                    accepted=scored.accepted.to_numpy(),
                                )
                            )
                        )
                keep = e.loc[e.accepted]
                labels_here.loc[keep.index] = keep.target
                score = clustering_metrics(data.speaker.to_numpy(), labels_here.to_numpy(dtype=int))
                candidates[mode] = score["pairwise_f1"]
                results.append(
                    dict(
                        fold=fold,
                        part=part,
                        preprocessing=mode,
                        selected=part == "outer" and mode == selected,
                        recordings=len(data),
                        recovered=len(keep),
                        **score,
                    )
                )
            if part == "validation":
                selected = max(candidates, key=candidates.get)
    if confidence_rows:
        pd.concat(confidence_rows).to_csv(OUT / "confidence_calibration.csv", index=False)
    pd.DataFrame(results).to_csv(OUT / "nested_evaluation_results.csv", index=False)
    (OUT / "final_test_metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
