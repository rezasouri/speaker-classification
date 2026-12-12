"""Generate retrospective six-model comparisons, risks and grouped uncertainty."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

from speaker_classification.benchmark import load_vectors
from speaker_classification.diagnostics import speaker_jackknife
from speaker_classification.phase2 import MODELS
from speaker_classification.phase2_run import sources_for_full
from speaker_classification.phase3 import recovery_evidence

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("reports/phase3")


def main():
    cfg = yaml.safe_load(Path("configs/production_phase3.yaml").read_text())
    truth = pd.read_parquet("metadata/ground_truth.parquet").set_index("audio_id").speaker
    labels = pd.read_parquet("reports/phase2/final_speaker_labels.parquet")
    modal = (
        labels.assign(speaker=labels.audio_id.map(truth))
        .groupby("label_index")
        .speaker.agg(lambda x: x.mode()[0])
    )
    refs = sources_for_full()
    models, durations, ensemble = [], [], []
    for mode in ("wave", "trim"):
        probes = {name: load_vectors(name, "phase3_" + mode) for name in MODELS}
        all_e = recovery_evidence(labels, refs, probes, dict(cfg, recovery_models=list(MODELS)))
        all_e["seconds"] = labels.set_index("audio_id").speech_duration
        errors = {}
        for name in MODELS:
            valid = all_e[name + "_target"].ge(0)
            correct = all_e[name + "_target"].map(modal).eq(truth.reindex(all_e.index))
            errors[name] = (~correct[valid]).astype(float)
            models.append(
                dict(
                    model=name,
                    preprocessing=mode,
                    scored=int(valid.sum()),
                    correct=int(correct[valid].sum()),
                    population="587 Phase 2 rejects",
                )
            )
            for duration, group in all_e.groupby(
                pd.cut(all_e.seconds, [-1, 0.25, 0.4, 0.5, 1]), observed=True
            ):
                ix = group.index[valid.loc[group.index]]
                durations.append(
                    dict(
                        model=name,
                        preprocessing=mode,
                        bin=str(duration),
                        requested=len(group),
                        scored=len(ix),
                        correct=correct.loc[ix].sum(),
                    )
                )
        if mode == "wave":
            pd.DataFrame(errors).corr().to_csv(OUT / "model_error_correlation.csv")
        for names in ([cfg["recovery_models"][0]], cfg["recovery_models"], list(MODELS)):
            targets = all_e[[n + "_target" for n in names]]
            candidate = targets.iloc[:, 0]
            right = candidate.map(modal).eq(truth.reindex(candidate.index))
            for floor, margin in ((0.0, 0.0), (0.20, 0.05), (0.3, 0.1), (0.4, 0.15)):
                accept = (
                    targets.nunique(axis=1).eq(1)
                    & candidate.ge(0)
                    & all_e[[n + "_cosine" for n in names]].min(axis=1).ge(floor)
                    & all_e[[n + "_margin" for n in names]].min(axis=1).ge(margin)
                    & all_e.seconds.ge(0.25)
                )
                ensemble.append(
                    dict(
                        preprocessing=mode,
                        models=",".join(names),
                        floor=floor,
                        margin=margin,
                        accepted=int(accept.sum()),
                        incorrect=int((accept & ~right).sum()),
                    )
                )
    pd.DataFrame(models).to_csv(OUT / "model_comparison.csv", index=False)
    pd.DataFrame(durations).to_csv(OUT / "duration_analysis.csv", index=False)
    pd.DataFrame(ensemble).to_csv(OUT / "ensemble_comparison.csv", index=False)
    final = pd.read_parquet(OUT / "final_speaker_labels.parquet")
    (OUT / "grouped_intervals.json").write_text(
        json.dumps(
            speaker_jackknife(truth.loc[final.index].to_numpy(), final.label_index.to_numpy()),
            indent=2,
        )
    )
    predictions = pd.read_csv(OUT / "confidence_calibration.csv")
    predictions = predictions[predictions.fold.str.startswith("outer_")]
    bins = predictions.groupby(
        pd.cut(predictions.probability, np.linspace(0, 1, 11), include_lowest=True), observed=True
    ).agg(n=("correct", "size"), mean_p=("probability", "mean"), accuracy=("correct", "mean"))
    out = {
        "brier": float(((predictions.probability - predictions.correct.astype(float)) ** 2).mean()),
        "ece_10": float(np.average(abs(bins.mean_p - bins.accuracy), weights=bins.n)),
        "n": len(predictions),
        "folds": sorted(predictions.fold.unique()),
    }
    (OUT / "confidence_summary.json").write_text(json.dumps(out, indent=2))
    ranked = predictions.sort_values("probability", ascending=False)
    fig, ax = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    ax[0].plot([0, 1], [0, 1], "--", color="grey")
    ax[0].scatter(bins.mean_p, bins.accuracy, s=10 + np.sqrt(bins.n) * 3)
    ax[0].set(
        xlabel="Held-out predicted correctness",
        ylabel="Observed fraction correct",
        title="Short-file primary proposals",
    )
    ax[1].plot(np.arange(1, len(ranked) + 1) / len(ranked), 1 - ranked.correct.expanding().mean())
    ax[1].set(
        xlabel="Fraction of scored proposals retained",
        ylabel="Observed error rate",
        title="Selective risk",
    )
    (OUT / "figures").mkdir(exist_ok=True)
    fig.savefig(OUT / "figures/short_proposals.png", dpi=150)
    history = [
        pd.read_parquet("reports/phase2/" + name + "_history.parquet").assign(stage=name)
        for name in ("reassignment", "merge")
    ]
    short = pd.read_csv(OUT / "recovered_audio_results.csv").rename(
        columns={"audio_id": "recording_id"}
    )
    short["decision"] = np.where(short.accepted, "recover", "abstain")
    pd.concat([*history, short.assign(stage="short_recovery")], ignore_index=True).to_parquet(
        OUT / "decision_history.parquet"
    )


if __name__ == "__main__":
    main()
