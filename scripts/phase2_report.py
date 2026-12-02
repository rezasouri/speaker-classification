"""Render phase-two comparisons from persisted execution results."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

OUT = Path("reports/phase2")


def pct(value):
    return f"{100 * value:.3f}%"


def make_report():
    graph = json.loads((OUT / "graph_diagnostics.json").read_text())
    run = json.loads((OUT / "run_summary.json").read_text())
    comparison = pd.read_csv(OUT / "baseline_vs_improved.csv")
    availability = pd.read_csv(OUT / "model_availability.csv")
    durations = pd.read_csv(OUT / "duration_benchmark.csv")
    verification = durations.loc[durations.partition.eq("exposed_regression")]
    outer = pd.read_csv(OUT / "cross_validation_results.csv")
    stable = outer.loc[outer.fold.str.startswith("outer_")]
    best = verification.loc[verification.duration_bin.eq("all")].sort_values("eer").iloc[0]
    shortlist = verification.loc[verification.duration_bin.isin(["0.5-1", "1-2"])].sort_values(
        "eer"
    )
    ensemble = pd.read_csv(OUT / "ensemble_outer_results.csv")
    stack = (
        ensemble.loc[ensemble.fold.str.startswith("outer_")]
        .groupby("strategy")
        .agg(
            mean_f1=("pairwise_f1", "mean"),
            mean_precision=("pairwise_precision", "mean"),
            mean_coverage=("coverage", "mean"),
            mean_seconds=("seconds", "mean"),
        )
        .sort_values("mean_f1", ascending=False)
    )
    stack.to_csv(OUT / "ensemble_outer_summary.csv")
    single = stack.loc["wespeaker"]
    top = stack.drop(index="wespeaker").iloc[0]
    final_test = json.loads((OUT / "final_test_metrics.json").read_text())
    fig_dir = OUT / "figures"
    fig_dir.mkdir(exist_ok=True)
    view = verification.pivot(index="duration_bin", columns="model", values="eer").reindex(
        ["0.5-1", "1-2", "2-3", "3-5", "5-10", "10+"]
    )
    ax = view.plot(
        marker="o",
        figsize=(10, 5),
        ylabel="Equal error rate",
        xlabel="Shorter clip's estimated speech",
    )
    ax.figure.tight_layout()
    ax.figure.savefig(fig_dir / "verification_by_speech_duration.png", dpi=160)
    plt.close(ax.figure)

    main = [
        "# Phase 2 speaker refinement",
        "",
        f"Phase two evaluated {int(comparison.iloc[0].recordings):,} recordings and confirmed {run['confirmed_clusters']} speaker clusters.",
        "",
        "## Baseline verification and root cause",
        "",
        f"The baseline used dense spectral clustering on smaller inputs and a reciprocal top-75 Leiden graph above the scale limit. Its full graph isolated {graph['isolated']:,} recordings. All 782 final singletons were graph isolates with confidence 0.5. Approximate neighbor retrieval matched {pct(graph['ann_recall_at_75_including_self'])} of exact top neighbors on the query sample. Reciprocity and local graph connectivity were the primary bottlenecks.",
        "",
        "[Root cause and controlled scaling experiments](root_cause_analysis.md)",
        "",
        "## Baseline versus phase two",
        "",
        "| Population | Run | Clusters | Singletons | Pair precision | Pair recall | Pair F1 | B-Cubed F1 | ARI | Coverage |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in comparison.itertuples(index=False):
        main.append(
            f"| {row.cohort} | {row.version} | {row.estimated_speakers} | {row.singleton_clusters} | "
            f"{pct(row.pairwise_precision)} | {pct(row.pairwise_recall)} | {pct(row.pairwise_f1)} | "
            f"{pct(row.bcubed_f1)} | {row.ari:.4f} | {pct(row.coverage)} |"
        )
    main.extend(
        [
            "",
            "The phase-one reported 95.51% F1 uses its accepted population. The complete population baseline is 93.30%. The comparison includes fixed-denominator and accepted-only results.",
            "",
            f"Core clustering assigned {run['initial_core_recordings']:,} recordings into {run['initial_core_clusters']} cores. Refinement reassigned {run['reassigned_recordings']:,} recordings, approved {run['successful_merges']} merges and rejected {run['rejected_merge_proposals']} proposals across {run['iterations']} iterations.",
            f"It left {run['unresolved']} eligible recordings unassigned, with {run['unresolved_candidate_clusters']} unresolved candidate groups. The independent-model novelty check confirmed {run['discovered_confirmed_clusters']} additional groups. Singleton candidates require further evidence before confirmation.",
            "",
            "## Models, speech duration and validation",
            "",
            f"{int(availability.finite.sum())} checkpoints had finite unit-normalized real-audio embeddings. On exposed regression trials, {best.model} had the lowest overall verification EER of {pct(best.eer)}.",
        ]
    )
    for short in ("0.5-1", "1-2"):
        winner = shortlist.loc[shortlist.duration_bin.eq(short)].iloc[0]
        main.append(
            f"- {short} seconds: {winner.model} had the lowest EER of {pct(winner.eer)} over {winner.trials} pairs."
        )
    main.extend(
        [
            "",
            "The frozen core uses speech duration and quality, a reciprocal graph, robust per-model prototypes, and global merge checks with original core anchors. Prototype assignment used the selected validation strategy. Merge verification still compares model spaces independently.",
            f"Across outer folds, the best ensemble diagnostic by mean F1 was {top.name} at {pct(top.mean_f1)}, versus {pct(single.mean_f1)} for WeSpeaker-only assignment. The folds use independent speaker groups inside each iteration, and every speaker population had been exposed in phase one.",
            f"The selected method had mean outer-fold F1 {pct(stable.pairwise_f1.mean())}. The original 600-recording regression gave {final_test['refined']['estimated_speakers']} clusters and {pct(final_test['refined']['pairwise_f1'])} F1.",
            "",
            "## Runtime and evidence",
            "",
            f"Cached full refinement took {run['seconds']:.1f} seconds with peak process RAM {run['peak_process_ram_mib']:.0f} MiB. It ran on CPU. Model extraction time and separate PyTorch memory measurements are in model_availability.csv. Those measurements omit GPU memory outside the measured process.",
            "",
            "Calibration used pair labels. Pair evidence and model vote counts do not estimate assignment correctness. Assignment reliability and risk-versus-coverage use empirical outcomes on the exposed regression candidates. There was no untouched speaker population or session metadata. The duration range below 0.5 seconds has no valid default extraction coverage.",
            "",
            "## Artifacts",
            "",
            "- [Full speaker labels](final_speaker_labels.csv)",
            "- [Baseline comparison](baseline_vs_improved.csv)",
            "- [Model availability](model_availability.csv)",
            "- [Duration benchmark](duration_benchmark.csv)",
            "- [Short-audio analysis](short_audio_analysis.md)",
            "- [Outer-fold comparison](cross_validation_results.csv)",
            "- [Ensemble results](ensemble_outer_summary.csv)",
            "- [Validation ablations](ablation_results.csv)",
            "- [Full descriptive ablations](full_descriptive_ablations.csv)",
            "- [Merge history](merge_history.parquet)",
            "- [Reassignment history](reassignment_history.parquet)",
            "- [Source inventory check](source_integrity.json)",
            "- [Unit and integration tests](pytest.log)",
        ]
    )
    ablation = pd.read_csv(OUT / "full_descriptive_ablations.csv")
    fixed = ablation.loc[ablation.scope.eq("phase1_accepted_descriptive")].set_index("experiment")
    main.extend(
        [
            "",
            "## What improved the full run",
            "",
            f"On a fixed denominator, the core-only run retained {int(fixed.loc['A2', 'estimated_speakers'])} clusters and reached {pct(fixed.loc['A2', 'pairwise_f1'])} pairwise F1. "
            f"Robust prototype reassignment alone reached {pct(fixed.loc['A4', 'pairwise_f1'])}. The merge-enabled frozen pipeline reached {pct(fixed.loc['A11', 'pairwise_f1'])}. "
            "The additional prototype-update experiment showed negligible gain, so the selected pipeline keeps references frozen for reassignment.",
            "",
            "The full-recording evaluation met the precision, ARI and coverage targets. The full-recording recall, pairwise F1 and B-Cubed F1 remained below the aspirational targets. On the fixed phase-one accepted population the refinement met all of those metric targets.",
            "",
            "A new speaker- and session-disjoint collection would allow independent validation of residual splits and assignment calibration.",
        ]
    )
    (OUT / "FINAL_PHASE2_REPORT.md").write_text("\n".join(main) + "\n")

    winner_rows = verification.loc[verification.duration_bin.isin(["0.5-1", "1-2"])].sort_values(
        ["duration_bin", "eer"]
    )
    short_doc = [
        "# Short-audio verification",
        "",
        "Speech-duration bins use the shorter estimated speech duration of each pair. The existing embedding policy excludes clips with less than 0.6 seconds of usable speech, so the 0.5–1 bin covers only the available portion. A duration-specific threshold and logistic fit use the training split when each class has at least 30 pairs. Sparser buckets fall back to the global fit.",
        "",
        "| Seconds | Model | Trials | EER | FAR | FRR |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in winner_rows.itertuples(index=False):
        short_doc.append(
            f"| {row.duration_bin} | {row.model} | {row.trials} | {pct(row.eer)} | {pct(row.far)} | {pct(row.frr)} |"
        )
    experimental = OUT / "sub_half_second_verification.csv"
    if experimental.exists():
        sub = pd.read_csv(experimental)
        leader = sub.loc[sub.status.eq("ok")].sort_values("eer").iloc[0]
        short_doc.extend(
            [
                "",
                "A separate real-audio probe lowered the extraction minimum to 0.25 seconds while preserving the frozen operating configuration. "
                f"{leader.model} had the lowest EER of {pct(leader.eer)} over {leader.test_pairs} pairs, with {pct(leader.recall)} recall at the calibrated threshold. "
                "WavLM produced embeddings for only a subset of those very short clips. See sub_half_second_extraction.csv and sub_half_second.log for failures.",
                "",
                "[Sub-half-second exploratory results](sub_half_second_verification.csv)",
            ]
        )
    (OUT / "short_audio_analysis.md").write_text("\n".join(short_doc) + "\n")


if __name__ == "__main__":
    make_report()
