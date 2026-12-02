"""Reconcile the independent production replay, evidence registry and integrity hashes."""

import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd
import yaml
from sklearn.metrics import adjusted_rand_score

from speaker_classification.phase2_run import detailed_metrics

OUT = Path("reports/phase3")
GATE = Path("docs/gates/phase3")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    config = Path("configs/production_phase3.yaml")
    final = pd.read_parquet(OUT / "final_speaker_labels.parquet").sort_index()
    live = pd.read_parquet(OUT / "full_cli/final_speaker_labels.parquet").sort_index()
    pd.testing.assert_frame_equal(final, live)
    truth = pd.read_parquet("metadata/ground_truth.parquet").set_index("audio_id").speaker
    metrics, _, _ = detailed_metrics(truth.loc[live.index].to_numpy(), live.label_index.to_numpy())
    saved = json.loads((OUT / "final_test_metrics.json").read_text())[0]
    for key, value in metrics.items():
        assert abs(value - saved[key]) < 1e-12
    summary = dict(
        recordings=len(live),
        identical_columns=list(live.columns),
        partition_ari=adjusted_rand_score(final.label_index, live.label_index),
        confirmed=int(live[live.label_index.ge(0)].label_index.nunique()),
        candidates=int(live.candidate_id.nunique()),
        statuses=live.status.value_counts().to_dict(),
        metrics=metrics,
    )
    (OUT / "full_cli_verification.json").write_text(json.dumps(summary, indent=2))
    checkpoints = pd.read_csv(OUT / "phase3_wave.csv").set_index("model").sha256.to_dict()
    cfg = yaml.safe_load(config.read_text())
    registry = []
    cases = [
        (
            "oracle_bounds.json",
            "Determine whether preserved exclusions cap recall",
            "all 21187",
            "ceiling verified",
            "diagnostics only",
        ),
        (
            "ablation_results.csv",
            "Whole waveform preserves short-file evidence",
            "587 insufficient speech",
            "positive",
            "retain untrimmed recovery",
        ),
        (
            "model_comparison.csv",
            "Individual encoders differ on short speech",
            "587 insufficient speech",
            "mixed",
            "retain three-model verification",
        ),
        (
            "ensemble_comparison.csv",
            "More agreement and larger margins reduce risk",
            "587 insufficient speech",
            "coverage cost for six-model agreement",
            "retain conservative rule",
        ),
        (
            "open_set_results.csv",
            "A margin rejects wrong identities when truth absent",
            "587 simulated unknown probes",
            "relaxed rules produced false acceptances",
            "retain veto",
        ),
        (
            "clustering_comparison.csv",
            "Small fragments can be merged by unanimous member evidence",
            "4 fragments and 67 abstentions",
            "no whole-fragment merge",
            "reject merge change",
        ),
        (
            "graph_diagnostics.json",
            "Reciprocal graph isolates original singletons",
            "20600 embeddings",
            "reproduced",
            "retain protected core construction",
        ),
        (
            "nested_evaluation_results.csv",
            "Whole waveform wins independent inner selection",
            "four speaker-disjoint folds plus exposed regression",
            "variable outer recall",
            "qualify transfer",
        ),
        (
            "confidence_summary.json",
            "Logistic proposal confidence transfers across speakers",
            "475 outer scored proposals",
            "incomplete class support",
            "do not publish probabilities",
        ),
        (
            "robustness_results.csv",
            "Sparse core clustering handles varying populations",
            "size panels and 60 augmented clips",
            "condition dependent",
            "retain limitations",
        ),
        (
            "raw_partition_parity.json",
            "CPU and CUDA reproduce archived embeddings and partitions",
            "32 fresh recordings six models",
            "matched",
            "retain native backends",
        ),
        (
            "full_cli_verification.json",
            "Unlabeled production invocation reproduces archive reconstruction",
            "all 21187",
            "exact table equality",
            "verify full CLI",
        ),
    ]
    timing_file = OUT / "research_runtime.csv"
    timing = pd.read_csv(timing_file).set_index("stage") if timing_file.exists() else pd.DataFrame()
    stages = {
        "oracle_bounds": "oracle",
        "ablation_results": "study",
        "model_comparison": "evidence",
        "ensemble_comparison": "evidence",
        "open_set_results": "open_set",
        "clustering_comparison": "residuals",
        "nested_evaluation_results": "study",
        "confidence_summary": "evidence",
        "robustness_results": "stress",
        "nested_verifier_fusion": "fusion",
    }
    for filename, hypothesis, population, result, decision in cases:
        file = OUT / filename
        assert file.is_file()
        registry.append(
            dict(
                experiment_id=file.stem,
                hypothesis=hypothesis,
                configuration_hash=digest(config),
                git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                data_population=population,
                split_manifest="reports/phase2/cv_splits.parquet"
                if "fold" in population or "outer" in population
                else "metadata/audio_manifest.parquet",
                model_checkpoints=json.dumps(checkpoints, sort_keys=True),
                parameters=json.dumps(cfg, sort_keys=True),
                random_seed=2026,
                metrics=filename,
                runtime_seconds=float(timing.loc[stages[file.stem], "elapsed_seconds"])
                if stages.get(file.stem) in timing.index
                else None,
                peak_process_ram_mib=float(timing.loc[stages[file.stem], "peak_process_ram_mib"])
                if stages.get(file.stem) in timing.index
                else None,
                resource_usage="phase3_wave.csv, phase3_trim.csv, full_cli/initial/run_summary.json",
                result=result,
                decision=decision,
                limitations="Exposure, cohort and resource limitations in audit and final report",
            )
        )
    pd.DataFrame(registry).to_parquet(OUT / "experiment_registry.parquet", index=False)
    hashes = {
        str(p): digest(p)
        for root in (OUT, GATE)
        for p in sorted(root.rglob("*"))
        if p.is_file()
        and p.name not in {"verified_artifact_hashes.json", "full_fresh.log"}
        and (not p.is_relative_to(OUT / "full_fresh") or (OUT / "full_fresh/parity.json").is_file())
    }
    (GATE / "verified_artifact_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")


if __name__ == "__main__":
    main()
