"""Withhold each reference identity's clusters and measure erroneous novel-speaker acceptance."""

import argparse
from pathlib import Path

import pandas as pd
import yaml

from speaker_classification.benchmark import load_vectors
from speaker_classification.phase2_run import detailed_metrics, sources_for_full
from speaker_classification.phase3 import recovery_evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--specialist-ablation", action="store_true")
    parser.add_argument("--silero", action="store_true")
    args = parser.parse_args()

    out = Path("reports/phase3")
    cfg = yaml.safe_load(Path("configs/production_phase3.yaml").read_text())
    labels = pd.read_parquet("reports/phase2/final_speaker_labels.parquet")
    truth = pd.read_parquet("metadata/ground_truth.parquet").set_index("audio_id").speaker
    labels["speaker"] = labels.audio_id.map(truth)
    sources = sources_for_full()
    if args.specialist_ablation:
        names = cfg["recovery_models"]
        probes = {name: load_vectors(name, "phase3_wave") for name in [*names, "eres2netv2"]}
        for substituted in names:
            variant = [name if name != substituted else "eres2netv2" for name in names]
            evaluate_variant(out, labels, sources, probes, cfg, variant, substituted)
    else:
        scope = "phase3_silero" if args.silero else "phase3_wave"
        probes = {name: load_vectors(name, scope) for name in cfg["recovery_models"]}
        filename = "open_set_silero_results.csv" if args.silero else "open_set_results.csv"
        evaluate_variant(
            out, labels, sources, probes, cfg, cfg["recovery_models"], output_name=filename
        )


def evaluate_variant(
    out,
    labels,
    sources,
    probes,
    cfg,
    models,
    substituted=None,
    *,
    output_name="open_set_results.csv",
):
    cfg = dict(cfg, recovery_models=models)
    results = []
    modal = (
        labels[labels.label_index.ge(0)].groupby("label_index").speaker.agg(lambda x: x.mode()[0])
    )
    for speaker, group in labels[labels.status.eq("INSUFFICIENT_SPEECH")].groupby("speaker"):
        included = labels[
            labels.label_index.isin(modal[modal.ne(speaker)].index) & labels.speaker.ne(speaker)
        ]
        # Reference labels are used only to construct the deliberate absent-speaker condition.
        data = pd.concat([included, group], ignore_index=True)
        for floor, margin in ((0.0, 0.0), (0.2, 0.05), (0.3, 0.1)):
            e = recovery_evidence(
                data,
                sources,
                probes,
                dict(cfg, recovery_minimum_cosine=floor, recovery_minimum_margin=margin),
            )
            results.append(
                dict(
                    speaker=speaker,
                    floor=floor,
                    margin=margin,
                    queries=len(e),
                    false_acceptances=int(e.accepted.sum()),
                )
            )
    if substituted is None:
        pd.DataFrame(results).to_csv(out / output_name, index=False)
        return
    rows = []
    for (floor, margin), cases in pd.DataFrame(results).groupby(["floor", "margin"]):
        evidence = recovery_evidence(
            labels,
            sources,
            probes,
            dict(cfg, recovery_minimum_cosine=floor, recovery_minimum_margin=margin),
        )
        kept = evidence[evidence.accepted]
        predicted = labels.set_index("audio_id").label_index.copy()
        predicted.loc[kept.index] = kept.target
        metrics, _, _ = detailed_metrics(labels.speaker.to_numpy(), predicted.to_numpy())
        expected = labels.set_index("audio_id").speaker.reindex(kept.index)
        rows.append(
            dict(
                replaced=substituted,
                floor=floor,
                margin=margin,
                recovered=len(kept),
                wrong_known=int((kept.target.map(modal) != expected).sum()),
                wrong_unknown=int(cases.false_acceptances.sum()),
                **metrics,
            )
        )
    pd.DataFrame(rows).to_csv(out / f"specialist_replaces_{substituted}.csv", index=False)


if __name__ == "__main__":
    main()
