"""Outer evaluation of regularized short-probe fusion with simulated missing identities."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from speaker_classification.benchmark import load_vectors
from speaker_classification.phase2 import MODELS
from speaker_classification.phase2_run import sources_for_full
from speaker_classification.phase2_study import read_panel

OUT = Path("reports/phase3")


def comparisons(sample, short, reference, probes):
    # This is labeled speaker verification research with reference enrollment.
    # It isolates the verifier and does not measure unknown-K clustering performance.
    people = sorted(sample.speaker.unique())
    banks = {}
    for name in MODELS:
        centers = []
        for speaker in people:
            keys = sample.loc[sample.speaker.eq(speaker) & sample.speech_duration.ge(2), "audio_id"]
            vectors = [reference[name][key] for key in keys if key in reference[name]]
            center = np.mean(vectors, axis=0)
            centers.append(center / max(np.linalg.norm(center), 1e-8))
        banks[name] = np.stack(centers)
    frames = []
    for row in short[short.speaker.isin(people)].itertuples():
        frame = pd.DataFrame(
            dict(
                person=people,
                speaker=row.speaker,
                audio_id=row.audio_id,
                seconds=row.speech_duration,
            )
        )
        for name in MODELS:
            wave = probes[name].get(row.audio_id)
            scores = banks[name] @ wave if wave is not None else np.full(len(people), np.nan)
            frame[name] = scores
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def score_queries(frame, estimator, columns, absent):
    if absent:
        frame = frame.loc[frame.person.ne(frame.speaker)]
    frame = frame.copy()
    frame["evidence"] = estimator.decision_function(frame[columns].fillna(-2))
    rows = []
    for identifier, candidates in frame.groupby("audio_id"):
        top = candidates.nlargest(2, "evidence")
        rows.append(
            dict(
                audio_id=identifier,
                correct=top.iloc[0].person == top.iloc[0].speaker,
                score=top.evidence.iloc[0],
                margin=top.evidence.iloc[0] - top.evidence.iloc[1],
                available=top.iloc[0][list(MODELS)].notna().sum(),
            )
        )
    return pd.DataFrame(rows)


def main():
    panel = read_panel()
    short = pd.read_csv(OUT / "rejected_audio_analysis.csv")
    short = short[~short.fingerprint.isin(panel.fingerprint)].drop_duplicates("fingerprint")
    truth = pd.read_parquet("metadata/ground_truth.parquet")[["audio_id", "speaker"]]
    short = short.merge(truth, on="audio_id")
    ref = sources_for_full()
    probes = {name: load_vectors(name, "phase3_wave") for name in MODELS}
    splits = pd.read_parquet("reports/phase2/cv_splits.parquet")
    records = []
    for fold, manifest in splits[splits.fold.str.startswith("outer_")].groupby("fold"):
        cal, val, test = [
            comparisons(
                panel[panel.audio_id.isin(manifest.loc[manifest.part.eq(part), "audio_id"])],
                short,
                ref,
                probes,
            )
            for part in ("calibration", "validation", "outer")
        ]
        for variant, cols in (
            ("primary", ["wespeaker"]),
            ("six_model", list(MODELS)),
            ("short_specialist", ["eres2netv2"]),
        ):
            cols = [*cols, "seconds"]
            model = make_pipeline(
                StandardScaler(), LogisticRegression(C=0.25, class_weight="balanced")
            )
            model.fit(cal[cols].fillna(-2), cal.person.eq(cal.speaker))
            present = score_queries(val, model, cols, False)
            absent = score_queries(val, model, cols, True)
            choices = []
            for score in (0, 1.5, 3):
                for margin in (0.5, 1.5, 3):
                    keep = (
                        (present.score >= score)
                        & (present.margin >= margin)
                        & present.available.gt(0)
                    )
                    false = (
                        (absent.score >= score) & (absent.margin >= margin) & absent.available.gt(0)
                    ).sum()
                    choices.append(
                        (
                            int(false + (~present.correct & keep).sum()),
                            -int(keep.sum()),
                            score,
                            margin,
                        )
                    )
            _, _, score, margin = min(choices)
            for unknown in (False, True):
                data = score_queries(test, model, cols, unknown)
                keep = (data.score >= score) & (data.margin >= margin) & data.available.gt(0)
                records.append(
                    dict(
                        fold=fold,
                        variant=variant,
                        withheld_identity=unknown,
                        threshold=score,
                        margin=margin,
                        queries=len(data),
                        selected=int(keep.sum()),
                        incorrect=int((keep & ~data.correct).sum()),
                    )
                )
    pd.DataFrame(records).to_csv(OUT / "nested_verifier_fusion.csv", index=False)


if __name__ == "__main__":
    main()
