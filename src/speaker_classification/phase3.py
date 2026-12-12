"""Conservative short-utterance recovery against frozen anonymous cluster centers."""

import numpy as np
import pandas as pd


def recovery_evidence(labels, references, probes, settings):
    targets = labels.loc[labels.label_index.ge(0) & labels.speech_duration.ge(2)]
    queries = labels.loc[labels.status.eq("INSUFFICIENT_SPEECH")]
    evidence = pd.DataFrame(index=pd.Index(queries.audio_id, name="audio_id"))
    names = settings["recovery_models"]
    groups = targets.groupby("label_index").audio_id.agg(list)
    for model in names:
        bank, ids = [], []
        for label, members in groups.items():
            present = [
                references[model][key] for key in members if key in references.get(model, {})
            ]
            if present:
                center = np.mean(present, axis=0)
                bank.append(center / max(np.linalg.norm(center), 1e-8))
                ids.append(label)
        centers = np.asarray(bank)
        votes = []
        for key in evidence.index:
            vector = probes.get(model, {}).get(key)
            if vector is None or len(ids) < 2:
                votes.append((-1, np.nan, np.nan))
                continue
            scores = centers @ vector
            second, first = np.argsort(scores)[-2:]
            votes.append((ids[first], scores[first], scores[first] - scores[second]))
        for field, values in zip(
            ("target", "cosine", "margin"), zip(*votes, strict=True), strict=False
        ):
            evidence[f"{model}_{field}"] = values
    if evidence.empty:
        return evidence.assign(target=pd.Series(dtype=int), accepted=pd.Series(dtype=bool))
    targets = evidence.filter(like="_target")
    evidence["target"] = targets.iloc[:, 0]
    evidence["accepted"] = (
        targets.nunique(axis=1).eq(1)
        & evidence.target.ge(0)
        & evidence.filter(like="_cosine").min(axis=1).ge(settings["recovery_minimum_cosine"])
        & evidence.filter(like="_margin").min(axis=1).ge(settings["recovery_minimum_margin"])
        & queries.set_index("audio_id").speech_duration.ge(settings["recovery_minimum_speech"])
    )
    return evidence


def write_predictions(labels, evidence, output):
    labels = labels.set_index("audio_id").copy()
    accepted = evidence.loc[evidence.accepted]
    lookup = (
        labels.loc[labels.label_index.ge(0)].groupby("label_index").predicted_speaker_id.first()
    )
    labels.loc[accepted.index, "label_index"] = accepted.target
    labels.loc[accepted.index, "predicted_speaker_id"] = accepted.target.map(lookup)
    labels.loc[accepted.index, "status"] = "RECOVERED"
    labels.loc[accepted.index, "model_support"] = len(evidence.filter(like="_target").columns)
    labels["recovery_min_cosine"] = accepted.filter(like="_cosine").min(axis=1)
    if "recovery_probability" in evidence.columns:
        labels["recovery_probability"] = evidence["recovery_probability"]
    assigned = labels.loc[labels.label_index.ge(0)]
    labels["cluster_size"] = (
        labels.label_index.map(assigned.label_index.value_counts()).fillna(0).astype(int)
    )
    labels.to_parquet(output / "final_speaker_labels.parquet")
    labels.to_csv(output / "final_speaker_labels.csv")
    labels.loc[labels.label_index.lt(0)].to_csv(output / "unresolved_samples.csv")
    labels.loc[labels.label_index.ge(0)].groupby("predicted_speaker_id").agg(
        recordings=("label_index", "size"), median_speech_seconds=("speech_duration", "median")
    ).to_csv(output / "final_cluster_summary.csv")
    evidence.to_csv(output / "recovered_audio_results.csv")
    return labels.reset_index()
