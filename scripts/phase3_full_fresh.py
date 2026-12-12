"""Rebuild all six archives from original recordings in an isolated resumable cache."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import adjusted_rand_score

from speaker_classification.benchmark import load_vectors
from speaker_classification.phase2 import MODELS
from speaker_classification.phase2_run import predict
from speaker_classification.phase3 import recovery_evidence, write_predictions
from speaker_classification.pipeline import extract


def main():
    torch.set_num_threads(2)
    root = Path("reports/phase3")
    out = root / "full_fresh"
    out.mkdir(exist_ok=True)
    audio = pd.read_parquet("metadata/audio_manifest.parquet")
    cfg = yaml.safe_load(Path("configs/production_phase3.yaml").read_text())
    extraction = yaml.safe_load(Path(cfg["extraction_config"]).read_text())["extraction"]
    scope = "phase3_full_fresh_v1"
    settings = dict(
        extraction,
        output_scope=scope,
        cache_namespace=scope,
        cache_segments=True,
        wespeaker_runtime="torch",
    )
    complete = extract(audio, list(MODELS), settings, "cuda", str(out / "extraction_status.csv"))
    assert set(complete) == set(MODELS)
    sources = {m: load_vectors(m, scope) for m in MODELS}
    parity = {}
    for m in MODELS:
        archived = load_vectors(m, "descriptive" if m == "wespeaker" else "phase2_full")
        assert sources[m].keys() == archived.keys()
        scores = np.array([v @ archived[k] for k, v in sources[m].items()])
        parity[m] = dict(
            recordings=len(scores),
            min_cosine=float(scores.min()),
            below_0999=int((scores < 0.999).sum()),
        )
    calibration = json.loads(Path(cfg["calibration"]).read_text())
    labels, _ = predict(audio, sources, cfg, calibration, out / "initial")
    short = audio.loc[
        audio.audio_id.isin(labels.loc[labels.status.eq("INSUFFICIENT_SPEECH"), "audio_id"])
    ].assign(exclusion_reason="")
    probe_scope = scope + "_short"
    models = cfg["recovery_models"]
    complete = extract(
        short,
        models,
        dict(
            cfg["short_extraction"],
            trim_silence=False,
            cache_namespace=probe_scope,
            output_scope=probe_scope,
        ),
        "cuda",
        str(out / "short_extraction.csv"),
    )
    assert set(complete) == set(models)
    probes = {m: load_vectors(m, probe_scope) for m in models}
    final = (
        write_predictions(labels, recovery_evidence(labels, sources, probes, cfg), out)
        .set_index("audio_id")
        .sort_index()
    )
    archive = pd.read_parquet(root / "final_speaker_labels.parquet").sort_index()
    assert final.index.equals(archive.index)
    mask = archive.label_index.ge(0)
    accepted_match = bool(final.label_index.ge(0).equals(mask))
    candidates_match = bool(
        np.array_equal(pd.factorize(final.candidate_id)[0], pd.factorize(archive.candidate_id)[0])
    )
    recovered = archive.status.eq("RECOVERED")
    result = dict(
        recordings=len(final),
        models=parity,
        accepted_mask_equal=accepted_match,
        candidate_partition_equal=candidates_match,
        matching_recovered_statuses=int(final.loc[recovered, "status"].eq("RECOVERED").sum()),
        archived_recovered=int(recovered.sum()),
        matching_statuses=int(final.status.eq(archive.status).sum()),
        partition_ari=float(
            adjusted_rand_score(final.loc[mask, "label_index"], archive.loc[mask, "label_index"])
        ),
    )
    (out / "parity.json").write_text(json.dumps(result, indent=2))
    assert all(model["below_0999"] == 0 for model in parity.values())
    assert accepted_match and candidates_match
    assert result["matching_statuses"] == len(final) and result["partition_ari"] == 1


if __name__ == "__main__":
    main()
