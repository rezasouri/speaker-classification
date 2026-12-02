"""Check the official Torch checkpoint against ONNX on frozen held-out assignments."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from speaker_classification.benchmark import load_vectors, matrices, run_candidate, save_json
from speaker_classification.pipeline import extract
from speaker_classification.scalability import sparse_labels

torch.set_num_threads(2)
frozen = yaml.safe_load(Path("experiments/frozen.yaml").read_text())
candidate = frozen["selection"]
assert candidate["model"] == "wespeaker"
test = pd.read_parquet("metadata/splits/test.parquet")
audio = pd.read_parquet("metadata/audio_manifest.parquet")
audio = audio.loc[audio.audio_id.isin(test.audio_id), :]
config = {
    **frozen["extraction"],
    "output_scope": "torch_parity",
    "wespeaker_runtime": "torch",
}
assert extract(audio, ["wespeaker"], config, "cuda", "reports/wespeaker-torch-extraction.csv")
ids = test.audio_id.to_numpy()
reference = load_vectors("wespeaker")
alternative = load_vectors("wespeaker", "torch_parity")
assert set(test.audio_id) <= alternative.keys()
first = np.vstack([reference[i] for i in ids])
second = np.vstack([alternative[i] for i in ids])
cosines = np.sum(first * second, axis=1)
assert float(cosines.min()) > 0.999
org = run_candidate(matrices({"wespeaker": reference}, ids)["wespeaker"], candidate, 2026)
new = run_candidate(matrices({"wespeaker": alternative}, ids)["wespeaker"], candidate, 2026)
matches = bool(np.array_equal(org[:, None] == org[None, :], new[:, None] == new[None, :]))
assert matches
sparse_reference = sparse_labels({"wespeaker": reference}, ids, frozen, {"seed": 2026})[0]
sparse_alternative = sparse_labels({"wespeaker": alternative}, ids, frozen, {"seed": 2026})[0]
sparse_matches = bool(
    np.array_equal(
        sparse_reference[:, None] == sparse_reference[None, :],
        sparse_alternative[:, None] == sparse_alternative[None, :],
    )
)
assert sparse_matches
save_json(
    "reports/wespeaker_torch_parity.json",
    {
        "recordings": len(ids),
        "lowest_cosine": float(cosines.min()),
        "mean_cosine": float(cosines.mean()),
        "same_frozen_partition": matches,
        "same_sparse_partition": sparse_matches,
    },
)
