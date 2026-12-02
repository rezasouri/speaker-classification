import numpy as np
import pandas as pd

from speaker_classification.phase3 import recovery_evidence


def test_recovery_requires_all_models_and_two_targets():
    names = ["a", "b", "c"]
    labels = pd.DataFrame(
        dict(
            audio_id=["x", "y", "q"],
            label_index=[0, 1, -1],
            speech_duration=[2, 2, 0.4],
            status=["BASE", "BASE", "INSUFFICIENT_SPEECH"],
        )
    )
    refs = {model: {"x": np.array([1.0, 0.0]), "y": np.array([0.0, 1.0])} for model in names}
    probes = {model: {"q": refs[model]["x"]} for model in names}
    cfg = dict(
        recovery_models=names,
        recovery_minimum_cosine=0.3,
        recovery_minimum_margin=0.1,
        recovery_minimum_speech=0.25,
    )
    assert recovery_evidence(labels, refs, probes, cfg).loc["q", "accepted"]
    probes["c"]["q"] = refs["c"]["y"]
    assert not recovery_evidence(labels, refs, probes, cfg).loc["q", "accepted"]
    del probes["c"]
    assert not recovery_evidence(labels, refs, probes, cfg).loc["q", "accepted"]
    assert not recovery_evidence(labels.iloc[[0, 2]], refs, probes, cfg).loc["q", "accepted"]
