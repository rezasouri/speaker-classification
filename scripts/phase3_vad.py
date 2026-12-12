"""Measure corrected neural VAD on every Phase 2 insufficient-speech file."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly
from silero_vad import get_speech_timestamps, load_silero_vad

from speaker_classification.audio import decode


def main():
    torch.set_num_threads(1)
    out = Path("reports/phase3/rejected_audio_analysis.csv")
    df = pd.read_csv(out)
    vad = load_silero_vad()
    durations, short_spans = [], []
    for row in df.itertuples():
        samples, rate, _ = decode(Path(row.audio_path))
        divisor = math.gcd(rate, 16000)
        wave = torch.from_numpy(
            np.asarray(
                resample_poly(samples.mean(axis=1), 16000 // divisor, rate // divisor),
                dtype=np.float32,
            )
        )
        for minimum, dest in ((250, durations), (100, short_spans)):
            spans = get_speech_timestamps(
                wave, vad, sampling_rate=16000, min_speech_duration_ms=minimum
            )
            dest.append(sum(s["end"] - s["start"] for s in spans) / 16000)
    df["silero_seconds_default"] = durations
    df["silero_seconds_short"] = short_spans
    df.to_csv(out, index=False)


if __name__ == "__main__":
    main()
