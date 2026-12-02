"""Cross-speaker acoustic landmark screening for the benchmark panel."""

import logging
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.ndimage import maximum_filter
from scipy.signal import resample_poly, stft

LOG = logging.getLogger(__name__)


def landmarks(path: str) -> list[tuple[int, int]]:
    try:
        with sf.SoundFile(path) as stream:
            rate = stream.samplerate
            wave = stream.read(frames=rate * 12, dtype="float32", always_2d=True).mean(axis=1)
    except (OSError, RuntimeError):
        return []
    if len(wave) < rate:
        return []
    wave = resample_poly(wave, 8000, rate)
    _, _, spectrum = stft(wave, fs=8000, nperseg=256, noverlap=192)
    energy = np.abs(spectrum)
    energy[:5] = 0
    peak_mask = (energy == maximum_filter(energy, size=(5, 9))) & (energy > energy.max() * 0.025)
    frequencies, times = np.nonzero(peak_mask)
    order = np.argsort(times, kind="stable")
    frequencies, times = frequencies[order], times[order]
    result = []
    for i, anchor in enumerate(times):
        begin = np.searchsorted(times, anchor + 5)
        end = min(np.searchsorted(times, anchor + 45), begin + 9)
        for j in range(begin, end):
            key = int(frequencies[i] * 65536 + frequencies[j] * 256 + times[j] - anchor)
            result.append((key, int(anchor)))
    return result


def near_duplicates(
    rows: pd.DataFrame,
    *,
    prior: Path = Path("metadata/near_duplicate_signature.txt"),
    output: Path = Path("reports/near_duplicate_candidates.csv"),
) -> pd.DataFrame:
    """Flag cross-label pairs with many matching landmarks at a common time offset."""
    fingerprint = sha256(b"landmarks-v1")
    for row in rows[["audio_id", "fingerprint", "speaker"]].itertuples(index=False, name=None):
        fingerprint.update("\0".join(row).encode())
    signature = fingerprint.hexdigest()
    if prior.exists() and output.exists() and prior.read_text() == signature:
        return pd.read_csv(output)
    identifiers = rows.audio_id.to_numpy()
    speakers = rows.speaker.to_numpy()
    occurrences = defaultdict(list)
    by_recording = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        for i, fingerprints in enumerate(executor.map(landmarks, rows.audio_path)):
            by_recording.append(fingerprints)
            for key, time in fingerprints:
                occurrences[key].append((i, time))
    matches = []
    for left, fingerprints in enumerate(by_recording):
        votes = Counter()
        for key, time_a in fingerprints:
            postings = occurrences[key]
            if 2 <= len(postings) <= 24:
                for right, time_b in postings:
                    if left < right and speakers[left] != speakers[right]:
                        votes[(right, time_b - time_a)] += 1
        strongest = {}
        for (right, _), count in votes.items():
            if count >= 18:
                strongest[right] = max(count, strongest.get(right, 0))
        for right, count in strongest.items():
            matches.append(
                {
                    "first_audio_id": identifiers[left],
                    "second_audio_id": identifiers[right],
                    "aligned_landmarks": count,
                }
            )
    table = pd.DataFrame(
        matches, columns=["first_audio_id", "second_audio_id", "aligned_landmarks"]
    )
    table.to_csv(output, index=False)
    prior.write_text(signature)
    LOG.info("Landmark scan flagged %d cross-speaker candidate pairs", len(table))
    return table
