"""Read-only audio discovery, decoding and preprocessing."""

import json
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from tqdm import tqdm

FORMATS = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".opus"}


def discover(root: Path) -> list[Path]:
    if not root.is_dir():
        raise FileNotFoundError(root)
    paths = []
    for directory, subdirs, files in root.walk():
        if directory != root and ".speaker-run" in files:
            subdirs.clear()
            continue
        paths.extend(
            directory / name
            for name in files
            if Path(name).suffix.lower() in FORMATS and (directory / name).is_file()
        )
    return sorted(paths)


def decode(path: Path) -> tuple[np.ndarray, int, int]:
    try:
        samples, rate = sf.read(path, dtype="float32", always_2d=True)
    except (RuntimeError, ValueError):
        probe = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=sample_rate,channels",
                "-of",
                "csv=p=0",
                str(path),
            ],
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        rate, channels = map(int, probe.decode().strip().split(","))
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(path),
                "-map",
                "0:a:0",
                "-f",
                "f32le",
                "-",
            ],
            stderr=subprocess.DEVNULL,
            timeout=120,
        )
        samples = np.frombuffer(raw, dtype="<f4").reshape(-1, channels)
    return samples, rate, samples.shape[1]


def inspect(root: Path, path: Path, minimum: float, checkpoint: Path | None = None) -> dict:
    stat = path.stat()
    relative = path.relative_to(root)
    row = {
        "audio_id": sha256(relative.as_posix().encode()).hexdigest()[:24],
        "audio_path": str(path),
        "relative_path": str(relative),
        "format": path.suffix.lower()[1:],
        "fingerprint": None,
        "file_size": stat.st_size,
        "modified_ns": stat.st_mtime_ns,
        "duration": 0.0,
        "speech_duration": 0.0,
        "silence_ratio": 1.0,
        "clipping": 0.0,
        "sample_rate": 0,
        "channels": 0,
        "quality_flags": "",
        "exclusion_reason": "",
    }
    try:
        with path.open("rb") as stream:
            row["fingerprint"] = file_digest(stream, "sha256").hexdigest()
        if checkpoint:
            saved = checkpoint / f"{row['fingerprint']}{path.suffix.lower()}.json"
            if saved.is_file():
                try:
                    row.update(json.loads(saved.read_text()))
                    return row
                except (ValueError, OSError):
                    pass
        samples, rate, channels = decode(path)
        row.update(sample_rate=rate, channels=channels, duration=len(samples) / rate)
        if not len(samples) or not np.isfinite(samples).all():
            raise ValueError("empty or nonfinite decoded audio")
        active = energy_mask(samples.mean(axis=1), rate)
        speech = min(len(samples) / rate, active.sum() * max(1, rate // 50) / rate)
        clipping = float((np.abs(samples) >= 0.999).mean())
        row.update(
            speech_duration=float(speech),
            silence_ratio=1 - speech / row["duration"],
            clipping=clipping,
            quality_flags="clipping" if clipping > 0.001 else "",
            decode_status="OK",
        )
        if speech < minimum:
            row["exclusion_reason"] = "INSUFFICIENT_SPEECH"
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        row.update(decode_status=str(error), exclusion_reason="INVALID_AUDIO")
    if checkpoint and row.get("decode_status") == "OK":
        keys = (
            "duration",
            "speech_duration",
            "silence_ratio",
            "clipping",
            "sample_rate",
            "channels",
            "quality_flags",
            "exclusion_reason",
            "decode_status",
        )
        temporary = saved.with_suffix(f".{os.getpid()}.{row['audio_id']}.tmp")
        temporary.write_text(json.dumps({key: row[key] for key in keys}))
        temporary.replace(saved)
    return row


def energy_mask(wave: np.ndarray, rate: int) -> np.ndarray:
    frame = max(1, rate // 50)
    framed = np.pad(wave, (0, -len(wave) % frame)).reshape(-1, frame)
    rms = np.sqrt(np.mean(framed**2, axis=1))
    return rms >= max(0.001, float(np.quantile(rms, 0.95)) * 0.05)


def manifest(root: Path, minimum: float, *, progress=False, resume=False) -> pd.DataFrame:
    root = root.resolve()
    paths = discover(root)
    if not paths:
        raise ValueError(f"No supported audio under {root}")
    checkpoint = Path("cache/inspection/v1") / str(minimum) if resume else None
    if checkpoint:
        checkpoint.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as executor:
        rows = executor.map(lambda path: inspect(root, path, minimum, checkpoint), paths)
        return pd.DataFrame(
            tqdm(rows, total=len(paths), desc="Scanning audio", unit="file", disable=not progress)
        )


def transform(wave: np.ndarray, name: str, seed: int) -> np.ndarray:
    from scipy.signal import butter, fftconvolve, sosfilt

    rng = np.random.default_rng(seed)
    if name.startswith("noise_"):
        snr = float(name.split("_")[1])
        noise = rng.normal(size=len(wave)).astype(np.float32)
        scale = np.sqrt(np.mean(wave**2) / np.mean(noise**2)) * 10 ** (-snr / 20)
        return wave + noise * scale
    if name == "telephone":
        wave = np.asarray(sosfilt(butter(5, [300, 3400], "bandpass", fs=16000, output="sos"), wave))
    if name in {"telephone", "8khz"}:
        return resample_poly(resample_poly(wave, 1, 2), 2, 1)[: len(wave)]
    if name == "reverb":
        impulse = np.zeros(3201, dtype=np.float32)
        impulse[[0, 463, 1491, 3200]] = [1, 0.38, -0.23, 0.15]
        return fftconvolve(wave, impulse)[: len(wave)]
    if name == "alaw":
        # ITU G.711-style A-law companding and 8-bit quantization.
        magnitude = np.minimum(np.abs(wave), 1)
        a = 87.6
        compressed = np.where(
            magnitude < 1 / a, a * magnitude, 1 + np.log(np.maximum(a * magnitude, 1e-12))
        ) / (1 + np.log(a))
        quantized = np.round(compressed * 127) / 127 * (1 + np.log(a))
        return np.sign(wave) * np.where(quantized < 1, quantized / a, np.exp(quantized - 1) / a)
    if name == "short":
        start = max(0, (len(wave) - 32000) // 2)
        return wave[start : start + 32000]
    raise ValueError(f"Unknown augmentation {name}")


def audio_segments(path: Path, config: dict, vad=None, fingerprint: str = "0") -> list[np.ndarray]:
    samples, rate, _ = decode(path)
    wave = samples.mean(axis=1)
    if rate != 16000:
        divisor = math.gcd(rate, 16000)
        wave = resample_poly(wave, 16000 // divisor, rate // divisor)
    if vad is not None:
        spans = vad(wave)
        if not spans:
            return []
        wave = np.concatenate([wave[span["start"] : span["end"]] for span in spans])
    elif config.get("trim_silence", True):
        mask = np.repeat(energy_mask(wave, 16000), 320)[: len(wave)]
        wave = wave[mask]
    if len(wave) < config["minimum_seconds"] * 16000:
        return []
    if config.get("normalize", False):
        wave = wave / max(float(np.max(np.abs(wave))), 1e-6) * 0.9
    if augmentation := config.get("augmentation"):
        wave = transform(wave, augmentation, int(fingerprint[:12], 16))
    seconds = config["segment_seconds"]
    size = int(seconds * 16000) if seconds else len(wave)
    count = min(config["segments"], math.ceil(len(wave) / size))
    starts = np.linspace(0, max(0, len(wave) - size), count, dtype=int)
    return [wave[start : start + size].astype(np.float32, copy=False) for start in starts]
