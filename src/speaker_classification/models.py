"""Independently loaded speaker embedding adapters and resumable extraction."""

import importlib
import json
import logging
import os
import resource
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from pathlib import Path
from typing import cast
from zipfile import BadZipFile

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .audio import audio_segments

LOG = logging.getLogger(__name__)
THREED_COMMIT = "065629c313eaf1a01c65c640c46d77e61e9607b4"
SPECS = {
    "ecapa": ("speechbrain/spkrec-ecapa-voxceleb", "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286", 192),
    "campp": ("iic/speech_campplus_sv_en_voxceleb_16k", "v1.0.2", 512),
    "eres2netv2": ("iic/speech_eres2netv2_sv_zh-cn_16k-common", "v1.0.1", 192),
    "wavlm": ("microsoft/wavlm-base-plus-sv", "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e", 512),
    "titanet": (
        "nvidia/speakerverification_en_titanet_large",
        "0dc382f40121a5fbd34db10a2bb04d826c2be6a8",
        192,
    ),
    "wespeaker": (
        "Wespeaker/wespeaker-voxceleb-resnet293-LM",
        "6e6bffe5bf3d772a1f143dc6dbfea58a0799ea83",
        256,
    ),
}
WEIGHTS = {
    "ecapa": Path("models/ecapa/embedding_model.ckpt"),
    "campp": Path("models/campp/weights.pt"),
    "eres2netv2": Path("models/eres2netv2/weights.pt"),
    "wavlm": Path("models/wavlm/pytorch_model.bin"),
    "titanet": Path("models/titanet/model.nemo"),
    "wespeaker": Path("models/wespeaker293/model.onnx"),
}


def unit(array: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(array, axis=-1, keepdims=True)
    if not np.isfinite(array).all() or not np.isfinite(norms).all() or (norms <= 1e-12).any():
        raise ValueError("Nonfinite or zero-norm embedding")
    return array / norms


def adapter(
    name: str, device: str, *, runtime: str = "default", log_dir: Path = Path("reports")
) -> Callable[[torch.Tensor], torch.Tensor]:
    if name == "ecapa":
        from speechbrain.inference.speaker import EncoderClassifier

        # The local checkpoint YAML points to its original repository by default.
        location = str(WEIGHTS[name].parent.resolve())
        model = EncoderClassifier.from_hparams(
            source=location,
            savedir=location,
            overrides={"pretrained_path": location},
            run_opts={"device": device},
        )
        if model is None:
            raise RuntimeError("SpeechBrain did not load a model")
        return lambda waves: model.encode_batch(waves.to(device)).flatten(1)

    if name == "wavlm":
        from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector

        path = WEIGHTS[name].parent
        processor = Wav2Vec2FeatureExtractor.from_pretrained(path, local_files_only=True)
        model = WavLMForXVector.from_pretrained(path, local_files_only=True)
        cast(torch.nn.Module, model).to(torch.device(device))
        model.eval()

        def run_wavlm(waves: torch.Tensor) -> torch.Tensor:
            batch = processor(list(waves.numpy()), sampling_rate=16000, return_tensors="pt")
            return model(**batch.to(device)).embeddings

        return run_wavlm

    if name == "titanet":
        from .titanet import load_titanet

        return load_titanet(WEIGHTS[name], device, log_dir)

    from torchaudio.compliance.kaldi import fbank

    def features(waves: torch.Tensor) -> torch.Tensor:
        feats = torch.stack(
            [fbank(wave[None], num_mel_bins=80, sample_frequency=16000, dither=0) for wave in waves]
        )
        return feats - feats.mean(dim=1, keepdim=True)

    if name == "wespeaker" and runtime == "torch":
        from .wespeaker_torch import load

        model = load(device)
        return lambda waves: model(features(waves).to(device))[-1]

    if name == "wespeaker":
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        providers: list = ["CPUExecutionProvider"]
        if device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
            ort.preload_dlls()
            providers.insert(0, ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}))
        network = ort.InferenceSession(
            str(WEIGHTS[name]), sess_options=options, providers=providers
        )
        return lambda waves: torch.from_numpy(
            network.run(None, {network.get_inputs()[0].name: features(waves).numpy()})[-1]
        )

    repository = Path("models/3d-speaker").resolve()
    revision = subprocess.check_output(
        ["git", "-C", str(repository), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != THREED_COMMIT:
        raise ValueError(f"Unexpected 3D-Speaker source revision {revision}")
    sys.path.insert(0, str(repository))
    if name == "campp":
        backend = importlib.import_module("speakerlab.models.campplus.DTDNN")
        network = backend.CAMPPlus(feat_dim=80, embedding_size=512)
    else:
        backend = importlib.import_module("speakerlab.models.eres2net.ERes2NetV2")
        network = backend.ERes2NetV2(
            feat_dim=80, embedding_size=192, baseWidth=26, scale=2, expansion=2
        )
    network.load_state_dict(torch.load(WEIGHTS[name], map_location="cpu", weights_only=True))
    network.to(device).eval()
    return lambda waves: network(features(waves).to(device))


def kaldi_frame_prefix(length: int) -> int:
    # Default Kaldi fbank uses 25 ms windows, 10 ms hops and snip_edges=True.
    # Dropping the trailing incomplete frame groups more signals into equal batches.
    return 400 + ((length - 400) // 160) * 160 if length >= 400 else length


class BatchLimit:
    def __init__(self, size):
        self.size = size


def infer(
    model,
    waves: list[np.ndarray],
    batch_size: int,
    dimension: int,
    *,
    kaldi_batch: bool = False,
    limit: BatchLimit | None = None,
) -> list:
    limit = limit or BatchLimit(batch_size)
    outputs: list[np.ndarray | None] = [None] * len(waves)
    by_length = defaultdict(list)
    for index, wave in enumerate(waves):
        length = kaldi_frame_prefix(len(wave)) if kaldi_batch else len(wave)
        by_length[length].append(index)

    def batch(indices: list[int], length: int) -> None:
        try:
            signal = torch.from_numpy(np.stack([waves[index][:length] for index in indices]))
            with torch.inference_mode():
                embeddings = model(signal).float().cpu().numpy()
            if embeddings.shape != (len(indices), dimension):
                raise ValueError(
                    f"Unexpected embedding shape {embeddings.shape}, expected {dimension}"
                )
            for index, embedding in zip(indices, embeddings, strict=True):
                try:
                    outputs[index] = unit(embedding)
                except ValueError as error:
                    LOG.warning("%s", error)
        except torch.cuda.OutOfMemoryError:
            limit.size = max(1, min(limit.size, len(indices) // 2))
            LOG.warning("CUDA memory pressure: reducing batch limit to %d", limit.size)
            if len(indices) == 1:
                LOG.error("CUDA OOM on a single segment")
                return
            torch.cuda.empty_cache()
        except (RuntimeError, ValueError):
            if len(indices) == 1:
                LOG.exception("Segment inference failed")
                return
        else:
            return
        midpoint = len(indices) // 2
        batch(indices[:midpoint], length)
        batch(indices[midpoint:], length)

    for length, indices in by_length.items():
        offset = 0
        while offset < len(indices):
            size = min(batch_size, limit.size)
            batch(indices[offset : offset + size], length)
            offset += size
    return outputs


def extract_one(audio: pd.DataFrame, name: str, config: dict, device: str) -> dict:
    start = time.monotonic()
    spec = SPECS[name]
    runtime = config.get("wespeaker_runtime", "default") if name == "wespeaker" else "default"
    weight_path = WEIGHTS[name]
    if runtime == "torch":
        from .wespeaker_torch import CHECKPOINT

        weight_path = CHECKPOINT
    with weight_path.open("rb") as stream:
        checkpoint = file_digest(stream, "sha256").hexdigest()
    parameters = {
        key: config.get(key)
        for key in (
            "segment_seconds",
            "segments",
            "minimum_seconds",
            "trim_silence",
            "normalize",
            "vad",
            "augmentation",
        )
    }
    if "cache_namespace" in config:
        parameters["cache_namespace"] = config["cache_namespace"]
    if config.get("vad") == "silero":
        parameters["silero_callback_revision"] = 1
    if "aggregation" in config:
        parameters["aggregation"] = config["aggregation"]
    # Include VAD configuration in cache key for reproducibility
    vad_config = config.get("vad", "none")
    if vad_config == "silero":
        import silero_vad

        parameters["vad_version"] = silero_vad.__version__
        parameters["vad_onnx"] = True

    cache_key = sha256(
        json.dumps([spec, checkpoint, parameters, 4], sort_keys=True).encode()
    ).hexdigest()[:20]
    folder = Path("embeddings") / config.get("output_scope", "") / name
    storage = Path("cache") / "vectors" / cache_key
    use_cache = not config.get("no_cache")
    if use_cache:
        storage.mkdir(parents=True, exist_ok=True)
    folder.mkdir(parents=True, exist_ok=True)
    rows = audio.loc[audio.exclusion_reason == ""].sort_values("audio_path").reset_index(drop=True)
    vectors = {}
    failures = {}
    backend = None
    vad_callback: Callable | None = None
    vad_mode = config.get("vad", "none")
    if vad_mode == "silero":
        from silero_vad import get_speech_timestamps, load_silero_vad

        # Use ONNX for reproducibility and thread-safety
        speech_model = load_silero_vad(onnx=True)

        def vad(wave):
            return get_speech_timestamps(wave, speech_model, sampling_rate=16000)

        vad_callback = vad
    elif vad_mode == "energy":
        # Explicit energy-based VAD (default behavior when trim_silence=True)
        vad_callback = None

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    segment_cache = None
    if config.get("cache_segments", False):
        # Include VAD config in segment cache key
        vad_config = config.get("vad", "none")
        variant = sha256(
            json.dumps([parameters, vad_config, 2], sort_keys=True).encode()
        ).hexdigest()[:20]
        segment_cache = (
            Path(
                config.get(
                    "segment_dir", folder.parent / "segments" if not use_cache else "cache/segments"
                )
            )
            / variant
        )
        segment_cache.mkdir(parents=True, exist_ok=True)

    def prepare(row):
        try:
            path = segment_cache / f"{row.fingerprint}.npz" if segment_cache else None
            if path and path.is_file():
                try:
                    with np.load(path, allow_pickle=False) as archive:
                        segments = [archive[key] for key in archive.files]
                    return segments, "" if segments else "INSUFFICIENT_SPEECH"
                except (ValueError, EOFError, OSError, BadZipFile):
                    LOG.warning("Rebuilding unreadable segments: %s", path)

            segments = audio_segments(Path(row.audio_path), config, vad_callback, row.fingerprint)
            if path:
                temporary = path.with_suffix(f".{os.getpid()}.tmp")
                with temporary.open("wb") as stream:
                    np.savez(stream, *segments)
                temporary.replace(path)
            return segments, "" if segments else "INSUFFICIENT_SPEECH"
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            return [], f"preprocessing: {error}"

    batch_size = config["batch_size"]
    if config.get("auto_batch"):
        if device == "cuda":
            free_mib = torch.cuda.mem_get_info()[0] // 2**20
            # Reserve space for weights and CUDA workspaces before loading the adapter.
            batch_size = max(1, min(64, (free_mib - 1024) // (256 if name == "wespeaker" else 160)))
        else:
            batch_size = max(1, min(16, 2 * torch.get_num_threads()))
    limit = BatchLimit(batch_size)
    hits = 0
    block_size = min(128, max(32, batch_size * 2))
    with (
        ThreadPoolExecutor(max_workers=1 if vad_callback else 4) as executor,
        tqdm(
            total=len(rows),
            desc=config.get("stage", name),
            unit="file",
            disable=not config.get("progress"),
            mininterval=0.5,
        ) as progress,
    ):
        for start_at in range(0, len(rows), block_size):
            pending = defaultdict(list)
            for row in rows.iloc[start_at : start_at + block_size].itertuples(index=False):
                entry = storage / f"{row.fingerprint}.npy"
                if use_cache and entry.is_file():
                    try:
                        cached = np.load(entry, allow_pickle=False)
                        if (
                            cached.shape == (spec[2],)
                            and np.isfinite(cached).all()
                            and np.linalg.norm(cached) > 0
                        ):
                            vectors[row.audio_id] = cached
                            hits += 1
                            continue
                    except (OSError, ValueError, EOFError):
                        LOG.warning("Recomputing unreadable vector: %s", entry)
                pending[row.fingerprint].append(row)
            if pending:
                waves = []
                spans = {}
                inputs = (items[0] for items in pending.values())
                for fingerprint, (segments, reason) in zip(
                    pending, executor.map(prepare, inputs), strict=True
                ):
                    spans[fingerprint] = len(waves), len(waves) + len(segments), reason
                    waves.extend(segments)
                if waves and backend is None:
                    if name == "titanet" and "run_dir" in config:
                        backend = adapter(name, device, log_dir=config["run_dir"])
                    elif runtime != "default":
                        backend = adapter(name, device, runtime=runtime)
                    else:
                        backend = adapter(name, device)
                result = (
                    infer(
                        backend,
                        waves,
                        batch_size,
                        spec[2],
                        kaldi_batch=name == "wespeaker",
                        limit=limit,
                    )
                    if waves
                    else []
                )
                for fingerprint, (left, right, reason) in spans.items():
                    good = [item for item in result[left:right] if item is not None]
                    if not good:
                        for row in pending[fingerprint]:
                            failures[row.audio_id] = reason or "INFERENCE_FAILED"
                        continue
                    if config.get("aggregation") == "quality_weighted":
                        valid_waves = [
                            waves[i] for i in range(left, right) if result[i] is not None
                        ]
                        weights = [np.sqrt(np.mean(wave**2)) for wave in valid_waves]
                        weights = np.clip(weights, 0.01, 0.25)
                        vector = unit(np.average(good, axis=0, weights=weights))
                    else:
                        vector = unit(np.mean(good, axis=0))
                    if use_cache:
                        entry = storage / f"{fingerprint}.npy"
                        temporary = entry.with_name(f"{fingerprint}.{os.getpid()}.tmp")
                        with temporary.open("wb") as stream:
                            np.save(stream, vector)
                        temporary.replace(entry)
                    for row in pending[fingerprint]:
                        vectors[row.audio_id] = vector
                del waves, result
            progress.set_postfix(batch=limit.size, cached=hits, refresh=False)
            progress.update(min(block_size, len(rows) - start_at))
            if not config.get("progress") and (
                start_at % 1024 == 0 or start_at + block_size >= len(rows)
            ):
                LOG.info("%s: %d / %d vectors", name, len(vectors), len(rows))
    identifiers = sorted(vectors)
    array = (
        np.stack([vectors[key] for key in identifiers]) if identifiers else np.empty((0, spec[2]))
    )
    temporary = folder / f"vectors.{os.getpid()}.tmp"
    with temporary.open("wb") as stream:
        np.savez(stream, ids=np.asarray(identifiers, dtype=str), vectors=array)
    temporary.replace(folder / "vectors.npz")
    (folder / "failures.json").write_text(json.dumps(failures, indent=2))
    stats = {
        "model": name,
        "repository": spec[0],
        "revision": spec[1],
        "runtime": runtime,
        "dimension": spec[2],
        "sha256": checkpoint,
        "seconds": time.monotonic() - start,
        "count": len(vectors),
        "cache_hits": hits,
        "batch_limit": limit.size,
        "failures": len(failures),
        "device": device,
        "peak_cpu_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "peak_vram_mib": torch.cuda.max_memory_reserved() / 2**20 if device == "cuda" else 0,
    }
    (folder / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats
