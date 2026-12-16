"""Run from repository root with --suite subsets, audio or libri."""

import argparse
import hashlib
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import yaml
from scipy.signal import resample_poly

from speaker_classification.audio import decode, manifest, transform
from speaker_classification.blind import MODELS, cluster_fused, fused_vectors
from speaker_classification.evaluation import clustering_metrics
from speaker_classification.pipeline import extract


def evaluate(name, rows, ids, vectors, output):
    rows = rows.sort_values("audio_id").reset_index(drop=True)
    positions = pd.Index(ids).get_indexer(rows.audio_id)
    valid = positions >= 0
    predictions = np.full(len(rows), -1)
    predictions[valid], _, threshold = cluster_fused(vectors[positions[valid]])
    path = output / f"{name}.csv"
    pd.DataFrame({"audio_id": rows.audio_id, "cluster": predictions}).to_csv(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    truth = rows.speaker.to_numpy()
    scores = clustering_metrics(truth, predictions)
    table = pd.crosstab(truth[predictions >= 0], predictions[predictions >= 0])
    result = dict(
        case=name,
        files=len(rows),
        vectors=int(valid.sum()),
        threshold=threshold,
        mixed=int((table.gt(0).sum(axis=0) > 1).sum()),
        split=int((table.gt(0).sum(axis=1) > 1).sum()),
        sha256=digest,
        **scores,
    )
    print(
        name,
        len(rows),
        scores["estimated_speakers"],
        round(scores["coverage"], 3),
        round(scores["bcubed_f1"], 3),
        flush=True,
    )
    return result


def subsets(audio, output, embeddings=Path("embeddings/blind_production")):
    ids, vectors = fused_vectors(audio, embeddings)
    pool = audio[audio.audio_id.isin(ids)].drop_duplicates("fingerprint")
    groups = sorted(
        [g.sample(frac=1, random_state=2026) for _, g in pool.groupby("speaker")],
        key=len,
        reverse=True,
    )
    cases = {
        f"speakers_{k}": pd.concat([g.head(40) for g in groups[:k]]) for k in (1, 2, 5, 10, 15, 20)
    }
    for n in (1, 2, 3, 5):
        cases[f"rare_{n}"] = pd.concat([cases["speakers_5"], groups[5].head(n)])
    cases["imbalanced"] = pd.concat([groups[0].head(1000), groups[1].head(5)])
    cases["duplicates"] = pd.concat([cases["speakers_5"], cases["speakers_5"].iloc[::3]])
    cases["tiny"] = groups[0].head(4)
    return [evaluate(name, rows, ids, vectors, output) for name, rows in cases.items()]


def variants(audio, folder):
    pool = audio[audio.speech_duration >= 2].drop_duplicates("fingerprint")
    selected = pool.groupby("speaker").sample(n=10, random_state=2026)
    metadata = []
    for i, row in enumerate(
        selected[selected.speaker.isin(selected.speaker.unique()[:5])].itertuples()
    ):
        samples, rate, _ = decode(Path(row.audio_path))
        wave = resample_poly(samples.mean(axis=1), 16000, rate)
        wave = wave[:80000]
        for case in (
            "clean",
            "noise_15",
            "noise_5",
            "telephone",
            "short_0.5",
            "short_1",
            "short_2",
            "corrupt",
        ):
            path = folder / f"{case}_{i}.wav"
            if case == "corrupt" and i < 3:
                path.write_bytes(b"invalid")
            elif case == "telephone":
                sf.write(path, transform(wave, "telephone", i)[::2], 8000, subtype="ALAW")
            else:
                x = wave
                if case.startswith("short"):
                    length = int(16000 * float(case.split("_")[1]))
                    start = (len(wave) - length) // 2
                    x = wave[start : start + length]
                elif case.startswith("noise"):
                    x = transform(wave, case, i)
                sf.write(path, x, 16000)
            metadata.append((path.name, case, row.speaker))
    return metadata


def libri(archive, folder):
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != "32fa31d27d2e1cad72775fee3f4849a9":
            raise ValueError("Invalid OpenSLR test-clean checksum")
    metadata = []
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            if not member.isfile() or not member.name.endswith(".flac"):
                continue
            key = hashlib.sha256(member.name.encode()).hexdigest()
            if int(key[:8], 16) / 2**32 >= 0.20:
                continue
            path = folder / f"{key}.flac"
            path.write_bytes(source.extractfile(member).read())
            metadata.append((path.name, "libri", Path(member.name).name.split("-")[0]))
    return metadata


def run_audio(args, audio, output):
    import torch

    torch.set_num_threads(2)
    config = yaml.safe_load(Path("configs/production.yaml").read_text())
    scope = f"stress_{output.name}"
    config.update(output_scope=scope, wespeaker_runtime="torch")
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        metadata = libri(args.archive, folder) if args.suite == "libri" else variants(audio, folder)
        rows = manifest(folder, config["minimum_seconds"])
        print(rows.exclusion_reason.value_counts(), flush=True)
        completed = extract(rows, list(MODELS), config, args.device, str(output / "extraction.csv"))
        if set(completed) != set(MODELS):
            raise RuntimeError("Incomplete extraction")
        ids, matrix = fused_vectors(rows, Path("embeddings") / scope)
        panel = rows.merge(
            pd.DataFrame(metadata, columns=["relative_path", "case", "speaker"]),
            on="relative_path",
            validate="one_to_one",
        )
        assert len(panel) == len(metadata)
        panel[["audio_id", "case", "exclusion_reason"]].to_csv(output / "inputs.csv", index=False)
        return [evaluate(case, group, ids, matrix, output) for case, group in panel.groupby("case")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["subsets", "audio", "libri"], required=True)
    parser.add_argument(
        "--archive", type=Path, default=Path("/tmp/speaker-libri-test-clean.tar.gz")
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=Path("embeddings/blind_production"),
        help="Embedding archive directory from clustering_summary.json for subsets",
    )
    args = parser.parse_args()
    base = Path("reports/blind_stress")
    base.mkdir(exist_ok=True, parents=True)
    output = Path(tempfile.mkdtemp(prefix=args.suite + "-", dir=base))
    print(output, flush=True)
    audio = None
    if args.suite != "libri":
        audio = pd.read_parquet("metadata/audio_manifest.parquet").merge(
            pd.read_parquet("metadata/ground_truth.parquet")[["audio_id", "speaker"]],
            on="audio_id",
            validate="one_to_one",
        )
    results = (
        subsets(audio, output, args.embeddings)
        if args.suite == "subsets"
        else run_audio(args, audio, output)
    )
    pd.DataFrame(results).to_csv(output / "metrics.csv", index=False)


if __name__ == "__main__":
    main()
