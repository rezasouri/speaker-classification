"""Orchestration for benchmark evaluation and unlabeled production inference."""

import json
import logging
import time
from collections import Counter
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np
import pandas as pd
import yaml

from .audio import manifest
from .benchmark import (
    get_similarity,
    load_vectors,
    matrices,
    pool,
    risk_coverage,
    run_candidate,
    save_json,
    trial_scores,
)
from .clustering import confidence
from .delivery import create_run, export_audio, record_failure, write_report
from .evaluation import clustering_metrics, trials, verification_metrics
from .scalability import sparse_labels

LOG = logging.getLogger(__name__)


def extract(
    audio: pd.DataFrame, names: list[str], config: dict, device: str, status_path: str
) -> list:
    import torch

    from .models import extract_one

    status = Path(status_path)
    rows = (
        pd.read_csv(status).to_dict("records")
        if status.exists() and not config.get("work_dir")
        else []
    )
    successful = []
    for number, name in enumerate(names, 1):
        rows = [row for row in rows if row["model"] != name]
        try:
            stats = extract_one(
                audio, name, {**config, "stage": f"{number}/{len(names)} {name}"}, device
            )
            if not stats["count"]:
                raise RuntimeError("No valid vectors were extracted")
            rows.append({**stats, "status": "OK"})
            successful.append(name)
        except Exception as error:
            LOG.exception("Model %s blocked", name)
            rows.append({"model": name, "status": "BLOCKED", "error": str(error)})
        finally:
            if device == "cuda":
                torch.cuda.empty_cache()
            pd.DataFrame(rows).to_csv(status, index=False)
    return successful


def evaluate(config: dict) -> None:
    from scipy.special import expit
    from sklearn.metrics.cluster import contingency_matrix

    from .diagnostics import heldout_figures, merge_split_details, speaker_jackknife

    frozen = yaml.safe_load(Path("experiments/frozen.yaml").read_text())
    candidate, calibration = frozen["selection"], frozen["calibration"]
    models = frozen["models"]
    available = {name: load_vectors(name) for name in models}
    test = pd.read_parquet("metadata/splits/test.parquet")
    good = test.audio_id.map(
        lambda identifier: all(identifier in index for index in available.values())
    )
    kept = test.loc[good].reset_index(drop=True)
    sims = matrices(available, kept.audio_id.to_numpy())
    top = pd.read_csv("reports/benchmark_results.csv")
    comparison = top.groupby(top.model.eq("ensemble"), sort=False).head(1)
    tested = []
    for row in comparison.to_dict("records"):
        values = {
            key: row[key]
            for key in ("model", "strategy", "algorithm", "threshold", "tuning", "refine")
        }
        sim = get_similarity(sims, values, calibration)
        labels = run_candidate(sim, values, config["seed"])
        tested.append({**values, **clustering_metrics(kept.speaker.to_numpy(), labels)})
    pd.DataFrame(tested).to_csv("reports/heldout_individual_ensemble.csv", index=False)

    similarity = get_similarity(sims, candidate, calibration)
    threshold = frozen["acceptance_threshold"]
    truth = test.speaker.to_numpy()
    embedded = good.to_numpy()
    raw_labels = run_candidate(similarity, candidate, config["seed"])
    scores = confidence(similarity, raw_labels, candidate["threshold"])
    labels = np.where(np.isfinite(scores) & (scores >= threshold), raw_labels, -1)
    all_labels = np.full(len(test), -1, dtype=int)
    all_labels[embedded] = labels

    def refit(keep: np.ndarray) -> np.ndarray:
        retained = keep[embedded]
        predictions = np.full(keep.sum(), -1, dtype=int)
        if retained.any():
            subset = similarity[np.ix_(retained, retained)]
            clusters = run_candidate(subset, candidate, config["seed"])
            support = confidence(subset, clusters, candidate["threshold"])
            predictions[embedded[keep]] = np.where(
                np.isfinite(support) & (support >= threshold), clusters, -1
            )
        return predictions

    accepted = all_labels >= 0
    metrics = clustering_metrics(test.speaker.to_numpy(), all_labels)
    save_json(
        "reports/final_test_metrics.json",
        {
            "selection": candidate,
            "all": metrics,
            "accepted_only": clustering_metrics(
                test.speaker.to_numpy()[accepted], all_labels[accepted]
            ),
            "confidence_intervals": speaker_jackknife(
                truth, all_labels, refit=refit, max_groups=20, seed=config["seed"]
            ),
            "test_recordings": len(test),
            "embedding_failures": int((~good).sum()),
            "test_speakers_with_embeddings": int(kept.speaker.nunique()),
        },
    )
    all_raw_labels = np.full(len(test), -1, dtype=int)
    all_raw_labels[embedded] = raw_labels
    all_scores = np.full(len(test), np.nan)
    all_scores[embedded] = scores
    risk = risk_coverage(all_raw_labels, all_scores, truth, operating_threshold=threshold)
    test = test.assign(predicted_cluster=all_labels, confidence=np.nan)
    test.loc[good, "confidence"] = scores
    test.to_parquet("reports/test_assignments.parquet", index=False)
    effective = labels.copy()
    effective[labels < 0] = -1 - np.arange((labels < 0).sum())
    pd.DataFrame(contingency_matrix(kept.speaker, effective)).to_csv(
        "reports/test_contingency.csv", index=False
    )
    left, right, y = trials(kept.speaker.to_numpy(), config["seed"] + 2)
    xs = trial_scores(sims, left, right)
    verification = []
    for i, name in enumerate(models):
        scale, bias = calibration["logistics"][name]
        verification.append(
            dict(model=name, **verification_metrics(y, xs[:, i], expit(scale * xs[:, i] + bias)))
        )
    pd.DataFrame(verification).to_csv("reports/verification_test.csv", index=False)
    sparse_pred, sparse_scores, _, _ = sparse_labels(
        available, kept.audio_id.to_numpy(), frozen, config
    )
    sparse_pred[sparse_scores < frozen["acceptance_threshold"]] = -1
    sparse_all = np.full(len(test), -1, dtype=int)
    sparse_all[good] = sparse_pred
    save_json(
        "reports/sparse_test_metrics.json", clustering_metrics(test.speaker.to_numpy(), sparse_all)
    )
    diagnostics_dir = Path(mkdtemp(prefix="heldout-", dir="reports"))
    LOG.info("Held-out diagnostics directory: %s", diagnostics_dir)
    risk.to_csv(diagnostics_dir / "test_risk_coverage.csv", index=False)
    merge_split_details(truth, all_labels, location=diagnostics_dir)
    distances = np.maximum(0, 1 - similarity)
    np.fill_diagonal(distances, 0)
    heldout_figures(
        truth,
        all_labels,
        distances,
        config["seed"],
        risk=risk,
        location=diagnostics_dir,
        embedding_truth=kept.speaker.to_numpy(),
        precomputed=True,
    )
    unknown_counts(config, frozen, available, kept)


def unknown_counts(config: dict, frozen: dict, vectors: dict, heldout: pd.DataFrame) -> None:
    rng = np.random.default_rng(config["seed"] + 3)
    records = []
    for scope, rows in (("heldout", heldout), ("descriptive", pool())):
        groups = rows.groupby("speaker").audio_id.apply(
            lambda ids: [item for item in ids if all(item in index for index in vectors.values())]
        )
        identities = [key for key, value in groups.items() if value]
        for count in (2, 3, 5, 10, 15, 20):
            if count > len(identities):
                continue
            for repetition, balance in product(range(3), ("balanced", "imbalanced", "singleton")):
                speakers, identifiers = [], []
                for i, speaker in enumerate(rng.choice(identities, count, replace=False)):
                    size = {
                        "balanced": 30,
                        "imbalanced": 6 + i * 4,
                        "singleton": 1 if i == 0 else 24,
                    }[balance]
                    ids = rng.choice(
                        groups[speaker], min(size, len(groups[speaker])), replace=False
                    )
                    identifiers.extend(ids)
                    speakers.extend([speaker] * len(ids))
                sim = get_similarity(
                    matrices(vectors, np.asarray(identifiers)),
                    frozen["selection"],
                    frozen["calibration"],
                )
                labels = run_candidate(sim, frozen["selection"], config["seed"])
                records.append(
                    dict(
                        scope=scope,
                        repetition=repetition,
                        design=balance,
                        recordings=len(labels),
                        **clustering_metrics(np.asarray(speakers), labels),
                    )
                )
    pd.DataFrame(records).to_csv("reports/unknown_speaker_count.csv", index=False)


def production(root: Path, config: dict, device: str, *, descriptive: bool = False) -> dict:
    if descriptive:
        return _production(root, config, device, descriptive=True)
    if not root.is_dir():
        raise FileNotFoundError(root)
    run = create_run(Path(config.get("output", "reports")))
    LOG.info("Run directory: %s", run)
    try:
        with TemporaryDirectory(prefix="speaker-run-") as work:
            settings = {**config, "work_dir": Path(work), "run_dir": run}
            return _production(root, settings, device, descriptive=False)
    except Exception as error:
        record_failure(run, error)
        raise


def _production(root: Path, config: dict, device: str, *, descriptive: bool) -> dict:
    start = time.monotonic()
    run = config.get("run_dir", Path("reports"))
    blind = not descriptive and config.get("method") == "blind_merged"
    if blind:
        from .blind import MODELS, cluster_fused, fused_vectors, print_summary

        model = config.get("embedding_model", "all")
        if model != "all" and model not in MODELS:
            raise ValueError(f"Unknown embedding model: {model}")
        requested = list(MODELS) if model == "all" else [model]
        LOG.info("Clustering with %s", ", ".join(requested))
    else:
        frozen = yaml.safe_load(Path(config["frozen"]).read_text())
        candidate = frozen["selection"]
        requested = frozen["models"] if candidate["model"] == "ensemble" else [candidate["model"]]
    audio = (
        pd.read_parquet("metadata/audio_manifest.parquet")
        if descriptive
        else manifest(
            root,
            config["minimum_seconds"],
            progress=config.get("progress", False),
            resume=config.get("resume", False),
        )
    )
    scope = "descriptive"
    if blind:
        merged = {**config, "wespeaker_runtime": "torch"}
    else:
        merged = {**config, **frozen["extraction"], "output_scope": scope}
    if not descriptive:
        merged.update(
            {key: config[key] for key in ("auto_batch", "batch_size", "progress") if key in config}
        )
        scope = str(
            (config["work_dir"] if config.get("no_cache") else Path("embeddings").resolve())
            / run.name
        )
        merged["output_scope"] = scope
        if len(requested) > 1:
            merged["cache_segments"] = True
            if not config.get("resume"):
                merged["segment_dir"] = config["work_dir"] / "segments"
    status_file = str(
        run / ("descriptive_extraction.csv" if descriptive else "production_extraction.csv")
    )
    vectors = {}
    extracted = []
    if audio.exclusion_reason.eq("").any():
        completed = extract(audio, requested, merged, device, status_file)
        if set(completed) != set(requested):
            missing = ", ".join(sorted(set(requested) - set(completed)))
            raise RuntimeError(f"Model extraction failed for {missing}. See {status_file}")
        extracted = completed
    if blind:
        identifiers, matrix = (
            fused_vectors(audio, Path("embeddings") / scope, names=requested)
            if extracted
            else (np.array([], dtype=str), np.empty((0, 0)))
        )
        labels, scores, floor = cluster_fused(
            matrix, config["seed"], single_model=len(requested) == 1
        )
        algorithm = "blind_merged"
        print_summary(labels, len(audio))
    else:
        vectors = {name: load_vectors(name, scope) for name in extracted}
        identifiers = np.asarray(
            sorted(set.intersection(*(set(index) for index in vectors.values())))
            if vectors
            else [],
            dtype=str,
        )
        agreement = np.zeros(len(identifiers), dtype=int)
        if len(identifiers) > config["dense_limit"]:
            labels, scores, agreement, algorithm = sparse_labels(
                vectors, identifiers, frozen, config
            )
        elif len(identifiers):
            sims = matrices(vectors, identifiers)
            sim = get_similarity(sims, candidate, frozen["calibration"])
            labels = run_candidate(sim, candidate, config["seed"])
            scores = confidence(sim, labels, candidate["threshold"])
            algorithm = candidate["algorithm"]
            for label in np.unique(labels[labels >= 0]):
                members = np.flatnonzero(labels == label)
                if len(members) < 2:
                    continue
                for name, matrix in sims.items():
                    sub = matrix[np.ix_(members, members)].copy()
                    np.fill_diagonal(sub, -np.inf)
                    agreement[members] += (
                        sub.max(axis=1) >= frozen["calibration"]["thresholds"][name]
                    )
        else:
            labels, scores, algorithm = np.array([], dtype=int), np.array([]), "empty"
    output = audio[
        ["audio_id", "audio_path", "duration", "speech_duration", "quality_flags"]
    ].copy()
    output["status"] = audio.exclusion_reason.replace("", "OUTLIER")
    failures = {
        name: json.loads((Path("embeddings") / scope / name / "failures.json").read_text())
        for name in extracted
    }
    insufficient = {
        identifier
        for failure in failures.values()
        for identifier, reason in failure.items()
        if reason == "INSUFFICIENT_SPEECH"
    }
    output.loc[output.audio_id.isin(insufficient), "status"] = "INSUFFICIENT_SPEECH"
    if blind:
        output.loc[output.status.eq("OUTLIER"), "status"] = "MISSING_VECTOR"
    output["predicted_speaker_id"] = "UNKNOWN"
    output["confidence_score"] = np.nan
    output["confidence_type"] = "unavailable"
    output["model_agreement"] = "0/" + str(len(requested))
    output["supporting_models"] = 0
    output["cluster_size"] = 0
    numeric = {}
    if blind:
        labels = np.where(labels < 0, -2, labels)
    elif len(identifiers):
        labels = np.where(
            scores >= config.get("acceptance_threshold", frozen["acceptance_threshold"]), labels, -2
        )
    if len(identifiers):
        offsets = {key: i for i, key in enumerate(identifiers)}
        ordered = dict.fromkeys(labels[labels >= 0])
        cluster_ids = {label: f"SPK_{i + 1:04d}" for i, label in enumerate(ordered)}
        numeric = {key: int(labels[i]) for key, i in offsets.items()}
        sizes = Counter(labels[labels >= 0])
        for row in output.index[output.audio_id.isin(offsets)]:
            i = offsets[output.at[row, "audio_id"]]
            label = labels[i]
            status = "ACCEPTED" if label >= 0 else ("UNCERTAIN" if label == -2 else "OUTLIER")
            output.loc[
                row,
                [
                    "status",
                    "predicted_speaker_id",
                    "confidence_score",
                    "confidence_type",
                    "model_agreement",
                    "supporting_models",
                    "cluster_size",
                ],
            ] = [
                status,
                cluster_ids.get(label, "UNKNOWN"),
                scores[i],
                "centroid_cosine" if blind else "heuristic_cohesion_margin",
                "unavailable" if blind else f"{agreement[i]}/{len(requested)}",
                0 if blind else agreement[i],
                sizes[label],
            ]
    if blind:
        output["supporting_models"] = pd.NA
    if not descriptive:
        details = {}
        failed_ids = set()
        for name, errors in failures.items():
            for key, reason in errors.items():
                details.setdefault(key, []).append(f"{name}: {reason}")
                if reason != "INSUFFICIENT_SPEECH":
                    failed_ids.add(key)
        output.loc[output.audio_id.isin(failed_ids), "status"] = "INFERENCE_FAILED"
        output["detail"] = (
            output.audio_id.map({k: " | ".join(v) for k, v in details.items()})
            .astype("string")
            .fillna("")
        )
        invalid = output.status.eq("INVALID_AUDIO")
        if invalid.any():
            output.loc[invalid, "detail"] = audio.loc[invalid, "decode_status"]
        export_audio(output, run, config.get("progress", False))
    prefix = "descriptive_" if descriptive else ""
    output.to_csv(run / f"{prefix}speaker_labels.csv", index=False)
    output.to_parquet(run / f"{prefix}speaker_labels.parquet", index=False)
    output.loc[output.status != "ACCEPTED", :].to_csv(
        run / f"{prefix}uncertain_samples.csv", index=False
    )
    groups = output.loc[output.status == "ACCEPTED", :].groupby("predicted_speaker_id")
    group_summary = groups.agg(
        recordings=("audio_id", "size"),
        duration=("duration", "sum"),
        mean_confidence=("confidence_score", "mean"),
    )
    group_summary.to_csv(run / f"{prefix}cluster_summary.csv")
    summary = {
        "recordings": len(output),
        "algorithm": algorithm,
        "models": requested,
        "statuses": output.status.value_counts().to_dict(),
        "clusters": groups.ngroups,
        "seconds": time.monotonic() - start,
    }
    if blind:
        summary["similarity_threshold"] = floor
    if descriptive:
        truth = pd.read_parquet("metadata/ground_truth.parquet").dropna(subset=["speaker"])
        predictions = np.asarray([numeric.get(identifier, -1) for identifier in truth.audio_id])
        summary["metrics"] = clustering_metrics(truth.speaker.to_numpy(), predictions)
    if not descriptive:
        summary["output"] = str(run)
        summary["copy_errors"] = int(output.copy_error.ne("").sum())
        summary["embedding_scope"] = None if config.get("no_cache") else scope
        write_report(run, summary, group_summary)
    save_json(str(run / f"{prefix}clustering_summary.json"), summary)
    return summary


def robustness(config: dict, device: str) -> None:
    from .robustness import run

    run(config, device)


def report() -> None:
    path = Path("reports/FINAL_BENCHMARK_REPORT.md")
    audit = json.loads(Path("reports/dataset_audit.json").read_text())
    sources = pd.read_csv("reports/extraction_status.csv").fillna("")
    text = [
        "# Speaker clustering benchmark",
        "",
        (
            f"Audited {audit['files']:,} files from {audit['speakers']} labeled speakers. "
            f"{audit['decoded']:,} files decoded, totaling {audit['duration_hours']:.2f} hours."
        ),
        "",
        "## Extraction",
        "",
        "| Model | Status | Vectors | Seconds | Peak process RAM MiB | Peak Torch VRAM MiB |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in sources.to_dict("records"):
        text.append(
            f"| {row['model']} | {row['status']} | {row.get('count', '')} | "
            f"{row.get('seconds', '')} | {row.get('peak_cpu_mib', '')} | {row.get('peak_vram_mib', '')} |"
        )
        if row.get("error"):
            text.append(f"\n{row['model']} detail: {row['error']}\n")
    benchmark_path = Path("reports/benchmark_results.csv")
    if benchmark_path.exists():
        table = pd.read_csv(benchmark_path)
        verification = pd.read_csv(path.parent / "verification_results.csv").loc[
            :, ["model", "eer"]
        ]
        resources = sources.loc[:, ["model", "peak_vram_mib", "peak_cpu_mib"]]
        table.merge(verification, how="left", on="model").merge(
            resources, how="left", on="model"
        ).to_csv(path.parent / "leaderboard.csv", index=False)
        text.extend(
            [
                "",
                "## Validation ranking",
                "",
                (
                    f"{len(table)} configurations were evaluated. The ranking takes the fifth root of "
                    "precision squared times pairwise F1, B-Cubed F1 and coverage. ARI, count error "
                    "and elapsed time break ties. Ensemble selection additionally requires an increase "
                    "in pairwise F1 and a precision at least as high as the best individual model."
                ),
                "",
                "| Model | Algorithm | Strategy | Pair precision | Pair F1 | B-Cubed F1 | ARI | Estimated K |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in table.head(12).to_dict("records"):
            text.append(
                f"| {row['model']} | {row['algorithm']} | {row['strategy']} | {row['pairwise_precision']:.4f} | "
                f"{row['pairwise_f1']:.4f} | {row['bcubed_f1']:.4f} | {row['ari']:.4f} | {row['estimated_speakers']} |"
            )
    for title, filename, key in (
        ("Held-out speaker test", "final_test_metrics.json", "all"),
        ("Full original dataset, descriptive", "descriptive_clustering_summary.json", "metrics"),
    ):
        result_path = Path("reports") / filename
        if result_path.exists():
            result = json.loads(result_path.read_text())
            metrics = result[key]
            text.extend(
                [
                    "",
                    f"## {title}",
                    "",
                    (
                        f"True and estimated speaker counts were {metrics['true_speakers']} and "
                        f"{metrics['estimated_speakers']}. Pairwise precision was {metrics['pairwise_precision']:.4f}, "
                        f"recall {metrics['pairwise_recall']:.4f}, F1 {metrics['pairwise_f1']:.4f}, "
                        f"B-Cubed F1 {metrics['bcubed_f1']:.4f}, ARI {metrics['ari']:.4f} "
                        f"and coverage {metrics['coverage']:.4f}."
                    ),
                    "",
                    f"See {filename}.",
                ]
            )
    summaries = (
        ("Held-out model and ensemble comparison", "heldout_individual_ensemble.csv"),
        ("Unknown speaker counts", "unknown_speaker_count.csv"),
        ("Repeated development splits", "repeated_development.csv"),
        ("Full-scale sparse method on held-out speakers", "sparse_test_metrics.json"),
        ("Pairwise verification on held-out speakers", "verification_test.csv"),
        ("Robustness suite", "robustness_results.csv"),
        ("Synthetic scalability up to 1,000 speakers", "synthetic_scalability.csv"),
        ("Native WeSpeaker checkpoint parity", "wespeaker_torch_parity.json"),
        ("Preprocessing ablations", "preprocessing_comparison.csv"),
        ("Unlabeled production smoke run", "clustering_summary.json"),
        ("Source integrity", "source_integrity.json"),
    )
    text.extend(["", "## Evaluation artifacts", ""])
    for description, name in summaries:
        if (path.parent / name).is_file():
            text.append(f"- [{description}]({name})")
    robustness_file = path.parent / "robustness_results.csv"
    if robustness_file.exists():
        robustness = pd.read_csv(robustness_file)
        text.extend(
            [
                "",
                "## Held-out audio robustness",
                "",
                "| Condition | Candidate | Pairwise F1 | Change from clean |",
                "| --- | --- | ---: | ---: |",
            ]
        )
        for row in robustness.to_dict("records"):
            label = row["model"] if row["model"] != "ensemble" else row["strategy"]
            text.append(
                f"| {row['condition']} | {label} | {row['pairwise_f1']:.4f} | {row['pairwise_f1_delta']:+.4f} |"
            )
    text.extend(
        [
            "",
            "## Protocol and limitations",
            "",
            "- Benchmark extraction uses a seeded, deduplicated cap per speaker. Speaker-disjoint test membership is frozen by seed. The full-dataset run includes development speakers.",
            "- Exact encoded-file SHA-256 duplicates are removed from benchmark trials. A first-12-second acoustic landmark screen excludes cross-label candidates from the sampled benchmark. Excerpts or heavily transformed duplicates can evade this screen. Session IDs are unavailable.",
            "- Rejected recordings enter all-recording clustering metrics as distinct singleton predictions. They are excluded from estimated speaker count.",
            "- Dense confidence is a cohesion-versus-competitor heuristic. Large runs use sparse neighbor evidence and switch to Leiden. GPU peak values only include allocations visible to the main PyTorch process.",
            "- See the implementation status document for completed and outstanding experiments.",
            "",
        ]
    )
    path.write_text("\n".join(text))
    print(path)
