"""Reproduce the original assignments and isolate full-size graph failure modes."""

import argparse
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import yaml
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score

from speaker_classification.benchmark import load_vectors, save_json
from speaker_classification.clustering import cluster, cosine, graph_edges, leiden
from speaker_classification.evaluation import clustering_metrics
from speaker_classification.scalability import merge_communities

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=Path("reports/phase2"))
out = parser.parse_args().output
out.mkdir(parents=True, exist_ok=True)
original = pd.read_parquet("reports/descriptive_speaker_labels.parquet")
truth = pd.read_parquet("metadata/ground_truth.parquet")
joined = original.merge(truth[["audio_id", "speaker"]], on="audio_id", validate="one_to_one")
accepted = joined.status.eq("ACCEPTED").to_numpy()
labels = pd.factorize(joined.predicted_speaker_id)[0]
labels[~accepted] = -1
counts = joined.loc[accepted, "predicted_speaker_id"].value_counts()
single = joined.loc[joined.predicted_speaker_id.isin(counts[counts == 1].index)].copy()
single.to_csv(out / "singleton_analysis.csv", index=False)
baseline = {
    "complete": clustering_metrics(joined.speaker.to_numpy(), labels),
    "accepted_population": clustering_metrics(
        joined.speaker.to_numpy()[accepted], labels[accepted]
    ),
    "singletons": len(single),
    "singleton_score_counts": single.confidence_score.value_counts().to_dict(),
    "singleton_median_speech_seconds": float(single.speech_duration.median()),
    "nonsingleton_median_speech_seconds": float(
        joined.loc[accepted & joined.cluster_size.gt(1), "speech_duration"].median()
    ),
    "heldout": __import__("json").loads(Path("reports/final_test_metrics.json").read_text())["all"],
}
save_json(str(out / "verified_baseline.json"), baseline)
frozen = yaml.safe_load(Path("experiments/frozen.yaml").read_text())
floor = frozen["selection"]["threshold"]
vectors = load_vectors("wespeaker", "descriptive")
ids = np.asarray(sorted(vectors))
x = np.stack([vectors[i] for i in ids])
assert np.isfinite(x).all()
aligned = joined.set_index("audio_id").loc[ids]
rng = np.random.default_rng(2026)
order = rng.permutation(len(ids))
experiments = []
for n in (600, 1000, 2500, 5000, 10000, len(ids)):
    take = order[:n] if n < len(ids) else np.arange(n)
    data = x[take]
    y = aligned.speaker.to_numpy()[take]
    settings = [(75, floor), (150, floor), (75, floor - 0.08)] if n == len(ids) else [(75, floor)]
    for k, threshold in settings:
        start = time.monotonic()
        edges = graph_edges(data, k, threshold)
        ij = np.asarray([edge[:2] for edge in edges], dtype=int).reshape(-1, 2)
        degree = np.bincount(ij.ravel(), minlength=n)
        g = coo_matrix((np.ones(len(ij)), (ij[:, 0], ij[:, 1])), shape=(n, n)).tocsr()
        components, cc = connected_components(g, directed=False)
        graph_result = leiden(n, edges, 0.5, 2026)
        refined = merge_communities(graph_result, [data], [threshold], 1)
        experiments.append(
            {
                "recordings": n,
                "algorithm": "reciprocal_leiden",
                "neighbors": k,
                "threshold": threshold,
                "edges": len(edges),
                "isolated": int(np.sum(degree == 0)),
                "components": components,
                "largest_component": int(np.bincount(cc).max()),
                "leiden_clusters_before_merge": int(np.unique(graph_result).size),
                "seconds": time.monotonic() - start,
                **clustering_metrics(y, refined),
            }
        )
        if n == len(ids) and k == 75 and threshold == floor:
            report = dict(experiments[-1])
            report["isolated_speech_median"] = float(
                np.median(aligned.speech_duration.to_numpy()[degree == 0])
            )
            report["isolated_under_two_seconds"] = int(
                np.sum((degree == 0) & (aligned.speech_duration.to_numpy() < 2))
            )
            report["baseline_singletons_isolated"] = int(
                np.sum((degree == 0) & aligned.cluster_size.eq(1).to_numpy())
            )
            report["reproduced_partition_ari"] = float(
                adjusted_rand_score(aligned.predicted_speaker_id, refined)
            )
            exact = faiss.IndexFlatIP(data.shape[1])
            exact.add(data)
            ann = faiss.IndexHNSWFlat(data.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
            ann.hnsw.efConstruction = 80
            ann.hnsw.efSearch = 150
            ann.add(data)
            q = data[rng.choice(n, 384, replace=False)]
            e = exact.search(q, 76)[1]
            a = ann.search(q, 76)[1]
            report["ann_recall_at_75_including_self"] = float(
                np.mean([len(set(i) & set(j)) / 76 for i, j in zip(e, a, strict=True)])
            )
            save_json(str(out / "graph_diagnostics.json"), report)
    if n <= 5000:
        start = time.monotonic()
        dense = cluster(cosine(data), "spectral", floor, 1, 2026)
        experiments.append(
            {
                "recordings": n,
                "algorithm": "dense_spectral",
                "threshold": floor,
                "seconds": time.monotonic() - start,
                **clustering_metrics(y, dense),
            }
        )
    pd.DataFrame(experiments).to_csv(out / "scaling_analysis.csv", index=False)
