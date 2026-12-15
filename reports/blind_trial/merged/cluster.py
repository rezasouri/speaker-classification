"""Replay the four-model method on archived embeddings."""

from pathlib import Path

import numpy as np
import pandas as pd

from speaker_classification.blind import cluster_fused, fused_vectors, print_summary


def main():
    result = pd.read_parquet(
        "metadata/audio_manifest.parquet", columns=["audio_id", "exclusion_reason"]
    )
    ids, matrix = fused_vectors(result, Path("embeddings/phase3_full_fresh_v1"))
    labels, _, floor = cluster_fused(matrix)
    print("Similarity threshold", floor)
    result["cluster"] = result.audio_id.map(pd.Series(labels, index=ids)).fillna(-1).astype(int)
    result["status"] = np.select(
        [result.exclusion_reason.ne(""), ~result.audio_id.isin(ids), result.cluster.lt(0)],
        ["excluded", "missing_vector", "uncertain"],
        "assigned",
    )
    result.to_csv(Path(__file__).with_name("predictions.csv"), index=False)
    print_summary(labels, len(result))
    print(result.status.value_counts())


if __name__ == "__main__":
    main()
