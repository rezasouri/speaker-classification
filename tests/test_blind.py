import numpy as np

from speaker_classification.blind import _compatible, _merge, _review


def group(similarities, count=10):
    views = []
    for width, cosine in zip((512, 192, 192, 256), similarities, strict=True):
        view = np.zeros((count, width))
        view[:, 0] = cosine
        view[:, 1] = np.sqrt(1 - cosine**2)
        views.append(view)
    return np.hstack(views) / 2


def test_distinct_subgroups_survive_centroid_merging():
    left = group([1] * 4)
    right = group([0.45, 0.9, 0.45, 0.45])
    matrix = np.vstack([left, right])
    assert left[0] @ right[0] > 0.5
    parts = list(_review(matrix, np.arange(20), 0.5, [0.5] * 4, 2026))
    assert len(parts) == 2
    assert len(_merge(matrix, parts, 0.5, [0.5] * 4)) == 2


def test_three_votes_and_cross_pair_distribution():
    left = group([1] * 4)
    right = group([0.8, 0.7, 0.6, 0.3])
    assert _compatible(left, right, 0.5, [0.7, 0.6, 0.55, 0.5])
    assert not _compatible(left, right, 0.5, [0.7, 0.6, 0.65, 0.5])
    outliers = np.vstack([left[:8], group([0.1] * 4, 2)])
    assert not _compatible(left, outliers, 0.5, [0.5] * 4)
