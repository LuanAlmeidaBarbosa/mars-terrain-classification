"""A compact texture baseline. Features require only the grayscale camera frame."""

import numpy as np
from scipy.ndimage import sobel, uniform_filter
from sklearn.ensemble import ExtraTreesClassifier

SEED = 42


def features(image):
    """Return an H × W × 16 float32 array of intensity and texture features.

    The row coordinate is a weak proxy for perspective. It may also encode
    camera pose, which limits transfer to other sensors and viewing angles.
    """
    x = image.astype(np.float64)
    g = np.hypot(sobel(x, axis=0), sobel(x, axis=1))
    z = (x - x.mean()) / max(x.std(), 1.0)
    height = np.broadcast_to(np.linspace(0, 1, len(x))[:, None], x.shape)
    columns = [x, z, g, height]
    for width in (5, 15, 39):
        mean = uniform_filter(x, width)
        std = np.sqrt(np.maximum(uniform_filter(x * x, width) - mean**2, 0))
        columns.extend([mean, std, uniform_filter(g, width), (x - mean) / (std + 1)])
    return np.stack(columns, axis=-1).astype(np.float32)


def fit(x, y):
    """Fit weighted trees on an N × 16 feature matrix with one label per row."""
    count = np.bincount(y, minlength=4)
    if not count.all():
        raise ValueError("Every class needs training examples")
    weights = np.sqrt(count.max() / count)
    clf = ExtraTreesClassifier(
        n_estimators=40,
        max_depth=16,
        min_samples_leaf=12,
        max_features="sqrt",
        n_jobs=3,
        random_state=SEED,
    )
    clf.fit(x, y, sample_weight=weights[y])
    clf.n_jobs = 1  # fixed summation order for the exported scores
    return clf


def confusion(target, predicted):
    """Count valid reference–prediction pairs, with true classes in rows.

    Both grids must have the same shape. Predictions must be in [0, 3]
    wherever the target is labeled. Masked targets never affect the score.
    """
    if target.shape != predicted.shape:
        raise ValueError("Target and prediction shapes differ")
    keep = target < 4
    if not np.isin(predicted[keep], (0, 1, 2, 3)).all():
        raise ValueError("Invalid prediction for a labeled pixel")
    pairs = 4 * target[keep].astype(int) + predicted[keep]
    return np.bincount(pairs, minlength=16).reshape(4, 4)


def metrics(matrix):
    """Compute pooled scores from a nonempty, square confusion matrix.

    Classes with an empty union are omitted from mean IoU. Undefined
    per-class precision and recall are reported as zero.
    """
    if not matrix.sum():
        raise ValueError("Metrics require at least one labeled pixel")
    tp = matrix.diagonal()
    actual, predicted = matrix.sum(axis=1), matrix.sum(axis=0)
    union = actual + predicted - tp
    iou = tp / np.maximum(union, 1)
    return {
        "pixels": int(matrix.sum()),
        "accuracy": float(tp.sum() / matrix.sum()),
        "miou": float(iou[union > 0].mean()),
        "iou": iou.tolist(),
        "recall": (tp / np.maximum(actual, 1)).tolist(),
        "precision": (tp / np.maximum(predicted, 1)).tolist(),
        "confusion": matrix.tolist(),
    }
