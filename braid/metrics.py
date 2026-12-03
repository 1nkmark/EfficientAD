"""Image-level metrics, with tie handling and no scikit-learn dependency."""
import math
import numpy as np


def image_score(anomaly_map, fraction=.01):
    values = np.asarray(anomaly_map, dtype=np.float64).ravel()
    if not values.size or not np.isfinite(values).all() or not 0 < fraction <= 1:
        raise ValueError('Expected finite map and fraction in (0, 1]')
    count = max(1, math.ceil(len(values) * fraction))
    return float(np.partition(values, len(values) - count)[-count:].mean())


def classification_metrics(labels, scores, threshold):
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    if (labels.ndim != 1 or labels.shape != scores.shape or set(labels.tolist()) != {0, 1}
            or not np.isfinite(scores).all() or not math.isfinite(threshold)):
        raise ValueError('Metrics require both classes, equal lengths and finite scores/threshold')
    pos, neg = scores[labels == 1], scores[labels == 0]
    auc = float(((pos[:, None] > neg).sum() + .5 * (pos[:, None] == neg).sum()) / (len(pos) * len(neg)))
    order = np.argsort(-scores, kind='stable')
    sorted_scores, sorted_labels = scores[order], labels[order]
    ends = np.r_[np.where(np.diff(sorted_scores) != 0)[0], len(scores) - 1]
    true_positives = np.cumsum(sorted_labels)[ends]
    precision = true_positives / (ends + 1)
    recall = true_positives / len(pos)
    ap = float(np.sum(np.diff(np.r_[0, recall]) * precision))
    predicted = scores >= threshold
    tp = int(np.sum(predicted & (labels == 1)))
    fp = int(np.sum(predicted & (labels == 0)))
    fn, tn = len(pos) - tp, len(neg) - fp
    return {'auroc': auc, 'average_precision': ap, 'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
            'precision': tp / max(1, tp + fp), 'recall': tp / len(pos),
            'false_positive_rate': fp / len(neg), 'f1': 2 * tp / max(1, 2 * tp + fp + fn),
            'accuracy': (tp + tn) / len(labels), 'threshold': float(threshold)}
