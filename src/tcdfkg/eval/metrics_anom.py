import numpy as np
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

def evaluate_anomaly(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    y_true, y_pred: (T,N) với nhãn {0,1}
    """
    T, N = y_true.shape
    out = {}
    # global (micro)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true.reshape(-1), y_pred.reshape(-1), average="binary", zero_division=0
    )
    out["global"] = {"precision": float(p), "recall": float(r), "f1": float(f1)}
    # per-feature macro
    P, R, F1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    out["per_feature"] = [{"precision": float(P[i]), "recall": float(R[i]), "f1": float(F1[i])} for i in range(N)]
    # AUC macro (nếu có phân bố đủ)
    try:
        auc = roc_auc_score(y_true.reshape(-1), y_pred.reshape(-1))
        out["global"]["auc"] = float(auc)
    except Exception:
        out["global"]["auc"] = None
    return out


def evaluate_timestamp_anomaly(y_pred: np.ndarray, labels: np.ndarray) -> dict:
    """Evaluate anomaly detection at the timestamp level.

    Parameters
    ----------
    y_pred : np.ndarray
        Binary anomaly matrix of shape (T, N). A timestamp is considered
        anomalous if any feature column equals 1 on that row.
    labels : np.ndarray
        Array of shape (T,) containing the ground-truth labels from the test
        dataset. The minority class in ``labels`` is treated as the anomaly
        (positive) class.

    Returns
    -------
    dict
        Dictionary with precision, recall and F1-score using anomaly as the
        positive class.
    """

    # Predicted anomaly per timestamp: 1 if any feature flagged anomalous
    y_pred_ts = (y_pred.sum(axis=1) > 0).astype(int)

    # Determine which label denotes anomaly (minority class)
    unique, counts = np.unique(labels, return_counts=True)
    anomaly_label = unique[np.argmin(counts)]
    y_true = (labels == anomaly_label).astype(int)

    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred_ts, average="binary", zero_division=0
    )

    return {"precision": float(p), "recall": float(r), "f1": float(f1)}
