import numpy as np

from tcdfkg.eval.metrics_anom import evaluate_timestamp_anomaly


def test_evaluate_timestamp_anomaly_basic():
    """Predicted anomaly matches the single minority-label timestamp."""

    y_pred = np.array([
        [0, 0],
        [1, 0],
        [0, 0],
        [0, 0],
    ])
    labels = np.array(["Normal", "Attack", "Normal", "Normal"])

    metrics = evaluate_timestamp_anomaly(y_pred, labels)

    assert metrics == {"precision": 1.0, "recall": 1.0, "f1": 1.0}

