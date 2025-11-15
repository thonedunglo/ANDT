import numpy as np
from tcdfkg.anomaly.iqr import IqrDetector


def test_iqr_threshold_flags_tail():
    rng = np.random.default_rng(0)
    normal = rng.normal(0, 1, size=(1000, 2))
    anomalies = np.array([[5, 6], [6, 5], [7, 8]])
    errors = np.vstack([normal, anomalies])

    iqr = IqrDetector(quantile=0.995, roll_window=5)
    tau = iqr.fit(errors)
    Y = iqr.predict(errors, tau)

    assert (Y[-3:] == 1).all(), "final anomalies should be flagged"
