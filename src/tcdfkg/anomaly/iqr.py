import numpy as np
import pandas as pd


class IqrDetector:
    """Interquartile range (IQR) based anomaly detector.

    Given a matrix of reconstruction errors ``(T, N)``, the detector
    normalizes each feature by its median and IQR, aggregates the
    normalized errors across features by taking the maximum, smooths the
    resulting series using a rolling mean and selects a global threshold
    based on a high quantile.  Any smoothed score above the threshold is
    flagged as an anomaly.
    """

    def __init__(self, quantile: float = 0.995, roll_window: int = 5):
        self.quantile = quantile
        self.roll_window = roll_window
        self.med = None
        self.q25 = None
        self.q75 = None
        self.tau = None

    def fit(self, errors: np.ndarray) -> float:
        """Fit threshold and normalization statistics from ``errors``.

        Parameters
        ----------
        errors: np.ndarray
            Array of shape ``(T, N)`` containing per-feature errors.

        Returns
        -------
        float
            The computed anomaly threshold ``tau``.
        """
        self.med = np.median(errors, axis=0)
        self.q75 = np.quantile(errors, 0.95, axis=0)
        self.q25 = np.quantile(errors, 0.05, axis=0)
        iqr = self.q75 - self.q25 + 1e-6
        a = (errors - self.med[None, :]) / iqr[None, :]
        A = np.max(a, axis=1)
        As = pd.Series(A).rolling(window=self.roll_window,
                                  min_periods=1).mean().to_numpy()
        self.tau = float(np.quantile(As, self.quantile))
        return self.tau

    def predict(self, errors: np.ndarray, tau: float | None = None) -> np.ndarray:
        """Return binary anomaly predictions for ``errors``.

        Parameters
        ----------
        errors: np.ndarray
            Array of shape ``(T, N)`` containing per-feature errors.
        tau: float, optional
            Threshold to use.  If ``None``, uses the value computed during
            ``fit``.

        Returns
        -------
        np.ndarray
            Binary array of shape ``(T, N)`` with 1 indicating anomaly.
        """
        if tau is None:
            tau = self.tau
        assert tau is not None, "Call fit() first or provide tau"
        if self.med is None or self.q25 is None or self.q75 is None:
            # compute normalization stats on the fly
            self.med = np.median(errors, axis=0)
            self.q75 = np.quantile(errors, 0.95, axis=0)
            self.q25 = np.quantile(errors, 0.05, axis=0)
        iqr = self.q75 - self.q25 + 1e-6
        a = (errors - self.med[None, :]) / iqr[None, :]
        A = np.max(a, axis=1)
        As = pd.Series(A).rolling(window=self.roll_window,
                                  min_periods=1).mean().to_numpy()
        y_ts = (As > tau).astype(np.int32)
        return np.tile(y_ts[:, None], (1, errors.shape[1]))
