import numpy as np
from scipy.stats import genpareto as gpd
from typing import Optional

class PotGlobal:
    """Peak-Over-Threshold (POT) anomaly detector on aggregated scores.

    The detector expects per-feature anomaly scores of shape ``(T, N)``.
    Scores are aggregated across features using ``max`` to obtain a single
    series ``s_t``.  A threshold is fitted on ``s_t`` using POT and used to
    flag timestamps where the aggregated score exceeds the threshold.
    """

    def __init__(self, q0: float = 0.95, gamma: float = 0.99, min_exceed: int = 50):
        self.q0 = q0
        self.gamma = gamma
        self.min_exceed = min_exceed
        self.tau: Optional[float] = None

    def _aggregate(self, scores: np.ndarray) -> np.ndarray:
        return np.max(scores, axis=1) if scores.ndim == 2 else scores

    def fit(self, scores_val: np.ndarray) -> float:
        """Fit POT threshold from validation scores.

        Parameters
        ----------
        scores_val : np.ndarray
            Array of shape ``(T, N)`` or ``(T,)`` containing anomaly scores.

        Returns
        -------
        float
            Estimated threshold ``tau``.
        """
        s = self._aggregate(scores_val)
        u = np.quantile(s, self.q0)
        exc = s[s > u] - u
        if exc.size >= self.min_exceed:
            c, loc, scale = gpd.fit(exc, floc=0)
            p = (self.gamma - self.q0) / (1 - self.q0 + 1e-12)
            p = np.clip(p, 1e-6, 1 - 1e-6)
            q = gpd.ppf(p, c, loc=0, scale=scale)
            tau = float(u + max(0.0, q))
        else:
            tau = float(np.quantile(s, self.gamma))
        self.tau = tau
        return tau

    def predict(self, scores: np.ndarray, tau: Optional[float] = None) -> np.ndarray:
        """Return binary anomaly predictions for ``scores``.

        Parameters
        ----------
        scores : np.ndarray
            Array of shape ``(T, N)`` or ``(T,)`` containing anomaly scores.
        tau : float, optional
            Threshold to use.  If ``None``, uses the value computed during
            :meth:`fit`.

        Returns
        -------
        np.ndarray
            Binary array with shape ``(T, N)`` matching the input feature
            dimension.  When ``scores`` is one-dimensional, a one-dimensional
            array is returned.
        """
        if tau is None:
            tau = self.tau
        assert tau is not None, "Call fit() first or provide tau"
        s = self._aggregate(scores)
        y_ts = (s > tau).astype(np.int32)
        if scores.ndim == 1:
            return y_ts
        return np.tile(y_ts[:, None], (1, scores.shape[1]))
