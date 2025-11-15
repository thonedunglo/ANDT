import numpy as np
import torch
import torch.nn as nn
from typing import Optional


class _AutoEncoder(nn.Module):
    """Simple fully-connected autoencoder.

    Parameters
    ----------
    n_features: int
        Number of input features.
    latent_dim: int
        Dimension of latent space.  Defaults to half of ``n_features``.
    """

    def __init__(self, n_features: int, latent_dim: Optional[int] = None):
        super().__init__()
        if latent_dim is None:
            latent_dim = max(1, n_features // 2)
        self.encoder = nn.Sequential(
            nn.Linear(n_features, latent_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Linear(latent_dim, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)


class AutoEncoderDetector:
    """Anomaly detector based on reconstruction error of an autoencoder.

    The autoencoder is trained on normal data only.  An anomaly score is
    computed as the mean squared reconstruction error across features.  A
    threshold is chosen as a high quantile of validation scores.  Samples with
    scores above the threshold are flagged as anomalies.
    """

    def __init__(
        self,
        n_features: int,
        latent_dim: Optional[int] = None,
        lr: float = 1e-3,
        epochs: int = 50,
        batch_size: int = 32,
        quantile: float = 0.995,
        device: str = "cuda:1",
    ):
        self.n_features = n_features
        self.latent_dim = latent_dim
        # Cast hyperparameters to the expected types.  When loaded from YAML
        # configuration files these values may be strings, which would later
        # cause type errors inside PyTorch optimisers.
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.quantile = float(quantile)

        requested_device = torch.device(device)
        if requested_device.type == "cuda" and not torch.cuda.is_available():
            requested_device = torch.device("cpu")
        self.device = requested_device

        self.model = _AutoEncoder(n_features, latent_dim).to(self.device)
        self.tau: Optional[float] = None

    def _to_loader(self, X: np.ndarray) -> torch.utils.data.DataLoader:
        tensor = torch.tensor(X, dtype=torch.float32)
        ds = torch.utils.data.TensorDataset(tensor)
        return torch.utils.data.DataLoader(ds, batch_size=self.batch_size, shuffle=True)

    def fit(self, X_train: np.ndarray, X_val: Optional[np.ndarray] = None) -> float:
        """Train the autoencoder and fit an anomaly threshold.

        Parameters
        ----------
        X_train: np.ndarray
            Training data containing only normal samples, shape ``(T, N)``.
        X_val: np.ndarray, optional
            Validation data used to estimate the anomaly threshold.  If
            ``None``, the training data is used.

        Returns
        -------
        float
            The estimated threshold ``tau``.
        """
        self.model.train()
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        dl = self._to_loader(X_train)
        for _ in range(self.epochs):
            for (batch,) in dl:
                batch = batch.to(self.device)
                opt.zero_grad()
                recon = self.model(batch)
                loss = loss_fn(recon, batch)
                loss.backward()
                opt.step()

        X_ref = X_val if X_val is not None else X_train
        scores = self.score(X_ref)
        self.tau = float(np.quantile(scores, self.quantile))
        return self.tau

    def score(self, X: np.ndarray) -> np.ndarray:
        """Compute reconstruction error scores for ``X``.

        Returns an array of shape ``(T,)`` with the mean squared error per
        sample.
        """
        self.model.eval()
        with torch.no_grad():
            x = torch.tensor(X, dtype=torch.float32, device=self.device)
            recon = self.model(x)
            err = (x - recon) ** 2
            scores = err.mean(dim=1).cpu().numpy()
        return scores

    def predict(self, X: np.ndarray, tau: Optional[float] = None) -> np.ndarray:
        """Return binary anomaly labels for ``X``.

        Parameters
        ----------
        X: np.ndarray
            Samples to score, shape ``(T, N)``.
        tau: float, optional
            Threshold to use.  If ``None``, uses the threshold computed during
            ``fit``.

        Returns
        -------
        np.ndarray
            Binary array of shape ``(T,  N)`` where each row repeats the per
            sample decision across features.
        """
        if tau is None:
            tau = self.tau
        assert tau is not None, "Call fit() first or provide tau"
        scores = self.score(X)
        y_ts = (scores > tau).astype(np.int32)
        return np.tile(y_ts[:, None], (1, X.shape[1]))
