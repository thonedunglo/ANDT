import numpy as np
import torch
from tcdfkg.anomaly.autoencoder import AutoEncoderDetector


def test_autoencoder_flags_large_errors():
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    train = rng.normal(size=(200, 2))
    val = rng.normal(size=(100, 2))
    test = val.copy()
    test[-2:] += 10.0

    det = AutoEncoderDetector(n_features=2, latent_dim=1, epochs=30, lr=1e-2, quantile=0.995)
    det.fit(train)
    preds = det.predict(test)

    # last two samples with large deviation should be flagged
    assert preds[-1, 0] == 1 and preds[-2, 1] == 1
    # allow at most a couple of false positives on normal data
    assert preds[:-2].sum() <= 2
