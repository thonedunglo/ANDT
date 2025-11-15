import numpy as np
from tcdfkg.anomaly.pot2 import PotGlobal

def test_pot2_threshold_flags_tail():
    rng = np.random.default_rng(123)
    base = rng.normal(0,1,size=1000)
    tail = np.array([6,7,5,8,9])
    x0 = np.concatenate([base, tail])
    x1 = rng.normal(0,1,size=x0.shape[0])
    val = np.stack([x0, x1], axis=1)
    pot = PotGlobal(q0=0.95, gamma=0.99, min_exceed=20)
    tau = pot.fit(val)
    s = np.max(val, axis=1)
    assert tau > np.quantile(s,0.95), "τ should exceed 95th quantile due to heavy tail"
    Y = pot.predict(val, tau)
    assert Y[-1,0] == 1 and Y[-2,0] == 1 and Y[-1,1] == 1
