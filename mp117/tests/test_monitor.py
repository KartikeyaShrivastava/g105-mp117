import numpy as np

from mp117.monitor import psi


def test_psi_is_zero_for_same_data():
    x = np.random.default_rng(1).normal(size=500)
    assert psi(x, x) < 1e-6


def test_psi_is_large_for_shifted_data():
    rng = np.random.default_rng(1)
    assert psi(rng.normal(size=500), rng.normal(loc=3, size=500)) > 1.0
