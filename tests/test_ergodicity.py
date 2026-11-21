import numpy as np
import pytest

from mitonet import ergodicity as erg


def ar1(T, phi, mean, rng, d=2):
    x = np.zeros((T, d))
    x[0] = rng.normal(size=d) / np.sqrt(1 - phi**2)
    for t in range(1, T):
        x[t] = phi * x[t - 1] + rng.normal(size=d)
    return x + mean


def test_tau_ar1():
    rng = np.random.default_rng(0)
    tau = erg.integrated_autocorr_time(ar1(100_000, 0.8, 0.0, rng, d=1))
    assert abs(tau[0] - (1 + 0.8) / (1 - 0.8)) / 9.0 < 0.15


def test_variance_decomposition_exact():
    Z = np.array([[0.0], [2.0], [10.0], [12.0]])
    out = erg.variance_decomposition(Z, np.array([0, 0, 1, 1]))
    assert np.isclose(out["between"] + out["within"], out["total"])
    assert out["icc"] > 0.9


def test_ratio_homogeneous_vs_heterogeneous():
    rng = np.random.default_rng(1)
    homo = [ar1(2000, 0.9, 0.0, rng) for _ in range(40)]
    het = [ar1(2000, 0.9, rng.normal(scale=2.0, size=2), rng) for _ in range(40)]
    r_h = erg.heterogeneity_ratio(homo)["R"]
    r_x = erg.heterogeneity_ratio(het)["R"]
    assert 0.5 < r_h < 2.0
    assert r_x > 10.0


def test_population_vs_time_test_is_calibrated():
    """Same law, autocorrelated trajectory: the thinned test must not over-reject."""
    rng = np.random.default_rng(2)
    rejections = 0
    for _ in range(40):
        pop = rng.normal(size=(200, 2)) / np.sqrt(1 - 0.9**2)
        traj = ar1(4000, 0.9, 0.0, rng)
        p = erg.population_vs_timeaverage_test(pop, traj, tau=19.0, n_perm=300, seed=int(rng.integers(1e9)))["p"]
        rejections += p < 0.05
    assert rejections <= 6  # nominal 2 of 40; generous binomial slack
