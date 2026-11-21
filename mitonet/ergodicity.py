"""Stage 3b: does a population snapshot tell you what one cell does over time?

Setting. Cell c has stationary law pi_c over network states (its own N, rates, geometry).
A population snapshot samples the MIXTURE  P_pop = E_c[ pi_c ].  A long movie of one cell
samples pi_c.  Equality P_pop = pi_c for typical c  <=>  pi_c does not depend on c
(homogeneity) AND each cell's chain is ergodic AND the movie is long relative to the mixing time.
These are three separable claims. Test them separately, on embeddings z = f(G) in R^d.

Key quantity: the integrated autocorrelation time tau of z(t) (emcee convention
tau = 1 + 2 sum_{k>=1} rho_k; for AR(1) with coefficient phi, tau = (1+phi)/(1-phi)).
For a cell observed for T samples, Var(time mean) ~= sigma^2 tau / T. Under homogeneity the
spread of the cells' time-means is ENTIRELY explained by this; any excess is between-cell
heterogeneity. That is the test statistic R below.
"""

from __future__ import annotations

import numpy as np


def integrated_autocorr_time(x: np.ndarray, c: float = 5.0) -> np.ndarray:
    """tau per dimension for a (T, d) series (in units of samples).

    Hint: `emcee.autocorr.integrated_time(x, c=c, tol=0, quiet=True, has_walkers=False)`
    treats x of shape (T, d) as one walker with d dims, and uses Sokal's adaptive window.
    It warns if T < tol * tau (emcee's default tol is 50). Keep that diagnostic and report it per cell:
    if T is not >> tau, NO ergodicity conclusion is possible from that movie. Verified:
    an AR(1) with phi = 0.9 and T = 2e5 gives tau ~ 20 vs the exact 19.
    """
    raise NotImplementedError


def variance_decomposition(Z: np.ndarray, cell_ids: np.ndarray) -> dict[str, float]:
    """Law of total variance on trace(Cov): total = between (of cell means) + within (around cell means).

    Return dict(total, between, within, icc=between/total). Use the trace of the
    covariance of standardised Z, so that no dimension dominates through units.
    """
    raise NotImplementedError


def heterogeneity_ratio(trajectories: list[np.ndarray]) -> dict[str, float]:
    """R = observed variance of per-cell time means / variance expected from autocorrelation alone.

    For each cell c with series z_c of length T_c: m_c = mean, s2_c = per-dim variance, tau_c.
    expected_c = s2_c * tau_c / T_c (per dim), and
    R = sum_dims Var_c(m_c) / sum_dims mean_c(expected_c).
    R ~= 1 for a homogeneous ergodic population; R >> 1 under heterogeneity.
    Calibrate the null by simulation (homogeneous simulator population with the same T_c)
    instead of trusting asymptotics: return R and a parametric-bootstrap p-value if a null
    sample is supplied (extend the signature).
    """
    raise NotImplementedError


def mmd2_unbiased(X: np.ndarray, Y: np.ndarray, bandwidth: float | None = None) -> float:
    """Unbiased squared MMD with a Gaussian kernel (Gretton et al. 2012); median heuristic if bandwidth is None.

    Hint: `scipy.spatial.distance.cdist(..., "sqeuclidean")`; drop the diagonal terms of
    K_XX and K_YY for the unbiased estimator.
    """
    raise NotImplementedError


def population_vs_timeaverage_test(Z_pop: np.ndarray, Z_traj: np.ndarray, tau: float, n_perm: int = 2000, seed: int = 0) -> dict[str, float]:
    """Two-sample test: population snapshot vs the time samples of ONE cell.

    The time samples are autocorrelated, so a plain permutation test is anti-conservative.
    Either thin Z_traj to one sample per ceil(2*tau), or permute in blocks of length ceil(2*tau).
    Implement thinning first (simpler and verifiably valid); the effective sample size
    is then about T/(2 tau) -- report it, because a ~2-min movie has a tiny one.
    """
    raise NotImplementedError


def abc_rejection_fit(observed_stats: np.ndarray, simulate_stats, prior_sampler, n_sims: int, accept_frac: float = 0.01, seed: int = 0) -> np.ndarray:
    """Rejection ABC: return accepted parameter draws theta = (log c1, log c2) for one cell.

    `simulate_stats(theta, rng) -> stats` runs the simulator at the cell's OWN observed N
    (mitochondrial mass, total_length / l0) and returns the same summary statistics as
    `observed_stats` (use scale-free ones: tip and junction densities, giant_frac,
    beta1 per um). Standardise the statistics by their prior-predictive sd before taking distances.
    This is what turns 'is there a steady state?' into a fitted, falsifiable statement.
    """
    raise NotImplementedError


def shared_rates_mixture_test(per_cell_N: np.ndarray, Z_obs: np.ndarray, theta_pooled: np.ndarray, simulate_embedding, n_rep: int = 200, seed: int = 0) -> dict[str, float]:
    """H0: the population is a mixture over mass only -- every cell has the SAME rates theta,
    and the observed spread comes only from the spread in N.

    Simulate one stationary graph per observed N at theta_pooled, embed it with the same
    encoder, and compare with Z_obs by MMD. Calibrate by repeating the simulation n_rep times
    (simulated-vs-simulated MMD gives the null distribution).
    Rejecting H0 is evidence of rate heterogeneity (or model misspecification -- say so).
    """
    raise NotImplementedError
