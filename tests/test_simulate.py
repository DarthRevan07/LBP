import numpy as np
import pytest

from mitonet import simulate as sim
from mitonet import invariants as inv


def test_init_fragmented():
    s = sim.init_fragmented(10)
    assert sim.node_degree_counts(s) == (20, 0, 0)


def test_mass_and_degree_bookkeeping():
    rng = np.random.default_rng(1)
    N = 50
    traj = sim.gillespie(sim.init_fragmented(N), sim.Rates(a1=0.02, a2=0.01, b1=1.0, b2=1.0), t_max=50, record_dt=1.0, rng=rng)
    assert len(traj) == 51
    for s in traj:
        n1, n2, n3 = sim.node_degree_counts(s)
        assert n1 + 2 * n2 + 3 * n3 == 2 * N
        assert np.bincount(s.node_of_end).max() <= 3


def test_fusion_only_is_monotone_in_components():
    rng = np.random.default_rng(2)
    traj = sim.gillespie(sim.init_fragmented(40), sim.Rates(a1=0.05, a2=0.05, b1=0.0, b2=0.0), t_max=20, record_dt=0.5, rng=rng)
    b0 = [inv.betti_numbers(sim.state_to_mitograph(s, 0.5))[0] for s in traj]
    assert all(x >= y for x, y in zip(b0, b0[1:]))


def test_fission_only_fragments_completely():
    rng = np.random.default_rng(3)
    fused = sim.gillespie(sim.init_fragmented(30), sim.Rates(0.5, 0.5, 0.0, 0.0), t_max=50, record_dt=50, rng=rng)[-1]
    end = sim.gillespie(fused, sim.Rates(0.0, 0.0, 1.0, 1.0), t_max=50, record_dt=50, rng=rng)[-1]
    assert sim.node_degree_counts(end) == (60, 0, 0)


@pytest.mark.slow
def test_homogeneous_time_average_matches_population():
    """Sanity check of ergodicity for ONE parameter set: the time-average of n1/2N in one long run
    equals the population average over independent stationary cells (within Monte-Carlo error)."""
    rng = np.random.default_rng(4)
    rates, N = sim.Rates(a1=0.01, a2=0.005, b1=1.0, b2=1.0), 100
    t_burn = sim.burn_in_time(rates, N)
    long = sim.gillespie(sim.init_fragmented(N), rates, t_max=t_burn + 2000, record_dt=1.0, rng=rng)
    x_time = np.mean([sim.node_degree_counts(s)[0] / (2 * N) for s in long if s.t >= t_burn])
    pop = sim.simulate_population(200, lambda r: rates, lambda r: N, t_burn, rng)
    x_pop = np.mean([inv.scalar_features(g)["n_tips"] for g in pop]) / (2 * N)
    assert abs(x_time - x_pop) < 0.02
