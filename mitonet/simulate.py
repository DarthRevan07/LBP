"""Ground truth: a fission/fusion Markov chain on graphs (Sukhorukov et al. 2012, non-spatial form).

Why this is here: without a generative model with known parameters you can't
tell whether the GNN embedding, the persistence summaries or the ergodicity test are right.
Every downstream method is first validated here, where the answer is known.

Model (write this into the paper exactly as implemented)
-------------------------------------------------------
* Mass: N unit segments of length l0 (um). N is conserved -- no biogenesis or mitophagy
  on these timescales.
* Each segment has 2 ends; ends are grouped into nodes. A node holds 1 end (a tip),
  2 ends (an internal point of a tubule), or 3 ends (a junction). Max degree 3.
  Bookkeeping identity, checked by tests:  2N = n1 + 2 n2 + 3 n3.
* Reactions (mass action, per eligible pair/node):
    tip-tip fusion     (1)+(1) -> (2)     rate a1 per unordered pair of tips
    tip-side fusion    (1)+(2) -> (3)     rate a2 per (tip, degree-2 node) pair
    tip-tip fission    (2) -> (1)+(1)     rate b1 per degree-2 node
    tip-side fission   (3) -> (1)+(2)     rate b2 per degree-3 node (detached end chosen uniformly)
  Only the ratios c1 = a1/b1 and c2 = a2/b2 (and N) set the stationary state; the overall
  scale b1 sets the clock (the mixing time). Reported mammalian/yeast fission and fusion
  happens on a minutes timescale -- choose b1 so 1/b1 is about a minute and report it.
* A tip may fuse with a node on its own segment/component (this closes loops). Keep it:
  it is the only way to create cycles.
* With all four rates > 0 the chain is irreducible on a finite state space, so it has a
  unique stationary distribution pi_{c1,c2,N}. Whether it is reversible (detailed balance)
  is NOT obvious -- test Kolmogorov's criterion on a tiny N numerically if you want to claim
  either way. Holt et al. (2024) argue that real networks are out of equilibrium once
  transport is coupled in; this model has no space.

Simulation: Gillespie's direct method. The propensities are cheap in the counts:
  A1 = a1 * n1 (n1 - 1) / 2,  A2 = a2 * n1 * n2,  B1 = b1 * n2,  B2 = b2 * n3.
Draw dt ~ Exp(A1+A2+B1+B2), choose the reaction, then choose the participants uniformly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .types import MitoGraph


@dataclass
class Rates:
    a1: float  # tip-tip fusion, per pair per second
    a2: float  # tip-side fusion, per pair per second
    b1: float  # tip-tip fission, per degree-2 node per second
    b2: float  # tip-side fission, per degree-3 node per second


@dataclass
class FFState:
    """Microstate: `node_of_end[k]` is the node id holding segment end k (k in 0..2N-1).

    Ends 2i and 2i+1 belong to segment i. Node ids are arbitrary integers; a node's degree
    is the number of ends it holds. Keep it this simple: the segment identities are what make
    exact zigzag persistence possible later (topology.zigzag_from_ff_trajectory).
    """

    node_of_end: np.ndarray
    t: float = 0.0


def init_fragmented(n_segments: int) -> FFState:
    """All segments separate: every end is its own tip node. Then n1 = 2N, n2 = n3 = 0."""
    raise NotImplementedError


def node_degree_counts(state: FFState) -> tuple[int, int, int]:
    """Return (n1, n2, n3). Hint: `np.bincount(np.unique(node_of_end, return_counts=True)[1], minlength=4)`."""
    raise NotImplementedError


def gillespie(state: FFState, rates: Rates, t_max: float, record_dt: float, rng: np.random.Generator) -> list[FFState]:
    """Run the chain from `state` until t_max; return copies of the state on a regular grid of spacing record_dt.

    Record on a regular grid (state at time k*record_dt), not at every reaction: regular
    sampling makes the autocorrelation estimates in ergodicity.py meaningful.

    Hints
    -----
    * Keep three Python sets/arrays of node ids by degree and update them on every
      reaction, so choosing participants is O(1). Recomputing degrees from scratch each
      step is O(N) and will be the bottleneck.
    * Guard the empty cases: A2 needs n1 >= 1 and n2 >= 1; for tip-side fusion the tip
      must not be one of the two ends at the chosen degree-2 node (it cannot be, since
      that node has degree 2, but assert it).
    * For tip-side fission (3)->(1)+(2), pick which of the three ends leaves uniformly.
    * Absorbing states exist when some rates are 0 (for example, fusion-only once no tips are
      left). If the total propensity is 0, stop drawing and repeat the current state for every
      remaining record time. The tests rely on getting exactly floor(t_max/record_dt)+1 records.
    """
    raise NotImplementedError


def state_to_mitograph(state: FFState, segment_length_um: float) -> MitoGraph:
    """Convert a microstate into the shared MitoGraph convention.

    Build the multigraph whose vertices are the nodes and whose edges are the segments,
    then call `preprocess.simplify_graph` so that degree-2 nodes are contracted, exactly
    as for image-derived graphs. Positions: there is no space in this model, so set
    `pos` to NaN and make sure nothing downstream uses pos for simulated graphs.
    """
    raise NotImplementedError


def burn_in_time(rates: Rates, n_segments: int) -> float:
    """Return a conservative burn-in. Do not guess: run 3 chains from different starts
    (fragmented, fully fused, random) and return the time after which the running means of
    n1 and n3 agree within their Monte-Carlo error. Cache the answer per parameter set.
    """
    raise NotImplementedError


def simulate_population(n_cells: int, rates_sampler, n_segments_sampler, t_burn: float, rng: np.random.Generator) -> list[MitoGraph]:
    """One stationary snapshot per cell: draw (rates, N) for each cell, burn in, return the final graph.

    `rates_sampler(rng) -> Rates` and `n_segments_sampler(rng) -> int`. A constant sampler
    gives a homogeneous population; a spread in rates gives heterogeneity. That is the
    ground-truth switch for the ergodicity experiments.
    """
    raise NotImplementedError


def simulate_trajectories(n_cells: int, rates_sampler, n_segments_sampler, t_burn: float, t_obs: float, record_dt: float, rng: np.random.Generator) -> list[list[MitoGraph]]:
    """For each cell: burn in, then record a time series of length t_obs every record_dt."""
    raise NotImplementedError
