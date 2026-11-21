"""mitonet: population-scale representation of mitochondrial networks.

Pipeline (each stage is one module; every public function is a stub with hints):

    io          raw files  -> (volume, voxel_size_um)          [Allen crop_seg, Nellie OME-TIFF, MitoGraph .gnet/.coo]
    preprocess  volume     -> binary mask -> skeleton -> MitoGraph
    simulate    rates      -> MitoGraph trajectories            [fission/fusion Markov chain, ground truth]
    invariants  MitoGraph  -> handcrafted S_n-invariant vector  [BASELINE: must be beaten by learned embeddings]
    embed       MitoGraph  -> learned embedding (DeepSets / GIN)
    topology    MitoGraph / embedding cloud / trajectory -> persistence diagrams (extended, Rips, zigzag)
    ergodicity  embeddings of (cell, time) -> population-vs-time-average tests

Run `pytest -q` from the repo root: every test fails with NotImplementedError until
you implement the function it specifies. The tests ARE the spec.
"""

from .types import MitoGraph  # noqa: F401
