# mitonet scaffold: how to work through it

```
pip install -r requirements-mitonet.txt      # Python 3.11, in a fresh venv
pytest -q -m "not slow"                      # everything fails with NotImplementedError: that's the to-do list
```

Implement in this order. Each step unlocks the tests named:

| # | module | functions | unlocks |
|---|--------|-----------|---------|
| 1 | invariants | to_networkx, betti_numbers, laplacian_spectrum, heat_trace_signature, scalar_features, feature_vector | test_invariants |
| 2 | preprocess | simplify_graph, prune_spurs, merge_close_junctions | test_preprocess (graph tests) |
| 3 | preprocess | skeletonize_mask, skeleton_to_graph, graph_from_mask | test_preprocess (phantoms) |
| 4 | simulate | init_fragmented, node_degree_counts, gillespie, state_to_mitograph | test_simulate (fast) |
| 5 | ergodicity | integrated_autocorr_time, variance_decomposition, heterogeneity_ratio, mmd2_unbiased, population_vs_timeaverage_test | test_ergodicity |
| 6 | topology | subdivide, node_function, extended_persistence, zigzag_from_ff_trajectory | test_topology |
| 7 | embed | to_pyg, encoders, augment, train_contrastive, embed, linear_probe | test_embed |
| 8 | io + scripts | loaders, run_pipeline | run on data |
| 9 | simulate/ergodicity | burn_in_time, populations, ABC, mixture test | test_simulate slow, experiments E1-E4 |

Two tests in test_topology (`test_library_*`) pass immediately. They pin the gudhi and dionysus
behaviour your code relies on, so if a library upgrade changes semantics, they fail first.

Rules carried over from the particle-physics audit:
1. Baselines first. `invariants.feature_vector` + linear probe goes in every results table.
2. No random placeholder features. Every input must be a measured quantity with units.
3. If a loss sits at its chance value, stop and debug before running anything downstream.
4. Report every number as mean +- sd over >= 5 seeds, with splits by FOV for Allen data.

## Looking at the data

```
python scripts/view_cells.py                      # Allen panel appears once data/allen/manifest*.csv and crops exist
python scripts/view_cells.py --cell-id <CellId>   # open a specific Allen cell
```
napari >= 0.10 needs Qt >= 6.7, hence `napari[pyqt6]` in requirements.txt (PyQt5 fails at startup).
The skeleton overlays in the viewer are quick looks (plain skimage), not the mitonet preprocessing.
