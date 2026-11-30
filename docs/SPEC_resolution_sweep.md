# Spec: resolution-robust component statistics and mitochondrial graphs (Allen hiPSC, TOMM20)

Status: ready to implement · Owner: Tanmay Bakshi · Written 2026-11-28
Human-readable version: https://claude.ai/artifact/DmGeENtzDVTjVPv7tuEuQ7

This spec is for a coding agent. It says what to build, where it goes in this repo, and how to
know each piece is correct. Read `docs/SCAFFOLD.md` and `mitonet/types.py` first. The rules
there still apply: units in micrometres, no placeholder features, splits by FOV.

---

## 0. Goal in one paragraph

Mitotic hiPSCs have more mitochondrial components than interphase (M0) cells of the same volume.
Current numbers (volume-matched, ±5 %, ≥10 matches): M1M2 ×1.19 [1.14, 1.25], M3 ×1.17
[1.10, 1.25], M4M5 ×1.15 [1.12, 1.21], M6M7_single ×0.95 [0.90, 1.00]. A 100-cell sensitivity
check moved the magnitude between about ×1.06 and ×1.28. This round turns that check into a
systematic sweep. Each mask is degraded to coarser effective resolutions and re-measured. Every
effect is then reported with (a) a sampling CI at native resolution, (b) a curve over
resolution, and (c) a total interval over both. A skeleton graph is built per cell and setting,
so topology gets the same treatment.

## 1. Data contract

- Cells: TOMM20 subset of Allen WTC-11, listed in `report/mito_exploration/tomm20_cells.csv`
  (plus the full manifest under `data/`). Find the paths with `data/downloader.py`.
- Each cell: `crop_seg` OME-TIFF, ZCYX uint8 0/255, channels
  `dna, membrane, membrane_roof, struct, struct_roof`. Load with `mitonet.io.load_allen_crop_seg`.
  If it is still a stub, implement it first.
- Voxel size: 0.108333 µm isotropic, from manifest `scale_micron`. **Do not** trust the TIFF metadata.
- Inclusion: `edge_flag == 0`, not `outlier`. Primary mask channel: `struct`.
- Stages: `M0, M1M2, M3, M4M5, M6M7_single, M6M7_complete`. M6M7_complete holds two daughters
  in one crop. Report it separately, never pooled.
- Covariates: `MEM_shape_volume` (matching variable), `STR_shape_volume`, `MEM_position_depth`, `FOVId`.
- Print per-stage counts after filtering, to `outputs/sweep/stage_counts.csv`.

## 2. Where code goes

| File | New / existing | Contents |
|---|---|---|
| `mitonet/degrade.py` | new | `Setting` dataclass, `settings_grid()`, `degrade_mask()`, `psf_volume_um3()` |
| `mitonet/components.py` | new | `component_table()`, `cell_summary()`, `lineage_table()` |
| `mitonet/preprocess.py` | existing | implement `skeletonize_mask`, `skeleton_to_graph` (via skan), `prune_spurs`, `merge_close_junctions`, `simplify_graph`, `graph_from_mask`. Keep signatures. |
| `mitonet/matching.py` | new | `build_match_sets()`, `stage_effect()`, `cluster_bootstrap()` |
| `scripts/run_resolution_sweep.py` | new | CLI: cells × settings → parquet tables; resumable |
| `scripts/analyze_sweep.py` | new | tables → intervals, figures, report table |
| `configs/sweep.yaml` | new | grid levels, PSF values, bootstrap B, seeds, paths |
| `tests/test_degrade.py`, `tests/test_components.py`, `tests/test_matching.py` | new | see section 8 |

Reuse `label_components` and `component_stats` from `preprocess.py`. Don't duplicate them.

## 3. Degradation operator `degrade_mask(mask, voxel_um, setting) -> (labels, voxel_um_out)`

`Setting = (k, tau, s, conn, min_psf, channel)`. Steps, in order:

1. **Blur.** `gaussian_filter(mask.astype(np.float32), sigma=(sz, sy, sx))`. Native FWHM is
   0.25 µm lateral and 0.80 µm axial (config values). Target FWHM = k × native, per axis. Added
   sigma per axis: `sqrt(max(FWHM_t**2 - FWHM_n**2, 0)) / 2.3548 / voxel_um`. At k = 1, skip
   the blur.
2. **Resample.** If s > 1: `skimage.transform.downscale_local_mean(vol, (s, s, s))`, so
   `voxel_um_out = s * voxel_um`. Crop the edges so the shape is divisible by s.
3. **Threshold.** `vol >= tau`.
4. **Label.** `scipy.ndimage.label` with `generate_binary_structure(3, 2)` for conn = 18 and
   `(3, 3)` for conn = 26. Conn = 6 exists only as a stress test outside the plausible set.
5. **Size filter.** If `min_psf > 0`, drop components with volume < `min_psf * psf_volume_um3(k)`.
   Define `psf_volume_um3(k)` as the voxel count 35 × (0.108333 µm)³ ≈ 0.0445 µm³ at k = 1,
   scaled by k³. Relabel consecutively afterwards.

Cache the blurred-and-resampled float volume per (cell, k, s, channel) under
`outputs/sweep/cache/`, as `.npy` float16. Steps 3 to 5 are cheap re-runs over tau, conn and min_psf.

## 4. Settings grid (`configs/sweep.yaml`)

| Factor | Levels | Reference r0 |
|---|---|---|
| k | 1.0, 1.2, 1.4, 1.6, 2.0 | 1.0 |
| tau | 0.4, 0.5, 0.6 | 0.5 |
| s | 1, 2 | 1 |
| conn | 18, 26 | 26 |
| min_psf | 0, 1 | 0 |
| channel | struct, struct_roof | struct |

5 × 3 × 2 × 2 × 2 × 2 = 240 settings = plausible set R. `setting_id` = a stable string, e.g.
`k1.4_t0.5_s1_c26_m0_struct`. Plus one stress setting, `r0` with conn = 6, flagged `in_R = False`.

**Cost control.** Time one cell over the full grid first and log it. If projected wall time for
all cells exceeds 10 h on the Mac, run all cells on the k axis (other factors at r0), and the
full grid on a stratified random subsample of at most 100 cells per stage (seeded). Write which
mode ran into `outputs/sweep/run_meta.json`.

## 5. Tables (parquet, under `outputs/sweep/`)

**`components.parquet`**: one row per (cell_id, setting_id, comp_id):
`n_vox, vol_um3, sub_psf, centroid_z/y/x_um, extent_z/y/x_um, d_nucleus_um`.
`d_nucleus_um` = distance from the centroid to the dna-mask surface. Use EDT on the inverted
dna mask, downsampled consistently when s > 1. Mesh area and genus are optional, behind a
`--mesh` flag (`marching_cubes` → `trimesh`, pad one voxel, fix normals, genus = (2 − χ)/2).

**`cells.parquet`**: one row per (cell_id, setting_id): `stage, fov_id, V_cell_um3, V_mito_um3,
n_comp, n_comp_above_psf, largest_share, vw_mean_vol_um3 (= Σv²/Σv), N_eff (= (Σv)²/Σv²)`,
plus the graph columns from section 7.

**`lineage.parquet`**: one row per (cell_id, setting_id, native_comp_id). Overlap the native
labels (setting r0) with this setting's labels voxel by voxel, after upsampling coarse labels by
nearest neighbour when s > 1. Class ∈ {kept, merged, split, lost}.

**`graph_nodes.parquet` / `graph_edges.parquet`**: see section 7.

`scripts/run_resolution_sweep.py` must be resumable. It skips (cell_id, setting_id) pairs that
already exist, writes in per-cell shards, and runs cells in parallel with `joblib` (n_jobs from
config).

## 6. Estimation and intervals (`mitonet/matching.py`, `scripts/analyze_sweep.py`)

1. **Match sets, built once** (independent of setting). For each non-M0 cell i: M0 cells with
   |V_cell − V_cell,i| / V_cell,i ≤ 0.05. Keep i only if at least 10 matches. Save
   `match_sets.parquet`.
2. **Effect.** For metric x ∈ {n_comp, N_eff, graph metrics}:
   ρ_i(r) = x_i(r) / median_{j∈M(i)} x_j(r); θ_S(r) = exp(mean_i log ρ_i(r)).
   First check this reproduces the current report at r0 (section 0 numbers). If it does not,
   find which summary the report used (`scripts/full_pipeline.ipynb`) and use that one
   instead. Note the choice in `run_meta.json`.
3. **Cluster bootstrap.** Resample FOVs with replacement, then cells within each sampled FOV.
   Recompute θ, keeping the match sets fixed and restricting controls to resampled M0 cells.
   B = 2000, seed from config. Percentile intervals.
4. **Outputs per stage and metric:**
   - `ci_sampling` at r0
   - `theta_by_setting` (θ and CI for every setting in R)
   - `ci_total`: for each replicate b, draw r_b uniformly from R and take θ_S(r_b) on that
     resample; the interval is the 2.5–97.5 percentiles
   - `var_share_resolution` = Var_r[E_b θ] / (E_r[Var_b θ] + Var_r[E_b θ])
   - `sign_stability` = fraction of R with θ > 1, and fraction whose CI excludes 1
5. **Figures** (`scripts/figures/`): θ_S vs k per stage, with spread over other factors; the
   specification curve (all settings sorted, with CIs); the component-volume CCDF per stage at
   r0; merge/loss counts vs k from lineage.
6. **Report table**: `outputs/sweep/report_table.csv`, with columns stage, metric, θ(r0),
   ci_sampling, ci_total, var_share_resolution, sign_stability. Also emit a LaTeX `tabular`
   snippet to `outputs/sweep/report_table.tex`. **Do not edit files under `report/`.** The
   owner pastes into the report himself.

## 7. Graphs (implement the existing stubs in `mitonet/preprocess.py`)

Route: skan, not MitoGraph. It must run on any degraded mask inside the sweep.

1. `skeletonize_mask(mask)`: `skimage.morphology.skeletonize(mask)` (3D-capable in skimage ≥ 0.23).
2. `skeleton_to_graph(skeleton, voxel_size_um)`: `skan.Skeleton(skel, spacing=voxel_size_um)`,
   then `skan.summarize(...)`. Build a `MitoGraph` (respect `types.py` conventions: µm,
   multigraph, self-loops kept) with nodes = endpoints and junctions, and edges = branches with
   length. Width per node and edge = 2 × EDT × voxel size, sampled on the skeleton.
3. `prune_spurs(g, min_tip_length_um)`: remove tip branches shorter than
   `max(min_tip_length_um, local radius at the junction)`. Return the count pruned (store it in
   cells.parquet as `n_pruned`).
4. `simplify_graph`, `merge_close_junctions`, `graph_from_mask`: as the docstrings say. The
   existing `tests/test_preprocess.py` defines correctness.
5. Attach `comp_id` to each node by looking up the label image at the node voxel.
6. Per-cell graph columns: `n_junction (deg≥3), n_tip (deg1), total_length_um,
   junctions_per_um, tip_fraction, cycle_rank (E − V + C), cycle_rank_per_um3,
   mean_branch_length_um (length-weighted), mean_width_um, largest_cc_length_share`.
7. Store nodes (cell_id, setting_id, node_id, comp_id, x, y, z, degree, width) and edges
   (cell_id, setting_id, u, v, length_um, mean_width_um, tortuosity).
   `mitonet.embed.to_pyg` will consume these later.

**Cross-check (one-off, not in the sweep):** on 10 cells at r0, compare total length and
junction count against MitoGraph run with
`-binary -xy 0.108333 -z 0.108333` (`mitonet.io.load_mitograph` reads `.gnet`/`.coo`). Write
the agreement to `outputs/sweep/mitograph_check.csv`. Don't tune skan parameters to force a
match; report the agreement as it is. If MitoGraph does not build on Apple Silicon, record that
and skip.

## 8. Acceptance tests (must pass before the full run)

- `test_degrade.py`
  - Identity: at k = 1, s = 1, tau = 0.5, min_psf = 0, the degraded mask differs from the
    input in < 1 % of voxels, and n_comp is unchanged (for conn = 26).
  - Merge: two parallel cylinders 0.15 µm apart (synthetic) are separate at k = 1 and merge
    by k = 2.
  - Loss: a 1-voxel-thick isolated rod disappears at tau = 0.5 once k ≥ 1.4.
  - `psf_volume_um3(1.0)` ≈ 0.0445 µm³; scales as k³.
- `test_components.py`
  - On a hand-built label image with known volumes: N_eff, largest_share and vw_mean exact.
  - Lineage classifies a constructed merge, split and loss correctly.
- `test_matching.py`
  - θ = 1 (within bootstrap CI) when stage labels are randomly permuted among
    volume-matched cells.
  - Bootstrap resamples FOV ids, not cell ids (assert on the resampling indices).
- Graph consistency (add to `test_preprocess.py`)
  - Number of graph components = n_comp at conn = 26 on the same mask.
  - On a meshed torus phantom: cycle_rank = genus = 1. On a real cell (231131) the largest
    component's cycle rank is close to the mesh genus of 39; report the difference.
- Phantoms via `mitonet/simulate.py`: degrade synthetic networks with known component counts
  and check merges and losses grow monotonically with k (slow test, `-m slow`).

Plus: at r0, `analyze_sweep.py` reproduces the section 0 θ values to within ±0.02.

## 9. Order of work

1. `degrade.py` + `test_degrade.py`
2. `components.py` + tests
3. `matching.py` + tests; reproduce section 0 numbers at r0
4. Timing run on one cell; pick the full or reduced mode
5. Sweep for counts and volumes (graphs off) → `analyze_sweep.py` → figures and report table
6. Graph stubs in `preprocess.py` + tests → rerun sweep with `--graphs` → graph metrics
   through the same analysis
7. MitoGraph cross-check

Stop and report after step 3 if r0 does not reproduce the current numbers.

## 10. Known limits (carry into the report, don't try to fix)

- Blurring a binary mask is not re-imaging. The sweep tests robustness of the measurement to
  coarsening, not truth at finer scales. Finer than native cannot be simulated.
- The total interval depends on the uniform weight over R. Always show the curve next to it.
- Tubes are ~3–5 voxels wide, so skeleton metrics are noisier than counts. Treat them as
  exploratory.
- Fixed cells give population snapshots only, with no single-cell time series.
