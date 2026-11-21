# Voxels, resolution and connectivity

Runnable companion: `notebooks/learning_voxels_connectivity.ipynb`. Every number below comes from running it on two of your
downloaded cells: 231131 (M0) and 231218 (M3).

## 1. What the Allen data actually is

**Not point clouds.** Each `crop_seg` file is a **dense 3D voxel array**:

- shape `(Z, C, Y, X)`, for example `(76, 5, 307, 282)` for cell 231131
- `uint8`, with values **0 or 255**: each channel is a binary mask (255 = voxel belongs to the structure)
- 5 channels: `dna_segmentation`, `membrane_segmentation`, `membrane_segmentation_roof`,
  `struct_segmentation` (mitochondria for TOMM20 cells), `struct_segmentation_roof`
- stored deflate-compressed: 0.31 MB on disk, 33 MB in memory

The masks were made by the Allen segmentation pipeline from fluorescence images of live cells, taken on a spinning-disk
confocal with a 100x objective.

A **point cloud** is what you get when you list the coordinates of the `True` voxels
(`np.argwhere(mask) * voxel_size`). It holds exactly the same information on the same grid, just stored differently. Your
2024 notebook did this. Other representations of the same object:

| representation | how | use |
|---|---|---|
| mask | given | volume, components, distance transforms |
| point cloud | `np.argwhere(mask) * scale` | point-cloud networks |
| mesh | `skimage.measure.marching_cubes(mask, 0.5, spacing=scale)` | surface area, curvature |
| skeleton -> graph | `skimage.morphology.skeletonize` -> `skan` | tips, junctions, loops (topology) |

## 2. Who handles resolution? Nobody: you do

The `.ome.tif` crops contain **no physical voxel size**, and their channel names are generic (`C:0`...). Both are in the
**manifest**: `scale_micron = [0.108333, 0.108333, 0.108333]` (um, isotropic after Allen's resampling) and `name_dict`.
`tifffile.imread` gives you a unitless array. Each function that measures something physical needs the voxel size passed explicitly:

| function | units argument |
|---|---|
| `scipy.ndimage.distance_transform_edt` | `sampling=` |
| `skimage.measure.marching_cubes` | `spacing=` |
| `skan.Skeleton` | `spacing=` |
| napari `add_image` / `add_labels` | `scale=` |
| volume | by hand: `n_voxels * dz * dy * dx` |
| `scipy.ndimage.label` | **none**: it only knows voxel adjacency |

## 3. Connectivity: what counts as "touching"

`scipy.ndimage.label(mask, structure=...)` groups `True` voxels into connected components. The `structure` argument
defines which neighbours count:

| connectivity | `generate_binary_structure(3, r)` | neighbours share | max distance |
|---|---|---|---|
| 6 | r=1 (**the default**) | a face | 0.108 um |
| 18 | r=2 | face or edge | 0.153 um |
| 26 | r=3, same as `np.ones((3,3,3))` | face, edge or corner | 0.188 um |

Your notebook uses 26. Skeletons from `skimage` and the graphs from `skan` also use 26.

**Pair foreground with background.** Holes and loops are defined by how the *background* connects. In 3D the consistent pairs
are (26 fg, 6 bg) and (6 fg, 26 bg). Otherwise you get paradoxes: a closed ring whose inside and outside are connected, or a set of
disconnected voxels that still encloses a region (the notebook shows both in 2D). `ndi.binary_fill_holes` uses a 6-connected background
by default, so it pairs correctly with your 26-connected labelling.

## 4. How much it matters on your real cells

| | cell 231131 (M0) | cell 231218 (M3) |
|---|---|---|
| tubule diameter (median, from distance transform) | 0.43 um = 4 voxels | 0.43 um = 4 voxels |
| mask components, 6 / 18 / 26 | 37 / 33 / 33 | 105 / 83 / 83 |
| largest-component share, 6 / 26 | 0.730 / 0.730 | 0.642 / 0.677 |
| components >= 27 voxels, 26-conn | 27 | 68 |
| `_roof` mask components, 26-conn | 33 | 89 |
| **skeleton** components, 6 / 18 / 26 | **1376 / 455 / 31** | **3336 / 1175 / 78** |
| mask components at 2x coarser voxels (0.217 um), 26-conn | 30 | 70 |

What this shows:
- **On masks**, 6 vs 26 changes the component count by about 10-30% and the largest-component share by up to ~3.5
  percentage points, more in the more fragmented cell. That is small, but comparable to some biological effects. Report both.
- **A minimum-size filter** (3x3x3 voxels = 0.034 um^3) changes the count *more* than connectivity does. Choose it deliberately.
- **On skeletons, 6-connectivity is simply wrong.** A one-voxel-thick oblique tubule touches its next voxel only at a corner, so it
  shatters into thousands of pieces. Always use 26 for skeletons.
- `_roof` is a strict superset of `struct_segmentation` in these cells (721 and 2,433 extra voxels). It is a free second
  segmentation for robustness checks.
- **Resolution** (voxel size) changes counts as much as connectivity does. Counts are measurements *at a resolution*, not
  properties of the cell.

## 5. Voxel size is not optical resolution

- **Sampling** is 0.108 um per voxel.
- **Optics:** for NA 1.25 and GFP emission (~510 nm), the lateral Rayleigh limit is 0.61 * 0.51 / 1.25 = about 0.25 um. Axial
  resolution is several times worse, about 0.6-0.9 um.
- In the notebook's experiment, two 0.25 um tubules are blurred by a Gaussian approximation of the microscope's point-spread
  function and thresholded at half maximum. Side by side, they are first resolved at a **0.2 um** gap; stacked in z, only at **0.8 um**.

So two tubules closer than about 0.2 um laterally, or 0.8 um axially, are fused by the microscope before any segmentation or
connectivity choice is made. Consequences for your analysis:
1. The largest-component share and beta_1 are **upper-biased** in dense regions such as the perinuclear cloud, and the bias is
   strongest along z.
2. Fewer components in a stage can mean more fusion *or* more crowding. Check mitochondrial density per cell alongside it.
3. Robust results are ones that survive 6 vs 26, a minimum-size filter, and `struct_segmentation` vs `_roof`.
