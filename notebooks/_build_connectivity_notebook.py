"""Generates notebooks/learning_voxels_connectivity.ipynb. Re-run after editing: python notebooks/_build_connectivity_notebook.py"""

from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Voxels, resolution and connectivity: a hands-on guide

Companion to `docs/learning/voxels_and_connectivity.md`. Every number in that guide comes from running this notebook.

1. What is actually stored in an Allen `crop_seg` file
2. Masks vs point clouds vs meshes vs skeletons
3. Neighbourhoods: 6-, 18- and 26-connectivity
4. Toy experiments where the choice changes the answer
5. The same experiments on your real cells
6. Voxel size is not resolution: what the microscope can and cannot separate
""")

code(r"""
import ast
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi
from skimage.measure import marching_cubes
from skimage.morphology import skeletonize

ROOT = Path.cwd().resolve().parent if Path.cwd().name == "notebooks" else Path.cwd().resolve()
DL = ROOT / "data" / "allen" / "downloads"
MANIFEST = ROOT / "data" / "allen" / "manifest.csv"

CONN = {k: ndi.generate_binary_structure(3, r) for k, r in [(6, 1), (18, 2), (26, 3)]}

def n_components(mask, k):
    return ndi.label(mask, structure=CONN[k])[1]
""")

md(r"""
## 1. What is in a `crop_seg` file?

A crop is a **dense 3D array**: one number per voxel, for every voxel of the cell's bounding box. It is not a list of points.
""")

code(r"""
files = sorted(DL.glob("*_segmentation.ome.tif"))
preferred = [f for f in files if f.name.split("_")[0] in {"231131", "231218"}]
files = preferred or files[:2]
path = files[0]

with tifffile.TiffFile(path) as tf:
    arr = tf.asarray()
    print("file      :", path.name[:40], "...")
    print("shape     :", arr.shape, " axes:", tf.series[0].axes)
    print("dtype     :", arr.dtype, " values:", np.unique(arr))
    print("on disk   : %.2f MB (deflate-compressed); in memory: %.1f MB" % (path.stat().st_size / 1e6, arr.nbytes / 1e6))
    ome = tf.ome_metadata or ""
    print("PhysicalSize in OME metadata?", "PhysicalSizeX" in ome)
""")

md(r"""
Things to notice:

* **Axes ZCYX**: a z-stack of images, with 5 channels per z-slice.
* **Values 0/255 only**: these are binary masks. 255 means "this voxel belongs to the structure", 0 means it doesn't.
* **No physical voxel size in the file.** The OME metadata has no `PhysicalSizeX/Y/Z`, and the channel names are generic (`C:0`...).
  Both live in the **manifest**: `scale_micron` (voxel size, um) and `name_dict` (channel names). So
  `tifffile` (or any reader) hands you a unitless array. **No library "handles" resolution for you.** Every function that
  measures something physical has to be told the voxel size:

| function | argument that carries units |
|---|---|
| `scipy.ndimage.distance_transform_edt` | `sampling=(dz, dy, dx)` |
| `skimage.measure.marching_cubes` | `spacing=(dz, dy, dx)` |
| `skan.Skeleton` | `spacing=...` |
| `napari.Viewer.add_image / add_labels` | `scale=(dz, dy, dx)` |
| `scipy.ndimage.label` | **none**: connectivity is purely about voxel adjacency |

Volume is the one exception you have to do by hand: `n_voxels * dz * dy * dx`.
""")

code(r"""
df = pd.read_csv(MANIFEST, low_memory=False).set_index("CellId")
cid = int(path.name.split("_")[0])
row = df.loc[cid]
scale = tuple(ast.literal_eval(row.scale_micron))
names = ast.literal_eval(row.name_dict)["crop_seg"]
print("cell", cid, "stage", row.cell_stage, "| voxel (um):", scale)
for i, n in enumerate(names):
    print(f"  channel {i}: {n:28s} {100 * (arr[:, i] > 0).mean():5.2f}% of voxels")
MITO = names.index("struct_segmentation")
mito = arr[:, MITO] > 0
""")

md(r"""
## 2. Four representations of the same mitochondria

| representation | what it is | how you get it | good for |
|---|---|---|---|
| **mask** (what Allen ships) | a bool per voxel | given | volumes, connected components, distance transforms |
| **point cloud** | coordinates of the `True` voxels | `np.argwhere(mask) * scale` | point-cloud networks (your 2024 DGCNN) |
| **surface mesh** | triangles on the mask boundary | `marching_cubes(mask, 0.5, spacing=scale)` | surface area, curvature, rendering |
| **skeleton / graph** | 1-voxel-thick centrelines, then nodes and edges | `skeletonize`, then `skan` | network topology: tips, junctions, loops |

A point cloud made from a mask is **the same information in a different container**. It does not add precision: the points sit on the
0.108 um grid. In your 2024 notebook, `np.nonzero` on the boundary gave ~930k points, but those points were just voxel corners.
""")

code(r"""
pts = np.argwhere(mito) * np.array(scale)
verts, faces, _, _ = marching_cubes(mito.astype(np.uint8), 0.5, spacing=scale)
skel = skeletonize(mito)
print(f"mask voxels     : {mito.sum():>9,d}  -> volume {mito.sum() * np.prod(scale):.1f} um^3")
print(f"point cloud     : {len(pts):>9,d} points (same voxels, as coordinates)")
print(f"mesh            : {len(verts):>9,d} vertices, {len(faces):,d} triangles")
print(f"skeleton voxels : {skel.sum():>9,d}")

edt = ndi.distance_transform_edt(mito, sampling=scale)
r = edt[skel]
print(f"tubule radius along skeleton: median {np.median(r):.3f} um -> diameter ~{2*np.median(r):.2f} um "
      f"= {2*np.median(r)/scale[0]:.1f} voxels across")
""")

md(r"""
The tubules are only **about 4 voxels across**. That is why connectivity matters: on structures this thin, one voxel decides whether
two pieces touch.

## 3. Neighbourhoods in 3D

`ndi.label` groups `True` voxels into components. Two voxels are "connected" if they are neighbours, and **you choose what
"neighbour" means**:

| connectivity | neighbours of a voxel | shared with the centre voxel | centre-to-centre distance |
|---|---|---|---|
| 6  | 6 | a **face** | 1 voxel = 0.108 um |
| 18 | 6 + 12 = 18 | a face or an **edge** | up to sqrt(2) = 0.153 um |
| 26 | 6 + 12 + 8 = 26 | a face, edge or **corner** | up to sqrt(3) = 0.188 um |

`scipy.ndimage.label` **defaults to 6**; `generate_binary_structure(3, 3)` (or `np.ones((3,3,3))`) gives 26.
`skimage.morphology.skeletonize` and `skan` use **26** (full connectivity).
""")

code(r"""
fig = plt.figure(figsize=(12, 4))
for i, (k, title) in enumerate([(6, "6: faces"), (18, "18: + edges"), (26, "26: + corners")]):
    ax = fig.add_subplot(1, 3, i + 1, projection="3d")
    s = CONN[k].copy()
    colors = np.empty(s.shape, dtype=object)
    colors[s] = "tab:blue"
    colors[1, 1, 1] = "tab:red"
    ax.voxels(s, facecolors=colors, edgecolor="k", alpha=0.6)
    ax.set_title(f"{title} ({s.sum() - 1} neighbours)")
    ax.set_axis_off()
plt.tight_layout()
""")

md(r"""
## 4. Toy experiments

### 4a. Touching by an edge or a corner
""")

code(r"""
def two_voxels(offset):
    v = np.zeros((3, 3, 3), bool)
    v[0, 0, 0] = True
    v[offset] = True
    return v

for label, off in [("share a face  ", (1, 0, 0)), ("share an edge ", (1, 1, 0)), ("share a corner", (1, 1, 1))]:
    v = two_voxels(off)
    print(label, {k: n_components(v, k) for k in (6, 18, 26)})
""")

md(r"""
### 4b. A thin oblique tubule falls apart under 6-connectivity

A line that runs diagonally through the grid is drawn as a staircase of voxels that touch only at corners. After skeletonisation
**every** tubule is one voxel thick, so this is the normal case for skeletons, not an edge case.
""")

code(r"""
line = np.zeros((20, 20, 20), bool)
for i in range(20):
    line[i, i, i] = True  # a perfectly straight, 1-voxel-thin line along the body diagonal
print("thin diagonal line:", {k: n_components(line, k) for k in (6, 18, 26)})

thick = ndi.binary_dilation(line, CONN[6], iterations=1)  # make it ~3 voxels thick
print("same line, thickened:", {k: n_components(thick, k) for k in (6, 18, 26)})
""")

md(r"""
**Rule 1:** on **skeletons**, always use 26-connectivity. With 6, one straight tubule becomes 20 "fragments".
On thick masks the choice matters much less, but it is not irrelevant (Section 5).

### 4c. Foreground and background must be paired

Connectivity applies to the **background** too, and that is what defines holes and loops. Use 2D (4 vs 8) to see it. Take a diamond of pixels
that touch only diagonally:
""")

code(r"""
from scipy.ndimage import generate_binary_structure as gbs

ring = np.zeros((9, 9), bool)
for (y, x) in [(1,4),(2,3),(3,2),(4,1),(5,2),(6,3),(7,4),(6,5),(5,6),(4,7),(3,6),(2,5)]:
    ring[y, x] = True
c4, c8 = gbs(2, 1), gbs(2, 2)
for fg_name, fg in [("4", c4), ("8", c8)]:
    for bg_name, bg in [("4", c4), ("8", c8)]:
        n_fg = ndi.label(ring, fg)[1]
        n_bg = ndi.label(~ring, bg)[1]
        print(f"foreground {fg_name}-conn: {n_fg:2d} piece(s) | background {bg_name}-conn: {n_bg} region(s)",
              "<- consistent" if fg_name != bg_name else "<- paradox")
plt.figure(figsize=(3, 3)); plt.imshow(ring, cmap="gray_r"); plt.xticks([]); plt.yticks([]); plt.title("diagonal ring");
""")

md(r"""
* fg 8 / bg 8: the ring is one closed curve, but inside and outside are connected **through** it. Paradox.
* fg 4 / bg 4: the ring is 12 separate pixels, yet they still split inside from outside. Paradox.
* fg 8 / bg 4 or fg 4 / bg 8: consistent. A closed curve separates two regions, or there is no curve and one region.

In 3D the consistent pairs are **(26 foreground, 6 background)** and **(6 foreground, 26 background)**.
`ndi.binary_fill_holes` uses a 6-connected background by default, so it pairs correctly with 26-connected labelling, which is what
your notebook does. If you ever count loops or cavities (beta_1, beta_2), state which pair you used.

## 5. The same questions on your real cells
""")

code(r"""
def stats(mask, k, min_vox=0):
    lab, n = ndi.label(mask, CONN[k])
    sz = np.bincount(lab.ravel())[1:]
    sz = sz[sz >= min_vox]
    return dict(n=len(sz), largest_frac=round(sz.max() / sz.sum(), 3))

rows = []
for f in files:
    cid = int(f.name.split("_")[0])
    r = df.loc[cid]
    names = ast.literal_eval(r.name_dict)["crop_seg"]
    a = tifffile.imread(f)
    m = a[:, names.index("struct_segmentation")] > 0
    roof = a[:, names.index("struct_segmentation_roof")] > 0
    sk = skeletonize(m)
    for k in (6, 18, 26):
        rows.append(dict(cell=cid, stage=r.cell_stage, conn=k,
                         mask_n=stats(m, k)["n"], mask_largest=stats(m, k)["largest_frac"],
                         mask_n_ge27vox=stats(m, k, 27)["n"],
                         roof_n=stats(roof, k)["n"], skeleton_n=n_components(sk, k)))
res = pd.DataFrame(rows).set_index(["cell", "stage", "conn"])
res
""")

md(r"""
How to read the table:

* **mask_n**: component count on the mask. 6 vs 26 changes it by about 10-30%, and it changes the largest-component share, which is
  your fragmentation measure, by a few percentage points. That is small, but it is the same size as some biological effects.
* **mask_n_ge27vox**: dropping components smaller than 3x3x3 voxels (0.034 um^3) changes the count more than the connectivity choice does.
* **roof_n**: the `_roof` segmentation is a strict superset of `struct_segmentation` in these cells (a few hundred to a few thousand extra
  voxels). It is a second, slightly more inclusive segmentation, so it is a free robustness check.
* **skeleton_n**: under 6-connectivity the skeleton shatters into thousands of pieces. Rule 1 in action.
""")

code(r"""
def coarsen(mask, f=2):
    # majority vote in f x f x f blocks: what the cell would look like with 2x bigger voxels
    z, y, x = (s // f * f for s in mask.shape)
    m = mask[:z, :y, :x].reshape(z // f, f, y // f, f, x // f, f)
    return m.mean((1, 3, 5)) >= 0.5

for f in files:
    cid = int(f.name.split("_")[0])
    names = ast.literal_eval(df.loc[cid].name_dict)["crop_seg"]
    m = tifffile.imread(f)[:, names.index("struct_segmentation")] > 0
    for k in (6, 26):
        print(cid, f"conn {k:2d} | 0.108 um voxels:", stats(m, k), "| 0.217 um voxels:", stats(coarsen(m), k))
""")

md(r"""
Halving the sampling changes component counts by a similar amount as switching connectivity. Counts are
**measurements at a given resolution**, not properties of the cell. Report the voxel size and the connectivity next to every count.

## 6. Voxel size is not resolution

* **Voxel size** (0.108 um here) is how finely the image is *sampled*. The crops were resampled to isotropic voxels; the raw z-steps
  were coarser.
* **Optical resolution** is how close two objects can be and still look separate. For a 1.25 NA objective and GFP emission
  (~510 nm), the lateral Rayleigh limit is 0.61 x 0.51 / 1.25 = **~0.25 um**. The **axial** resolution is several times worse
  (~0.6-0.9 um for a confocal).

So the voxels are finer than the optics. Two tubules 0.15 um apart are blurred into one bright ridge **before** any
segmentation or connectivity choice is made. The experiment below shows this: two parallel tubules, blurred by a Gaussian approximation of the
microscope's point-spread function (PSF), then thresholded at half maximum.
""")

code(r"""
def two_tubes(gap_um, v=0.054, axial=False):
    # two parallel 0.25-um-wide tubes, separated by `gap_um` (edge to edge), sampled at v um; blur with an anisotropic PSF
    n = 64
    z, y, x = np.indices((40, n, 16)) * v
    cy = n * v / 2
    r = 0.125
    centre_offset = r + gap_um / 2
    dist_axis = (z - 20 * v) if axial else (y - cy)
    other = (y - cy) if axial else (z - 20 * v)
    tube1 = (dist_axis - centre_offset) ** 2 + other ** 2 <= r ** 2
    tube2 = (dist_axis + centre_offset) ** 2 + other ** 2 <= r ** 2
    obj = (tube1 | tube2).astype(float)
    sigma_lat, sigma_ax = 0.25 / 2.355, 0.70 / 2.355  # FWHM -> sigma
    img = ndi.gaussian_filter(obj, (sigma_ax / v, sigma_lat / v, sigma_lat / v))
    seg = img > 0.5 * img.max()
    return n_components(seg, 26)

gaps = np.round(np.arange(0.0, 1.21, 0.05), 2)
lat = [two_tubes(g) for g in gaps]
ax_ = [two_tubes(g, axial=True) for g in gaps]
plt.figure(figsize=(6, 3))
plt.step(gaps, lat, where="mid", label="tubes side by side (lateral)")
plt.step(gaps, ax_, where="mid", label="tubes stacked in z (axial)")
plt.axvline(0.108, ls=":", c="k"); plt.text(0.115, 1.6, "1 voxel", fontsize=8)
plt.yticks([1, 2]); plt.xlabel("edge-to-edge gap (um)"); plt.ylabel("# components found")
plt.legend(fontsize=8); plt.title("When does the microscope see two tubules?"); plt.tight_layout()
print("lateral: first gap resolved =", gaps[np.argmax(np.array(lat) == 2)], "um;  axial:", gaps[np.argmax(np.array(ax_) == 2)], "um")
""")

md(r"""
**Takeaways**

1. Allen masks are dense voxel arrays (ZCYX, 0/255). Voxel size and channel names come from the manifest, not the file.
2. Nothing tracks units for you. Pass `sampling`/`spacing`/`scale` explicitly, and multiply voxel counts by `dz*dy*dx`.
3. Use **26-connectivity** for skeletons, always. For masks, report results under 6 and 26 and keep only effects that survive both.
4. Pair foreground and background connectivity (26 with 6) whenever you count holes or loops.
5. Below ~0.25 um laterally, and much more axially, "touching" is set by the optics. No connectivity rule can undo that.
   So the giant-component share and beta_1 are **upper-biased** in dense regions, and that bias is worse along z.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
out = Path(__file__).with_name("learning_voxels_connectivity.ipynb")
nbf.write(nb, out)
print("wrote", out)
