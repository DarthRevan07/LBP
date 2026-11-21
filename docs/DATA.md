# Data: what to download and how

All three sources go under `LBP/data/` (git-ignored). Everything below was checked on
2026-11-20. Where I could not see inside a dataset, the text says so. Check those items
yourself before relying on them.

## 1. Nellie yeast movie (single cells over time): already downloaded

`data/nellie/yeast_3d_mitochondria.ome.tif`, 55.7 MB, from the Nellie repository's `sample_data/`.

- Shape (T, Z, Y, X) = (30, 17, 192, 279), uint16
- dx = dy = 0.0655 um, dz = 0.25 um, frame interval 4.54 s, so the whole movie is about 2.3 min
- Use: pipeline development, plus the within-cell temporal variance. This movie is far too
  short to establish mixing on its own. Report tau and T/tau per cell.

## 2. Allen WTC-11 hiPSC Single-Cell Image Dataset v1 (population)

Public S3 bucket `s3://allencell`, quilt package `aics/hipsc_single_cell_image_dataset`.
The calls below are the same ones the Allen `cvapipe_analysis` loader uses.

```python
import quilt3, pandas as pd
pkg = quilt3.Package.browse("aics/hipsc_single_cell_image_dataset", registry="s3://allencell")
pkg["metadata.csv"].fetch("data/allen/manifest.csv")
df = pd.read_csv("data/allen/manifest.csv", index_col="CellId", low_memory=False)

df.structure_name.value_counts()         # confirm the mitochondria label is "TOMM20"
mito = df[df.structure_name == "TOMM20"]
mito.cell_stage.value_counts()           # "M0" = interphase (per cvapipe_analysis); others are mitotic stages
[c for c in df.columns if "edge" in c.lower()]   # colony-edge flag column (name not verified)
```

Pick a stratified subset, for example 300 interphase cells, every mitotic TOMM20 cell, and an
edge/non-edge balance. Write `data/allen/manifest_subset.csv`, then fetch only those crops:

```python
for cid, row in sub.iterrows():
    pkg[row.crop_seg].fetch(f"data/allen/{row.crop_seg}")
    # pkg[row.crop_raw].fetch(...)  # only if you want to re-segment
```

Notes:
- Check one file's size first (`pkg[row.crop_seg].size`) to estimate how much disk the subset needs.
- Read the channel order with `bioio.BioImage(path).channel_names`. Don't assume an index.
- Keep `FOVId` in the subset: the probes must split by field of view (GroupKFold).
- The quilt package names show the dataset also exists as edge, non-edge, i1/i2 and m1/m2
  sub-packages (`aics/hipsc_single_edge_cell_image_dataset`, ...). That gives you "cell state" axes
  without any drug data.

CLI alternative: `aws s3 ls --no-sign-request s3://allencell/`.

## 3. Viana et al. 2020 yeast networks (population, MitoGraph format)

Mendeley Data, DOI 10.17632/nshn8hhd6d.1 (https://data.mendeley.com/datasets/nshn8hhd6d).
Use "Download All" in a browser and unzip into `data/yeast_viana2020/`.

The landing page does not list the files. It says only that each folder holds a notebook or
R script reproducing one figure. So, before writing `io.load_mitograph`:

```bash
find data/yeast_viana2020 -name "*.gnet" | head; find data/yeast_viana2020 -name "*.coo" | head
head -3 $(find data/yeast_viana2020 -name "*.gnet" | head -1)
```

Record which conditions and strains are present (the paper perturbs fission and fusion), and how
many cells each has, in `docs/DATA.md` once you know.

## Why not cryo-EM / cryo-ET

A FIB-milled lamella is about 150-300 nm thick, so a tomogram contains fragments of the network,
never the whole cell. Every quantity here (beta_0, beta_1, giant-component fraction) is a
whole-network quantity, and a crop of the network biases it. If you later want ultrastructure,
use whole-cell volume EM (OpenOrganelle FIB-SEM) or whole-cell SXT like your 2024 INS-1E data.
