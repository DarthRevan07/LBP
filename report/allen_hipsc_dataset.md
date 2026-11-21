# The Allen hiPSC single-cell dataset: what the data represents

This note explains what is in the Allen Institute's *hiPSC single-cell image dataset* (Quilt package `aics/hipsc_single_cell_image_dataset`), what the `cell_stage` labels (`M0`, `M1M2`, …) mean, and what the TOMM20 subset downloaded for this project contains.

## Short answer

Yes, `cell_stage` is a cell-cycle stage label. The dataset README describes it as "a label indicating the cell cycle stage of this cell".

- **`M0` is interphase.** It covers every cell that is not dividing, which means G1, S and G2 together. The label does not separate these phases.
- **`M1` to `M7` are seven categories of mitosis.** The Allen Institute defined them from how the DNA dye (NucBlue Live) looks in 3D: its shape and texture. They were "not selected based on prior biological knowledge of standard mitotic stages". When the same cells were checked with a tagged α-tubulin line, the categories matched the textbook phases well, from prophase through cytokinesis.
- **The labels come in pairs (`M1M2`, `M4M5`, `M6M7`).** Mitosis is continuous, so the boundaries between neighbouring categories were hard to call. Merging them into four groups made manual and automatic classification workable at scale.

## Where the data comes from

- **Paper:** Viana et al., *Integrated intracellular organization and its variations in human iPS cells*, Nature 613, 345–354 (2023) (`viana2023hipsc` in `writeup/refs.bib`).
- **Cells:** WTC-11 human induced pluripotent stem cells (hiPSCs). These are normal, not cancer-derived, and grow as flat epithelial colonies. Each cell line has one structure tagged with a fluorescent protein at its native gene locus by CRISPR/Cas9. There are 25 tagged structures in total.
- **Imaging:** live cells imaged in 3D on spinning-disk confocal microscopes at 100×. Two dyes were added: NucBlue Live (DNA) and CellMask Deep Red (plasma membrane). The original images have 0.108 µm pixels in XY and about 0.29 µm spacing in Z.
- **Size:** 215,081 cells from 18,100 fields of view (FOVs).
- **`structure_name`:** this is the *cell line*, i.e. which structure carries the fluorescent tag. For this project it is **TOMM20**, a subunit of the import channel in the outer mitochondrial membrane. Its signal therefore outlines the mitochondria.

## What one cell looks like on disk

Each row of `metadata.csv` (our `data/allen/manifest.csv`) is one segmented cell. Two crops are stored per cell:

| Column | Contents |
|---|---|
| `crop_raw` | Raw intensities: 16-bit, 3 channels (`dna`, `membrane`, `structure`) |
| `crop_seg` | Masks: 8-bit, 5 channels, each voxel 0 or 255 (this is what we downloaded) |

Each crop is a 3D stack with axes ZCYX: depth (Z), channel (C), then the 2D image (Y, X). In our downloads the size ranges from about 83×208×200 to 183×427×443 voxels (Z×Y×X). The crops were resampled to **0.108333 µm in every direction** (`scale_micron`), so one voxel is about 0.00127 µm³.

The channel order of `crop_seg`, from the `name_dict` column:

| Index | Channel | Meaning |
|---|---|---|
| 0 | `dna_segmentation` | The nucleus in interphase; the condensed chromosomes in mitosis |
| 1 | `membrane_segmentation` | The whole cell, bounded by the plasma membrane |
| 2 | `membrane_segmentation_roof` | Cell mask grown upward along Z over the top 25% of the cell (definition from the 2020 preprint) |
| 3 | `struct_segmentation` | The tagged structure, here the mitochondria |
| 4 | `struct_segmentation_roof` | The structure-mask counterpart of channel 2 |

Some volume columns in the manifest are voxel counts of these masks: `MEM_shape_volume` (cell), `NUC_shape_volume` (nucleus/DNA) and `STR_shape_volume` (structure). I checked this on downloaded cells, and the voxel counts match to within 0.1–1%.

Other columns that matter:

- **`edge_flag`:** 1 if the cell sits on the edge of a colony.
- **`outlier`:** "Yes" for cells that the paper's shape-space analysis excluded as extreme.
- **`FOVId`:** the image the cell was cut from. Cells from the same FOV are neighbours and are not independent samples.

## The `cell_stage` labels in detail

| Label | Allen M-categories | Canonical mitotic phase | What happens |
|---|---|---|---|
| `M0` | M0 | Interphase (G1, S and G2 together) | Intact nucleus; the cell grows and copies its DNA |
| `M1M2` | M1 + M2 | Prophase | Chromosomes condense inside a nucleus that is still intact |
| `M3` | M3 | Early prometaphase | The nuclear envelope breaks down and the spindle starts to capture chromosomes |
| `M4M5` | M4 + M5 | Prometaphase/metaphase | Chromosomes line up on the metaphase plate (Allen uses M5 for "clearly at metaphase") |
| `M6M7_single` | M6 + M7 | Anaphase/telophase/cytokinesis | The chromatids have separated; the crop holds **one** daughter cell |
| `M6M7_complete` | M6 + M7 | Anaphase/telophase/cytokinesis | Same phase; the crop holds **both** daughter cells as one object |

The phase-to-group mapping comes from the Allen Institute's mitosis page. That page does not give a separate phase name for each of M1 to M7.

### How the labels were assigned

The labels are **predictions**, not manual annotations of every cell. Per the dataset README, they come from rule-based criteria combined with a deep-learning classifier. The 2020 preprint describes the classifier as an ensemble of three 3D ResNet50 models. A nuclear-segmentation rule is applied first: two DNA objects of similar size that are far enough apart. The training set of hand-labelled mitotic cells is published separately as the Quilt package `aics/mitotic_annotation`.

The microscope operators also moved the field of view toward dividing cells while imaging. So the dataset has more mitotic cells than a random sample of the colony would have.

### Why the labels are paired

The Allen page says: "identifying the boundaries between the seven mitotic categories was often difficult due to the continuous nature of the process of mitosis". Merging the seven into four groups made the classes separable both by annotators and by the classifier.

## Numbers in the full dataset and in the TOMM20 line

| `cell_stage` | All structures | TOMM20 |
|---|---:|---:|
| `M0` | 203,891 | 23,134 |
| `M1M2` | 2,202 | 277 |
| `M3` | 981 | 170 |
| `M4M5` | 3,099 | 341 |
| `M6M7_single` | 3,710 | 371 |
| `M6M7_complete` | 1,198 | 133 |
| **Total** | 215,081 | 24,426 (from 1,963 FOVs) |

In the TOMM20 line, all mitotic cells have `edge_flag = 0` and `outlier = No`. Among the M0 cells, 323 are colony-edge cells and 72 are outliers.

### What the masks show across stages (TOMM20, medians)

| `cell_stage` | Cell volume (µm³) | DNA volume (µm³) | Mitochondria volume (µm³) | Mitochondrial components |
|---|---:|---:|---:|---:|
| `M0` | 1,826 | 542 | 158 | 45 |
| `M1M2` | 3,054 | 704 | 278 | 65 |
| `M3` | 2,999 | 176 | 287 | 65 |
| `M4M5` | 3,073 | 208 | 303 | 67 |
| `M6M7_complete` | 3,129 | 212 | 320 | 69 |
| `M6M7_single` | 1,556 | 177 | 146 | 41 |

"Mitochondrial components" is the `STR_connectivity_cc` column, which counts the separate pieces of the mitochondria mask.

How to read this table:

- **M0 is a mix of cells at every point between two divisions.** A dividing cell has grown to its full size, so the mitotic stages have a median cell volume about 1.7× that of M0. The mitochondria volume follows the same pattern, at about 1.8×.
- **The DNA mask changes meaning at M3.** Up to prophase the DNA channel fills the nucleus (about 700 µm³). Once the nuclear envelope breaks down, it marks only the condensed chromosomes (about 180–210 µm³). For M3 and later, the mask is not a nucleus.
- **`M6M7_single` is about half of `M6M7_complete`** in cell volume, mitochondria volume and component count. This is what "one daughter" versus "both daughters" should look like.
- **The mitochondria break into more pieces in mitosis.** The median component count goes from 45 to about 65–69. This is consistent with the known redistribution of mitochondria around the spindle during division. Part of the increase may simply come from larger cells.

## What we downloaded

`data/downloader.py` (`get_mixed_cell_stages`) produced 1,459 `crop_seg` files (about 0.77 GB) in `data/allen/downloads/`:

| `cell_stage` | Downloaded | Share of the TOMM20 line |
|---|---:|---:|
| `M0` | 300 (random, `random_state=42`) | 1.3% |
| `M1M2` | 277 | 100% |
| `M3` | 170 | 100% |
| `M4M5` | 341 | 100% |
| `M6M7_single` | 371 | 100% |
| `M6M7_complete` | 0 | 0% |

What this means for the analysis:

- **The stage proportions are chosen by us.** They do not reflect how common each stage is in a colony. Any number pooled over all cells, such as a mean network statistic, is weighted toward mitosis. Report results per stage, or reweight by the TOMM20 counts above.
- **The M0 sample was not filtered.** It may include colony-edge cells (about 1.4% of M0) and outliers (about 0.3%), while the mitotic cells contain neither. Filter on `edge_flag == 0` and `outlier == "No"` to compare like with like.
- **The M6M7 cells are single daughters.** Their volumes and counts sit at about half of the pre-division values. Comparing them directly with M4M5 mixes up "the network changed" with "the cell halved".
- **There are no cell IDs for the M0 sub-phases.** Variation within M0 (G1 versus G2) is real, but the labels cannot pick it out. Cell volume is a rough proxy.
- **The labels are not ground truth.** Cells near a group boundary, such as M3 versus M4M5, are the most likely to be mislabelled.
- **Neighbouring cells are related.** They come from the same FOV, so split train and test data by `FOVId`, not by cell.

## Sources

- Dataset README, bundled in the Quilt package `aics/hipsc_single_cell_image_dataset`. It is the source for the column definitions, `M6M7_single` vs `M6M7_complete`, and how the labels were made.
- Allen Institute, [hiPS cells during mitosis](https://www.allencell.org/hips-cells-during-mitosis.html). It is the source for the M0–M7 categories, the four-group mapping and the reason for grouping.
- Viana et al., Nature 613, 345–354 (2023), [doi:10.1038/s41586-022-05563-7](https://doi.org/10.1038/s41586-022-05563-7).
- Viana et al., bioRxiv preprint [2020.12.08.415562](https://www.biorxiv.org/content/10.1101/2020.12.08.415562v2), the source for the imaging details, the classifier description and the definition of "roof". It is an earlier version of the paper, so some details may differ from the final publication.
- All counts and volume medians were computed directly from `data/allen/manifest.csv` and `data/allen/downloads/`.
