# MitoNet: Mitochondrial Network Morphologies across mitosis

**Fusion and fission drive morphologies. Are there characteristic morphological representations across cell populations? Can we learn them?**
**Can the shape of a cell's mitochondrial network tell you where the cell is in mitosis?**
**What features are most informative? Which information consolidation/learning mechanism (decision trees/MLPs/graphs)?**


This repository turns 3D mitochondrial segmentations of human iPS cells (Allen WTC-11, TOMM20) into skeleton graphs, accounting for imaging/sampling artefacts. It then classifies six cell-cycle stages from them using several kinds of models/feature descriptors:

- hand-crafted network descriptors with a decision tree and an MLP;
- graph neural networks (GCN, GAT, GraphSAGE);
- DeepSets, a control with no message passing;
- Persistent Homology of the 3D skeleton;
- An unsupervised (contrastive) graph encoder.

<p align="center">
  <img src="docs/figures/fig_stage_graphs_3.png" width="92%" alt="Mitochondrial skeleton graphs of three cells">
</p>
<p align="center"><sub>Skeleton graphs of three cells: (A) interphase M0, (B) metaphase M3, (C) a complete dividing pair M6–7.
Red: branches; navy: junctions; orange: tips; grey: mitochondrial surface; blue: nucleus.</sub></p>

---

## Key findings

| Model (test balanced accuracy, chance 0.17) | Full context | Mitochondria only |
|---|---|---|
| Decision tree · descriptors | 0.43 | 0.41 |
| MLP · descriptors | 0.52 | 0.48 ± 0.02 |
| GCN | 0.70 | 0.39 ± 0.05 |
| GAT | **0.78** | 0.50 ± 0.02 |
| MLP · mito descriptors + PH | — | **0.56 ± 0.04** |
| GAT · graph + mito descriptors + PH | — | 0.54 ± 0.01 |
| GraphSAGE · graph + mito descriptors + PH | — | 0.53 ± 0.01 |
| DeepSets (no message passing) · + descriptors + PH | — | 0.52 |

<sub>"Full context" models also see where each node sits relative to the nucleus and cell membrane. "Mitochondria only" models see only mitochondrial features. Values are mean ± s.d. over 3 seeds where shown, otherwise a single run. The two descriptor + PH MLP and GAT rows hold on a second split with different fields of view: 0.57 and 0.53.</sub>

1. **Most of the graph models' accuracy comes from cell geometry.** Without nucleus- and membrane-derived features, the GAT drops from 0.78 to 0.50, the level of a descriptor MLP.
2. **The models use the wiring, but don't need it.** Shuffling node features or removing edges at test time drops the trained models to chance. Yet DeepSets, which never reads an edge, matches the GAT.
3. **Persistent homology adds information that counts can't.** Spacing between mitochondrial pieces and the scale at which loops form give the best mitochondria-only result, on both splits.
4. **The unsupervised embedding finds a weak structure.** It shows an interphase-to-mitosis axis that is not explained by cell size: ARI 0.09 (p = 0.001), linear probe 0.37.

## Do learned representations cluster by stage?

<p align="center"><img src="docs/figures/fig_umap_grid.png" width="100%" alt="UMAP of cell embeddings for eight models"></p>
<p align="center"><sub>UMAP of the cell embeddings from eight trained models, coloured by stage. Titles give two scores on held-out cells: kNN stage agreement (chance 0.17) and the ARI between HDBSCAN clusters and stages.
Only the full-context GAT forms one branch per stage. Every mitochondria-only model, with or without message passing, descriptors or PH, shows only a coarse interphase-to-mitosis gradient.</sub></p>

```bash
python scripts/embed_clusters.py --runs runs/gnn/<run_a> runs/gnn/<run_b> --labels "model A" "model B" --name my_comparison
```

## Persistent homology of the skeleton

A Vietoris–Rips filtration is built on points sampled every 0.5 µm along the 3D skeleton:

- **H0** (connected pieces) measures how far apart the mitochondrial pieces are.
- **H1** (loops) records the scale at which the network closes into loops.

Each cell gets a **62-dimensional** summary: 14 statistics each for H0 and H1, two 16-point Betti curves, and 2 bookkeeping columns (number of points, scale).

<p align="center"><img src="docs/figures/fig_ph.png" width="100%" alt="Rips complex, persistence diagram and Betti-1 curves"></p>
<p align="center"><sub>(a) Skeleton points of one cell, (b–c) the Rips complex at radius 1 and 2 µm, (d) its persistence diagram, (e) median number of loops alive at each radius, by stage.</sub></p>

## Training

<p align="center"><img src="docs/figures/fig_learning_curves.png" width="100%" alt="Learning curves"></p>
<p align="center"><img src="docs/figures/fig_confusion.png" width="100%" alt="Confusion matrices"></p>
<p align="center"><sub>Top: train and validation balanced accuracy per epoch (dotted line: best epoch). Bottom: confusion matrices on the 396 held-out cells.</sub></p>

<details>
<summary><b>Perturbation tests and the unsupervised embedding</b></summary>

<p align="center"><img src="docs/figures/fig_perturb.png" width="100%" alt="Perturbation robustness"></p>
<p align="center"><sub>Test accuracy under node-feature masking, tip removal and random node removal applied at test time.</sub></p>

<p align="center"><img src="docs/figures/fig_ssl_umap.png" width="85%" alt="UMAP of the unsupervised embeddings"></p>
<p align="center"><sub>UMAP of the unsupervised graph embeddings, trained with VICReg plus masked reconstruction on views made by tip removal and feature masking.</sub></p>
</details>

---

## Repository layout

```
mitonet/            library
  graphs/           segmentation -> skeleton -> graph
  node_feats/       per-node features (local, topology, context sets)
  graph_feats/      per-cell descriptors
  nn/               GCN, GAT, GraphSAGE, DeepSets, readouts, ExtrasHead
  topo/ph.py        Vietoris-Rips persistent homology + summaries
  ssl/              views, encoder and losses for the unsupervised model
  learn/            trainer, evaluation (confusion, per-class errors), runtime
scripts/            command-line entry points (below)
configs/learn/      YAML configs for every run and run queue
docs/               data notes, specs, figures
tests/              unit tests
```

## Quick start

```bash
python -m venv .lbp && source .lbp/bin/activate
pip install -r requirements.txt && pip install -e .
```

The data are **not** in this repository. See [docs/DATA.md](docs/DATA.md) to download the Allen hiPSC single-cell dataset into `data/`. The build scripts recreate everything under `outputs/` and `runs/`.

```bash
# 1. graph dataset + frozen FOV-grouped split
python scripts/build_graph_dataset.py --name full --per-stage M0=1500 --n-jobs 8

# 2. persistent-homology features
python scripts/build_ph_features.py --all --name full

# 3. models
python scripts/train_heuristic.py                                   # decision tree + MLP
python scripts/train_gnn.py --config configs/learn/gat.yaml         # also gcn_v2.yaml, sage.yaml
python scripts/train_gnn.py --config configs/learn/sage.yaml \
    --set model.extras=descriptors+ph 'data.node_features=[compact_mito]'

# 4. queues of runs (parallel) and a live terminal tracker
python scripts/run_queue.py --config configs/learn/seeds.yaml --wandb
python scripts/status.py --watch

# 5. unsupervised model
python scripts/build_ssl_dataset.py && python scripts/train_ssl.py && python scripts/eval_ssl.py
```

Every run writes TensorBoard logs, a checkpoint, `metrics.json` and error-analysis CSVs to `runs/`. To view them: `tensorboard --logdir runs`.

## Methods in brief

- **Splits:** frozen, with whole fields of view kept together, so no field contributes cells to both training and test. A second split checks that results don't depend on one particular split.
- **Metric:** balanced accuracy, because the stages are heavily imbalanced; macro-F1, κ, MCC and ROC-AUC are also reported.
- **Information-source ablation:** "mitochondria only" inputs exclude every nucleus- or membrane-derived feature and all coordinates in the cell's frame.
- **Training:** class-weighted loss, cosine schedule with warmup, gradient clipping that adapts to the running gradient norm, early stopping on validation; test cells are scored once.
