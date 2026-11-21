from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import napari
import numpy as np
import pandas as pd
import tifffile
from qtpy.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[1]
DOWNLOAD_DIR = ROOT / "data/allen/downloads"
MANIFEST_PATH = ROOT / "data/allen/manifest.csv"
SCALE = (0.108333, 0.108333, 0.108333)  # ZYX microns, from manifest scale_micron

# crop_seg is ZCYX with these channels, from manifest name_dict
CHANNELS = [
    ("dna_segmentation", "blue", True),
    ("membrane_segmentation", "gray", True),
    ("membrane_segmentation_roof", "gray", False),
    ("struct_segmentation", "magenta", True),
    ("struct_segmentation_roof", "magenta", False),
]

STAGES = ("M0", "M1M2", "M3", "M4M5", "M6M7_single")
PHASES = {
    "M0": "Interphase",
    "M1M2": "Prophase",
    "M3": "Early prometaphase",
    "M4M5": "Prometaphase / metaphase",
    "M6M7_single": "Anaphase / telophase / cytokinesis (one daughter)",
    "M6M7_complete": "Anaphase / telophase / cytokinesis (both daughters)",
}


@lru_cache(maxsize=1)
def load_stages():
    df = pd.read_csv(MANIFEST_PATH, usecols=["CellId", "cell_stage"], index_col="CellId")
    return df.cell_stage


def cell_files(stage=None):
    files = sorted(DOWNLOAD_DIR.glob("*.ome.tif"))
    if stage is None:
        return files
    stages = load_stages()
    return [f for f in files if stages.get(int(f.name.split("_")[0])) == stage]


def file_for_cell(cell_id):
    return next(DOWNLOAD_DIR.glob(f"{cell_id}_*.ome.tif"))


def add_cell(viewer, path, translate=(0, 0, 0)):
    stack = tifffile.imread(path)  # (Z, C, Y, X), binary 0/255
    cell_id = path.name.split("_")[0]
    for c, (name, cmap, visible) in enumerate(CHANNELS):
        viewer.add_image(
            stack[:, c],
            name=f"{cell_id} {name}",
            scale=SCALE,
            translate=translate,
            colormap=cmap,
            blending="additive",
            rendering="mip" if name.startswith("struct") else "attenuated_mip",
            opacity=0.4 if name.startswith("membrane") else 1.0,
            visible=visible,
        )


def _row_viewer(files, title, spacing_um=35.0, show=True, frame_um=None):
    """frame_um = (z, y, x) box added as an invisible layer, so rows with the same frame get the same zoom."""
    if not files:
        raise ValueError(f"No downloaded files for {title!r}; valid stages: {list(PHASES)}")
    v = napari.Viewer(ndisplay=3, title=title, show=show)
    for i, f in enumerate(files):
        add_cell(v, f, translate=(0, 0, i * spacing_um))
    if frame_um is not None:
        v.add_points([(0, 0, 0), frame_um], name="frame", opacity=0.0, size=0.1)
    v.reset_view()
    return v


def cell_viewer(cell_id, show=True):
    return _row_viewer([file_for_cell(cell_id)], f"Cell {cell_id}", show=show)


def stage_viewer(stage, n=4, spacing_um=35.0, show=True):
    """The first n downloaded cells of a stage, side by side along X."""
    files = cell_files(stage)[:n]
    return _row_viewer(files, f"{stage} ({len(files)} cells)", spacing_um, show)


def all_stages_viewer(stages=STAGES, spacing_um=35.0, show=True):
    """One cell per stage side by side, mitosis progressing left to right."""
    files = [cell_files(s)[0] for s in stages]
    return _row_viewer(files, " → ".join(stages), spacing_um, show)


def view_cell(cell_id):
    cell_viewer(cell_id)
    napari.run()


def view_stage(stage, n=4, spacing_um=35.0):
    stage_viewer(stage, n, spacing_um)
    napari.run()


def view_all_stages(stages=STAGES, spacing_um=35.0):
    all_stages_viewer(stages, spacing_um)
    napari.run()


def _bbox(img, margin=10):
    ys, xs = np.nonzero(img[..., :3].max(-1))
    if ys.size == 0:
        return 0, img.shape[0], 0, img.shape[1]
    return max(ys.min() - margin, 0), ys.max() + margin, max(xs.min() - margin, 0), xs.max() + margin


def _trim(img, margin=10):
    y0, y1, x0, x1 = _bbox(img, margin)
    return img[y0:y1, x0:x1]


def snapshot(viewer, angles=None, close=True, trim=True):
    """Render the viewer's canvas to an RGBA array; angles = (z, y, x) camera rotation in degrees."""
    if angles is not None:
        viewer.camera.angles = angles
    # napari renders nothing (all-black screenshot) while the window is hidden, so the viewer must be shown
    QApplication.processEvents()
    img = viewer.screenshot(canvas_only=True, flash=False)
    if close:
        viewer.close()
    return _trim(img) if trim else img


def snapshot_stage(stage, n=3, spacing_um=35.0, angles=None):
    return snapshot(stage_viewer(stage, n, spacing_um), angles)


def snapshot_sequence(stages=STAGES, n=3, spacing_um=35.0, angles=None, row_height=3.0):
    """One snapshot row per stage, in mitotic order, all at the same scale, as a matplotlib figure."""
    frame = (20.0, 48.0, (n - 1) * spacing_um + 48.0)  # largest crops are ~20 x 48 x 48 um
    rows = []
    for stage in stages:
        files = cell_files(stage)[:n]
        img = snapshot(_row_viewer(files, stage, spacing_um, frame_um=frame), angles, trim=False)
        rows.append((stage, files, img))

    boxes = np.array([_bbox(img) for _, _, img in rows])
    y0, x0 = boxes[:, [0, 2]].min(0)
    y1, x1 = boxes[:, [1, 3]].max(0)

    fig, axes = plt.subplots(len(stages), 1, figsize=(12, row_height * len(stages)), squeeze=False)
    for ax, (stage, files, img) in zip(axes[:, 0], rows):
        ids = ", ".join(f.name.split("_")[0] for f in files)
        ax.imshow(img[y0:y1, x0:x1])
        ax.set_title(f"{stage}: {PHASES.get(stage, '')}   (cells {ids})", loc="left", fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    # view_all_stages()
    # view_stage("M3", n=4)
    view_cell(230741)
    view_cell(231725)
    view_cell(254284)
