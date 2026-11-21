"""Interactive 3D viewer for the LBP datasets (napari + magicgui side panels).

Usage (from the repo root, on your Mac -- napari opens a window):

    python scripts/view_cells.py
    python scripts/view_cells.py --manifest data/allen/manifest_subset.csv --data-root data/allen
    python scripts/view_cells.py --nellie data/nellie/yeast_3d_mitochondria.ome.tif
    python scripts/view_cells.py --cell-id 12345          # preselect an Allen cell

Two dock widgets:

  Allen cells  -- filter by cell stage, pick a CellId (only cells whose crop exists
                  on disk are listed), choose image type (crop_seg / crop_raw) and
                  channels, rendering, contrast, opacity, and an optional skeleton overlay.
  Nellie movie -- load the 3D+time yeast movie (time slider appears under the canvas),
                  choose rendering/colormap/gamma, and overlay a rough skeleton of the
                  current frame.

The skeleton overlays here use plain scikit-image (fill holes -> skeletonize). They are
only a quick look, NOT the mitonet preprocessing (no spur pruning or junction merging).
"""


import argparse
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_ALLEN_VOXEL_UM = 0.108  # value used by the Allen cvapipe_analysis code for these crops
CHANNEL_COLORMAPS = ["green", "magenta", "cyan", "yellow", "red", "blue"]
RENDERINGS = ["mip", "attenuated_mip", "translucent", "iso", "additive", "minip", "average"]


# ----------------------------------------------------------------------------- data access
def load_manifest(manifest: Path, data_root: Path) -> pd.DataFrame:
    """Read the Allen manifest and keep only cells with at least one crop present locally."""
    df = pd.read_csv(manifest, low_memory=False)
    if "CellId" not in df.columns:
        raise ValueError(f"{manifest} has no CellId column")
    df = df.set_index("CellId")
    if "structure_name" in df.columns and (df.structure_name == "TOMM20").any():
        df = df[df.structure_name == "TOMM20"]
    has_any = np.zeros(len(df), bool)
    for col in ("crop_seg", "crop_raw"):
        if col in df.columns:
            present = df[col].astype(str).map(lambda p: (data_root / p).exists())
            df[f"_{col}_local"] = present
            has_any |= present.to_numpy()
    return df[has_any]


@lru_cache(maxsize=64)
def _bioimage(path: str):
    import bioio

    return bioio.BioImage(path)


def channel_names(path: Path) -> list[str]:
    img = _bioimage(str(path))
    names = list(img.channel_names or [])
    return names or [f"C{i}" for i in range(img.dims.C)]


def voxel_size_zyx(path: Path) -> tuple[float, float, float]:
    pps = _bioimage(str(path)).physical_pixel_sizes
    vals = (pps.Z, pps.Y, pps.X)
    if any(v is None or v <= 0 for v in vals):
        warnings.warn(f"{path.name}: no physical pixel size in metadata; using {DEFAULT_ALLEN_VOXEL_UM} um")
        return (DEFAULT_ALLEN_VOXEL_UM,) * 3
    return tuple(float(v) for v in vals)


def read_channel(path: Path, channel: str) -> np.ndarray:
    img = _bioimage(str(path))
    idx = channel_names(path).index(channel)
    return np.asarray(img.get_image_data("ZYX", C=idx, T=0))


def skeleton_points(mask: np.ndarray, scale: tuple[float, float, float]) -> np.ndarray:
    """Quick-look skeleton as an (n, 3) array of physical coordinates (um)."""
    from scipy import ndimage as ndi
    from skimage.morphology import skeletonize

    skel = skeletonize(ndi.binary_fill_holes(mask > 0))
    return np.argwhere(skel) * np.asarray(scale)


def load_nellie(path: Path) -> tuple[np.ndarray, tuple[float, float, float], float]:
    """Return (movie TZYX, voxel size zyx in um, frame interval in s) from an OME-TIFF."""
    import xml.etree.ElementTree as ET

    import tifffile

    with tifffile.TiffFile(path) as tf:
        movie = tf.asarray()
        xml = tf.ome_metadata
    dz = dy = dx = 1.0
    dt = 1.0
    if xml:
        pix = next(el for el in ET.fromstring(xml).iter() if el.tag.endswith("Pixels"))
        dx = float(pix.get("PhysicalSizeX", 1.0))
        dy = float(pix.get("PhysicalSizeY", 1.0))
        dz = float(pix.get("PhysicalSizeZ", 1.0))
        dt = float(pix.get("TimeIncrement", 1.0))
    if movie.ndim == 3:  # single timepoint
        movie = movie[None]
    return movie, (dz, dy, dx), dt


# ----------------------------------------------------------------------------- widgets
def make_allen_widget(viewer, df: pd.DataFrame, data_root: Path, preselect: int | None = None):
    from magicgui import magicgui

    stages = ["all"] + (sorted(df.cell_stage.dropna().astype(str).unique()) if "cell_stage" in df.columns else [])

    def _cells(widget=None):
        stage = allen.stage.value if _state.get("built") else "all"
        sub = df if stage == "all" or "cell_stage" not in df.columns else df[df.cell_stage.astype(str) == stage]
        return [int(c) for c in sub.index]

    def _image_types(widget=None):
        if not _state.get("built") or allen.cell_id.value not in df.index:
            return ["crop_seg", "crop_raw"]
        row = df.loc[allen.cell_id.value]
        return [c for c in ("crop_seg", "crop_raw") if row.get(f"_{c}_local", False)] or ["crop_seg"]

    def _path():
        row = df.loc[allen.cell_id.value]
        return data_root / str(row[allen.image.value])

    def _channels(widget=None):
        if not _state.get("built") or allen.cell_id.value not in df.index:
            return []
        try:
            return channel_names(_path())
        except Exception as exc:  # unreadable file: show nothing rather than crash the GUI
            warnings.warn(f"cannot read channels: {exc}")
            return []

    _state = {}

    @magicgui(
        call_button="Load cell",
        stage={"choices": stages, "label": "cell stage"},
        cell_id={"choices": _cells, "label": "CellId"},
        image={"choices": _image_types, "label": "image"},
        channels={"choices": _channels, "widget_type": "Select", "label": "channels"},
        rendering={"choices": RENDERINGS},
        as_labels={"label": "segmentations as labels"},
        opacity={"widget_type": "FloatSlider", "min": 0.05, "max": 1.0, "step": 0.05},
        gamma={"widget_type": "FloatSlider", "min": 0.2, "max": 2.0, "step": 0.05},
        skeleton_of={"choices": _channels, "label": "skeleton of"},
        show_skeleton={"label": "overlay skeleton"},
        clear={"label": "clear previous cell"},
    )
    def allen(
        stage: str = "all",
        cell_id: int = None,
        image: str = "crop_seg",
        channels: list = (),
        rendering: str = "mip",
        as_labels: bool = False,
        opacity: float = 0.8,
        gamma: float = 1.0,
        show_skeleton: bool = False,
        skeleton_of: str = None,
        clear: bool = True,
    ):
        if cell_id is None:
            return
        path = data_root / str(df.loc[cell_id, image])
        scale = voxel_size_zyx(path)
        if clear:
            for layer in [l for l in viewer.layers if l.metadata.get("source") == "allen"]:
                viewer.layers.remove(layer)
        chosen = list(channels) or channel_names(path)[:1]
        for k, ch in enumerate(chosen):
            data = read_channel(path, ch)
            name = f"{cell_id} {image}:{ch}"
            meta = {"source": "allen", "cell_id": cell_id, "path": str(path)}
            if as_labels and image == "crop_seg":
                viewer.add_labels((data > 0).astype(np.uint8) * (k + 1), scale=scale, name=name, opacity=opacity, metadata=meta)
            else:
                viewer.add_image(
                    data, scale=scale, name=name, rendering=rendering, opacity=opacity, gamma=gamma,
                    colormap=CHANNEL_COLORMAPS[k % len(CHANNEL_COLORMAPS)], blending="additive", metadata=meta,
                )
        if show_skeleton and skeleton_of:
            pts = skeleton_points(read_channel(path, skeleton_of), scale)
            viewer.add_points(pts, size=min(scale) * 1.5, face_color="yellow", border_width=0,
                              name=f"{cell_id} skeleton:{skeleton_of}", metadata={"source": "allen"})
        info = df.loc[cell_id]
        viewer.text_overlay.visible = True
        viewer.text_overlay.text = " | ".join(
            f"{k}={info[k]}" for k in ("cell_stage", "FOVId", "structure_name") if k in info.index
        ) + f" | voxel={scale} um"
        viewer.reset_view()

    _state["built"] = True
    def _on_stage(_):
        allen.cell_id.reset_choices()
        if allen.cell_id.value is None:
            ids = [c for c in allen.cell_id.choices if c is not None]
            if ids:
                allen.cell_id.value = ids[0]

    allen.stage.changed.connect(_on_stage)
    allen.cell_id.changed.connect(lambda _: (allen.image.reset_choices(), allen.channels.reset_choices(), allen.skeleton_of.reset_choices()))
    allen.image.changed.connect(lambda _: (allen.channels.reset_choices(), allen.skeleton_of.reset_choices()))
    allen.cell_id.reset_choices()
    if preselect is not None and preselect in df.index:
        allen.cell_id.value = preselect
    elif len(df):
        allen.cell_id.value = int(df.index[0])
    allen.image.reset_choices()
    allen.channels.reset_choices()
    allen.skeleton_of.reset_choices()
    return allen


def make_nellie_widget(viewer, default_path: Path):
    from magicgui import magicgui

    @magicgui(
        call_button="Load movie",
        path={"label": "OME-TIFF", "filter": "*.tif *.tiff"},
        rendering={"choices": RENDERINGS},
        colormap={"choices": ["magma", "inferno", "gray", "green", "viridis", "turbo"]},
        gamma={"widget_type": "FloatSlider", "min": 0.2, "max": 2.0, "step": 0.05},
        isotropic_display={"label": "true z spacing"},
    )
    def nellie(
        path: Path = default_path,
        rendering: str = "attenuated_mip",
        colormap: str = "magma",
        gamma: float = 0.8,
        isotropic_display: bool = True,
    ):
        movie, (dz, dy, dx), dt = load_nellie(Path(path))
        for layer in [l for l in viewer.layers if l.metadata.get("source") == "nellie"]:
            viewer.layers.remove(layer)
        scale = (dt, dz, dy, dx) if isotropic_display else (dt, dx, dy, dx)
        viewer.add_image(movie, scale=scale, name=Path(path).name, rendering=rendering, colormap=colormap,
                         gamma=gamma, metadata={"source": "nellie", "dt": dt, "voxel": (dz, dy, dx)})
        viewer.dims.axis_labels = ("t (s)", "z", "y", "x")
        viewer.text_overlay.visible = True
        viewer.text_overlay.text = f"{movie.shape} TZYX | dt={dt:.2f}s | voxel=({dz}, {dy}, {dx}) um"
        viewer.reset_view()

    @magicgui(
        call_button="Skeleton of current frame",
        threshold={"choices": ["otsu", "li", "triangle"]},
        smooth_um={"widget_type": "FloatSlider", "min": 0.0, "max": 0.3, "step": 0.02, "label": "smooth sigma (um)"},
        background_um={"widget_type": "FloatSlider", "min": 0.3, "max": 3.0, "step": 0.1, "label": "background sigma (um)"},
        min_voxels={"min": 0, "max": 500, "label": "min object size (voxels)"},
        show_mask={"label": "also show mask"},
    )
    def nellie_skeleton(threshold: str = "otsu", smooth_um: float = 0.1, background_um: float = 1.0,
                        min_voxels: int = 20, show_mask: bool = False):
        from napari.layers import Image
        from scipy import ndimage as ndi
        from skimage import filters

        layers = [l for l in viewer.layers if l.metadata.get("source") == "nellie" and isinstance(l, Image)]
        if not layers:
            return
        layer = layers[0]
        t = int(viewer.dims.current_step[0])
        dz, dy, dx = layer.metadata["voxel"]
        frame = np.asarray(layer.data[t]).astype(float)
        # The raw movie has low SNR (median ~103, 99th percentile ~115 on frame 23), so a global
        # threshold on raw intensities marks about half of all voxels. Smooth, subtract a broad
        # background, then threshold.
        vox = np.array([dz, dy, dx])
        smooth = ndi.gaussian_filter(frame, smooth_um / vox) if smooth_um > 0 else frame
        detail = smooth - ndi.gaussian_filter(frame, background_um / vox)
        thr = {"otsu": filters.threshold_otsu, "li": filters.threshold_li, "triangle": filters.threshold_triangle}[threshold](detail)
        mask = detail > thr
        if min_voxels > 0:
            lab, n = ndi.label(mask)
            sizes = np.bincount(lab.ravel())
            keep = sizes >= min_voxels
            keep[0] = False
            mask = keep[lab]
        for old in [l for l in viewer.layers if l.metadata.get("source") == "nellie-skel"]:
            viewer.layers.remove(old)
        pts = skeleton_points(mask, (dz, dy, dx))
        pts = np.column_stack([np.full(len(pts), t * layer.metadata["dt"]), pts])  # 4D points: (t, z, y, x)
        viewer.add_points(pts, size=0.1, face_color="cyan", border_width=0,
                          name=f"skeleton t={t} ({threshold})", metadata={"source": "nellie-skel"})
        if show_mask:
            dt = layer.metadata["dt"]  # a single-timepoint 4D layer, so it only shows at frame t
            viewer.add_labels(mask[None].astype(np.uint8), scale=(dt, dz, dy, dx), translate=(t * dt, 0, 0, 0), opacity=0.3,
                              name=f"mask t={t}", metadata={"source": "nellie-skel"})

    return nellie, nellie_skeleton


# ----------------------------------------------------------------------------- main
def build_viewer(manifest: Path | None, data_root: Path, nellie_path: Path, cell_id: int | None = None, show: bool = True):
    import napari

    viewer = napari.Viewer(ndisplay=3, title="LBP mitochondria viewer", show=show)
    if manifest is not None and manifest.exists():
        df = load_manifest(manifest, data_root)
        if len(df):
            viewer.window.add_dock_widget(make_allen_widget(viewer, df, data_root, cell_id), name="Allen cells", area="right")
        else:
            warnings.warn(f"no crops from {manifest} found under {data_root}; Allen panel disabled")
    else:
        warnings.warn("no Allen manifest found; Allen panel disabled (see docs/DATA.md)")
    nellie, nellie_skel = make_nellie_widget(viewer, nellie_path)
    viewer.window.add_dock_widget(nellie, name="Nellie movie", area="right")
    viewer.window.add_dock_widget(nellie_skel, name="Nellie skeleton", area="right")
    return viewer


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=None, help="Allen manifest CSV (default: manifest_subset.csv, else manifest.csv)")
    ap.add_argument("--data-root", type=Path, default=Path("data/allen"), help="folder the crop_seg/crop_raw paths are relative to")
    ap.add_argument("--nellie", type=Path, default=Path("data/nellie/yeast_3d_mitochondria.ome.tif"))
    ap.add_argument("--cell-id", type=int, default=None)
    args = ap.parse_args()
    manifest = args.manifest
    if manifest is None:
        for cand in ("manifest_subset.csv", "manifest.csv"):
            if (args.data_root / cand).exists():
                manifest = args.data_root / cand
                break
    build_viewer(manifest, args.data_root, args.nellie, args.cell_id)
    import napari

    napari.run()


if __name__ == "__main__":
    main()
