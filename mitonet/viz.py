"""3D cell visualizer: faded membrane, nucleus and mitochondrial surface with the skeleton graph in bold.

    from mitonet.viz import show_cell
    img, stats = show_cell(231131)                       # native resolution, 26-connectivity
    img, stats = show_cell(231131, k=2.0, conn=6)        # any sweep setting
    show_cell(231131, interactive=True)                  # rotatable window / notebook widget

Skeleton is drawn before spur pruning; junction (degree >= 3) and tip (degree 1) nodes after merging
and pruning, i.e. exactly the graph the models see.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

EDGE, JUNC, TIP, SURF, NUC = "#e0262f", "#1d3557", "#f4a261", "#b9c2c4", "#7f8fb8"
ROOT = Path(__file__).resolve().parents[1]


def surface(mask: np.ndarray, vox: float, target_faces: int, step: int = 1):
    """Marching cubes (padded) -> decimated triangle mesh in um. Returns verts (n,3) zyx um, faces (m,3)."""
    import pyvista as pv
    from skimage.measure import marching_cubes

    if not mask.any():
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    v, f, _, _ = marching_cubes(np.pad(mask, 1).astype(np.float32), 0.5, step_size=step)
    v = (v - 1) * vox
    mesh = pv.PolyData(v, np.c_[np.full(len(f), 3), f].ravel())
    if mesh.n_cells > target_faces:
        mesh = mesh.decimate(1 - target_faces / mesh.n_cells)
    return np.asarray(mesh.points), mesh.faces.reshape(-1, 4)[:, 1:]


def skeleton_paths(mask: np.ndarray, vox: float) -> list[np.ndarray]:
    import skan

    from . import preprocess as pp

    sk = pp.skeletonize_mask(mask)
    if not sk.any():
        return []
    s = skan.Skeleton(sk, spacing=vox)
    return [s.path_coordinates(i) * vox for i in range(s.n_paths)]


def find_tif(cell_id: int, downloads: str | Path | None = None) -> Path:
    if downloads is None:
        import yaml

        downloads = ROOT / yaml.safe_load(open(ROOT / "configs/sweep.yaml"))["paths"]["downloads"]
    hits = list(Path(downloads).glob(f"{int(cell_id)}_*.ome.tif"))
    if not hits:
        raise FileNotFoundError(f"no segmentation TIFF for cell {cell_id} in {downloads}")
    return hits[0]


def show_cell(cell_id: int, k: float = 1.0, conn: int = 26, path: str | Path | None = None, *,
              interactive: bool = False, size=(1200, 900), half_um: float | None = 18.5,
              view=(0.55, -0.8, 0.75), show_membrane: bool = True, show_nucleus: bool = True,
              min_tip_length_um: float = 0.5, junction_radius_um: float = 0.3):
    """Render one cell at blur k (x native resolution) and connectivity conn.

    Returns (image [H, W, 3] uint8, stats dict). half_um fixes the scale (half the view height in um,
    same for every cell); None fits the cell. interactive=True opens a rotatable plot instead (in a
    notebook this needs `pip install 'pyvista[jupyter]'`) and returns (None, stats).
    """
    import pyvista as pv

    from . import components as cp
    from . import degrade as dg
    from . import preprocess as pp
    from .io import load_allen_crop_seg

    vox = dg.VOXEL_UM
    masks, _ = load_allen_crop_seg(path or find_tif(cell_id), return_all=True)
    box = ndi.find_objects(masks["membrane"].astype(np.int8))[0]
    box = tuple(slice(max(b.start - 2, 0), b.stop + 2) for b in box)
    native_v = float(ndi.binary_fill_holes(masks["struct"]).sum()) * vox ** 3
    lab, vout = dg.degrade_mask(masks["struct"][box], vox, dg.Setting(k=k, conn=conn))
    mask = lab > 0
    g = pp.graph_from_mask(mask, vout, min_tip_length_um, junction_radius_um, labels=lab)
    m, nodes, _ = cp.graph_tables(g, float(mask.sum()) * vout ** 3)

    def poly(v, f):  # (z, y, x) um -> (x, -y, z)
        return pv.PolyData(v[:, [2, 1, 0]] * [1, -1, 1], np.c_[np.full(len(f), 3), f].ravel())

    p = pv.Plotter(off_screen=not interactive, window_size=size)
    p.set_background("white")
    if show_membrane:
        mv, mf = surface(masks["membrane"][box], vox, 8000, step=2)
        p.add_mesh(poly(mv, mf), color="#c9d3d6", opacity=0.08, style="wireframe", line_width=0.5)
    if show_nucleus:
        dv, df = surface(masks["dna"][box], vox, 6000, step=2)
        p.add_mesh(poly(dv, df), color=NUC, opacity=0.12, smooth_shading=True)
    sv, sf = surface(mask, vout, 60000)
    p.add_mesh(poly(sv, sf), color=SURF, opacity=0.13, smooth_shading=True)
    for path_um in skeleton_paths(mask, vout):
        if len(path_um) > 1:
            p.add_mesh(pv.lines_from_points(path_um[:, [2, 1, 0]] * [1, -1, 1]), color=EDGE, line_width=5,
                       render_lines_as_tubes=True)
    pos = g.pos[:, [2, 1, 0]] * [1, -1, 1]
    deg = nodes.degree.to_numpy()
    for sel, col, r in [(deg >= 3, JUNC, 15), (deg == 1, TIP, 12)]:
        if sel.any():
            p.add_points(pos[sel], color=col, point_size=r, render_points_as_spheres=True)

    centre = np.array([n * vox for n in masks["membrane"][box].shape])[[2, 1, 0]] * [1, -1, 1] / 2
    d = np.asarray(view, float)
    d /= np.linalg.norm(d)
    p.enable_parallel_projection()
    p.camera.focal_point = centre
    p.camera.position = centre + 60 * d
    p.camera.up = (0, 0, 1)
    if half_um is not None:
        p.camera.parallel_scale = half_um
    else:
        p.reset_camera()

    stats = {"cell_id": int(cell_id), "k": k, "conn": conn, "n_comp": int(lab.max()),
             "V_mito_um3": float(mask.sum()) * vout ** 3, "V_native_um3": native_v, **m}
    if interactive:
        p.show()
        return None, stats
    img = p.screenshot(return_img=True)
    p.close()
    return img, stats


def show_grid(cell_id: int, ks=(1.0, 1.4, 2.0), conns=(6, 18, 26), panel=(600, 450), **kw):
    """Matplotlib figure of one cell across blur (rows) x connectivity (columns), same scale everywhere."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(ks), len(conns), figsize=(3.2 * len(conns), 2.5 * len(ks)), squeeze=False)
    for i, k in enumerate(ks):
        for j, c in enumerate(conns):
            img, s = show_cell(cell_id, k, c, size=panel, **kw)
            ax = axes[i, j]
            ax.imshow(img)
            ax.set_axis_off()
            ax.set_title(f"k={k:g}, conn={c}: {s['n_comp']} pieces, {s['n_junction']} junc., {s['cycle_rank']} cycles",
                         fontsize=7)
    fig.tight_layout()
    return fig
