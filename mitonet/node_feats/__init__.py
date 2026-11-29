"""Node feature constructor: pick feature groups, get one matrix per graph.

    from mitonet.node_feats import build_node_features, edge_features, FEATURE_SETS
    X = build_node_features(nodes, edges, groups=FEATURE_SETS["morpho"], frame=frame)

Groups: local, topology, density, rwse (graph tables only) and context (needs a cell frame from the
masks, see context.cell_frame). Columns are named "<group>__<feature>", so a cached table with every
group can be sliced per experiment with select().
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import context as _ctx
from .morphometrics import GROUPS as _GRAPH_GROUPS

ALL_GROUPS = [*_GRAPH_GROUPS, "context"]
# compact: local + topology + context with near-duplicates removed (|Spearman| > 0.9 on the pilot nodes):
# is_tip / is_junction / is_isolated are functions of degree, piece_nodes ~ piece_len, edge_len_max ~ edge_len_mean,
# radial ~ d_mem_um, dz_nuc ~ height. Loops (on_cycle, piece_cycles) and junction distance are kept on purpose.
COMPACT = [
    # local (6): the node and its branches
    "local:degree", "local:has_self_loop", "local:width_um", "local:edge_len_mean", "local:edge_width_mean",
    "local:tortuosity_mean",
    # topology (6): its place in the piece, loops and junctions
    "topology:piece_len", "topology:piece_cycles", "topology:on_cycle", "topology:betweenness",
    "topology:eccentricity", "topology:dist_to_junction",
    # context (6): where it sits in the cell
    "context:d_nuc_um", "context:d_mem_um", "context:height", "context:axis1", "context:axis2", "context:dr_nuc",
]
FEATURE_SETS = {
    "compact": COMPACT,
    "compact_mito": [c for c in COMPACT if not c.startswith("context:")],  # 12: no nucleus / membrane information
    "degree_only": ["local:degree"],            # sanity floor: topology-blind except degree
    "local": ["local"],
    "graph": ["local", "topology", "density"],  # needs only the graph
    "morpho": ["local", "topology", "density", "context"],
    "morpho_pe": ["local", "topology", "density", "context", "rwse"],
}


def build_node_features(nodes: pd.DataFrame, edges: pd.DataFrame, groups=ALL_GROUPS, frame: dict | None = None) -> pd.DataFrame:
    parts = []
    for g in dict.fromkeys(s.split(":")[0] for s in expand(groups)):
        if g == "context":
            if frame is None:
                raise ValueError("group 'context' needs frame=context.cell_frame(masks, vox)")
            df = _ctx.context(nodes, frame)
        else:
            df = _GRAPH_GROUPS[g](nodes, edges)
        parts.append(df.add_prefix(f"{g}__"))
    out = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=nodes.index)
    return select(out, groups)


def expand(groups) -> list[str]:
    """Replace named feature sets (e.g. "compact", "morpho") by their entries."""
    out = []
    for s in groups:
        if s in FEATURE_SETS and FEATURE_SETS[s] != [s]:  # "local" -> ["local"] is a group, not a set to expand
            out += expand(FEATURE_SETS[s])
        else:
            out.append(s)
    return out


def select(table: pd.DataFrame, groups) -> pd.DataFrame:
    """Columns for a list like ["local", "topology:betweenness", "compact"] (group, group:feature or set name)."""
    cols = []
    for s in expand(groups):
        g, _, f = s.partition(":")
        cols += [c for c in table.columns if c == f"{g}__{f}" or (not f and c.startswith(f"{g}__"))]
    return table[list(dict.fromkeys(cols))]


def edge_features(edges: pd.DataFrame) -> np.ndarray:
    """log1p length, mean width, tortuosity (1 for self-loops), self-loop flag."""
    loop = (edges.u == edges.v).to_numpy()
    w = edges.mean_width_um.to_numpy(float)
    return np.c_[np.log1p(edges.length_um.to_numpy()), np.where(np.isfinite(w), w, np.nanmedian(w) if len(w) else 0),
                 np.where(loop, 1.0, edges.tortuosity.fillna(1.0).to_numpy()), loop].astype(np.float32)
