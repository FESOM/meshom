"""Depth of the cap-and-petals meshes: GEBCO per cell (for the passage widening), node depth with the floor where
GEBCO has no ocean pixel near a node, and the graded coastal smoothing.

GEBCO: the global GEBCO grid (www.gebco.net), a netCDF file with the variable `elevation` (GEBCO_2024.nc, the
ice-surface grid: ice shelves are land there, so the wet mask's Antarctica ends at the ice front)."""
from pathlib import Path

import numpy as np

from meshom.cappetal.cells import sample_points
from meshom.geo import xyz_to_lonlat
from meshom.mesh import Mesh

CHUNK = 200_000           # elements per chunk of sample points (25 points each: ~120 MB of float64 per chunk)


def gebco_nearest(lon: np.ndarray, lat: np.ndarray, path, variable: str = "elevation",
                  band_rows: int = 1200) -> np.ndarray:
    """(n,) int16 elevation of the nearest GEBCO pixel of each point; the grid read in bands of rows, only the rows
    the points need (longitude periodic, rows clipped at the poles)."""
    import netCDF4

    from meshom.bathymetry import _open_grid

    with netCDF4.Dataset(path) as ds:
        var, glat, glon = _open_grid(ds, variable)
        ny, nx = len(glat), len(glon)
        dlat, dlon = (glat[-1] - glat[0]) / (ny - 1), (glon[-1] - glon[0]) / (nx - 1)
        r = np.clip(np.rint((lat - glat[0]) / dlat), 0, ny - 1).astype(np.int64)
        c = (np.rint((lon - glon[0]) / dlon).astype(np.int64)) % nx
        out = np.zeros(len(lon), np.int16)
        order = np.argsort(r, kind="stable")
        rs = r[order]
        starts = np.arange(0, ny, band_rows)
        cut = np.searchsorted(rs, np.r_[starts, ny])
        for k in range(len(starts)):
            idx = order[cut[k]:cut[k + 1]]
            if not len(idx):
                continue
            r0, r1 = int(r[idx].min()), int(r[idx].max()) + 1
            z = np.asarray(var[r0:r1, :])
            out[idx] = z[r[idx] - r0, c[idx]]
    return out


def cell_depth(points_xyz: np.ndarray, quads: np.ndarray, gebco_path, samples: int = 5) -> np.ndarray:
    """(n,) float: the GEBCO depth (m) of each element, pole-safe: the element sampled at samples x samples points of
    its bilinear map on the sphere (cells.sample_points), each point takes the nearest GEBCO pixel, land (elevation
    >= 0) counted as 0 m, the mean weighted by the map's area density. `quads` may be (n, 3) triangles. The passage
    widening opens the deepest dry cell by this depth."""
    quads = np.asarray(quads, np.int64)
    n = len(quads)
    m = samples * samples
    lon = np.empty(n * m)
    lat = np.empty(n * m)
    w = np.empty((n, m))
    for s0 in range(0, n, CHUNK):
        X, w[s0:s0 + CHUNK] = sample_points(points_xyz, quads[s0:s0 + CHUNK], samples)
        lo, la = xyz_to_lonlat(X.reshape(-1, 3))
        lon[s0 * m:(s0 + len(X)) * m], lat[s0 * m:(s0 + len(X)) * m] = lo, la
    z = gebco_nearest(lon, lat, gebco_path).reshape(n, m)
    del lon, lat
    dep = np.maximum(-z.astype(np.float64), 0.0)
    depth = (dep * w).sum(1) / np.maximum(w.sum(1), 1e-300)
    return depth


def node_depth_floor(mesh, gebco, floor: float, box_factor: float = 2.0) -> tuple[np.ndarray, dict]:
    """meshom.bathymetry.node_depth (mean of GEBCO's ocean pixels in the node's lon-lat box, half-width box_factor x
    half the node's mean edge length), except that a node with no ocean pixel in its box takes the floor, not the
    1/length-weighted mean of its neighbours (node_depth's fill): where GSHHS says water and GEBCO has no ocean
    near (estuaries, tidal flats), the depth is the floor. Then max(depth, floor), as node_depth."""
    from meshom.bathymetry import box_means, node_spacing_m

    lon, lat = xyz_to_lonlat(mesh.points)
    spacing, _, _ = node_spacing_m(mesh)
    r = 0.5 * box_factor * spacing
    ssum, scnt = box_means(lon, lat, r, Path(gebco), "elevation")
    known = scnt > 0
    raw = np.where(known, -ssum / np.maximum(scnt, 1), floor)
    shallow = raw < floor
    depth = np.maximum(raw, floor)
    info = {"source": str(gebco), "variable": "elevation", "min_depth_m": floor, "n_nodes": int(mesh.n_nodes),
            "box_factor": float(box_factor), "rule": "node_depth, no ocean pixel in the box -> the floor",
            "box_half_width_m": {"min": float(r.min()), "median": float(np.median(r)), "max": float(r.max())},
            "cells_per_box_median": float(np.median(scnt[known])) if known.any() else 0.0,
            "n_without_ocean_cell": int((~known).sum()), "fill_rings": 0, "n_fallback": int((~known).sum()),
            "n_raised_to_min_depth": int(shallow.sum()),
            "depth_m": {"min": float(depth.min()), "median": float(np.median(depth)), "max": float(depth.max())}}
    return depth, info


COAST_SMOOTH_SCHEDULE = (5, 4, 3, 3, 2, 2, 1, 1)  # coast_smooth: pass k smooths the nodes within this many edge steps
#                                                   of the mesh coast (graded: more passes nearer the coast)
COAST_SMOOTH_MAX_DEPTH_M = 500.0                   # coast_smooth: only nodes shallower than this (before the passes)
COAST_RING_TABLE = 6                               # coast_smooth's report: rings 0..this, the rest pooled (99)


def coast_rings(mesh: Mesh, edges: np.ndarray, rmax: int) -> np.ndarray:
    """(N,) int: a node's distance to the mesh coast in edge steps (0 = a node on a boundary edge, an edge of one
    element), up to rmax; 99 beyond."""
    E = np.r_[np.c_[mesh.tris, mesh.tris[:, :1]] if mesh.n_tris else np.zeros((0, 4), np.int64), mesh.quads]
    ea = np.concatenate([np.sort(E[:, [a, b]], 1) for a, b in ((0, 1), (1, 2), (2, 3), (3, 0))])
    ea = ea[ea[:, 0] != ea[:, 1]]
    ue, cnt = np.unique(ea, axis=0, return_counts=True)
    ring = np.full(mesh.n_nodes, 99)
    ring[ue[cnt == 1].ravel()] = 0
    for k in range(1, rmax + 1):
        nb = (ring[edges[:, 0]] == k - 1) | (ring[edges[:, 1]] == k - 1)
        c = edges[nb].ravel()
        ring[c[ring[c] == 99]] = k
    return ring


def ring_jumps(d: np.ndarray, edges: np.ndarray, ring: np.ndarray) -> dict:
    """Share (%) of the edges whose end depths differ by a factor above 1.5, by the edge's ring (the smaller of its
    ends'), among the edges of mean depth 50 - 1000 m."""
    di, dj = d[edges[:, 0]], d[edges[:, 1]]
    ratio = np.maximum(di, dj) / np.maximum(np.minimum(di, dj), 1e-9)
    m = 0.5 * (di + dj)
    er = np.minimum(ring[edges[:, 0]], ring[edges[:, 1]])
    s = (m >= 50) & (m < 1000)
    return {str(k): round(float(np.mean(ratio[s & (er == k)] > 1.5) * 100), 1) if (s & (er == k)).any() else None
            for k in list(range(COAST_RING_TABLE + 1)) + [99]}


def coast_smooth_depth(mesh: Mesh, depth: np.ndarray, schedule=COAST_SMOOTH_SCHEDULE,
                 max_depth_m: float = COAST_SMOOTH_MAX_DEPTH_M, keep=()) -> tuple[np.ndarray, dict]:
    """Graded volume-conserving smoothing of the node depth near the mesh coast. The
    nodes shallower than max_depth_m (in the depth given) and within k edge steps of the coast (coast_rings) take one
    pass of meshom.bathymetry.smooth_depth (only edges with both ends in that set exchange water), for each k of
    schedule in turn; the nodes inside a named keep box ({"name", "box": [lon_min, lon_max, lat_min, lat_max]}) are left
    out (their depth unchanged). Returns (depth, record: band nodes, volume change, ring_jumps before / after, the
    largest change and the nodes moved by more than 10 and 50 m, the keep boxes)."""
    from meshom.bathymetry import node_area_m2, node_spacing_m, smooth_depth

    _, e, _ = node_spacing_m(mesh)
    area = node_area_m2(mesh)
    ring = coast_rings(mesh, e, max(COAST_RING_TABLE, max(schedule)))
    d0 = np.asarray(depth, np.float64)
    shallow = d0 < max_depth_m
    out = np.zeros(len(d0), bool)
    krec = []
    if keep:
        lo, la = xyz_to_lonlat(mesh.points / np.linalg.norm(mesh.points, axis=1, keepdims=True))
        for kb in keep:
            b = kb["box"]
            inb = (lo >= b[0]) & (lo <= b[1]) & (la >= b[2]) & (la <= b[3])
            krec.append({"name": kb["name"], "box": [float(x) for x in b], "nodes": int(inb.sum()),
                         "band_nodes": int((inb & (ring <= max(schedule)) & shallow).sum())})
            out |= inb
        shallow = shallow & ~out
    d1 = d0.copy()
    for k in schedule:
        d1 = smooth_depth(d1, e, area, 1, nodes=(ring <= k) & shallow)
    ch = np.abs(d1 - d0)
    rec = dict(schedule=[int(k) for k in schedule], max_depth_m=float(max_depth_m),
               band_nodes=int(((ring <= max(schedule)) & shallow).sum()), nodes=int(len(d0)),
               volume_change_rel=float(area @ d1 / (area @ d0) - 1.0),
               jumps_by_ring_before=ring_jumps(d0, e, ring), jumps_by_ring_after=ring_jumps(d1, e, ring),
               max_change_m=round(float(ch.max()), 1), moved_10m=int((ch > 10).sum()), moved_50m=int((ch > 50).sum()),
               keep=krec)
    return d1, rec
