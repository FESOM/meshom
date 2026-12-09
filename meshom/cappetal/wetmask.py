"""Wet mask of a cap-and-petals mesh from the GSHHS coastline.

The rule (two parameters):

1. Land or water from GSHHS: a cell is land if GSHHS land covers more than HALF (0.5) of its area. Land = GSHHS `f`
   level 1 (continents and islands; lakes, level 2, count as land: only the level-1 outlines are used) plus level 5
   (Antarctica to the ice front, as GEBCO's ice-surface grid; level 6 lies inside level 5).
2. Islands kept by a criterion: a GSHHS polygon (an island; the pieces of one polygon split at the antimeridian count
   as one) whose area (the shapefile's `area`, km2) is at least ISLAND_FRAC (0.25) of the area of the cell it covers
   most keeps that cell as land, even if the cell holds less than half land. Per island: ten skerries of 3 % each do
   not make a land cell together. Smaller islands go under water.

How the land fraction is measured (pole-safe, an area fraction on the sphere): each cell is sampled at SAMPLES x
SAMPLES points of its bilinear map on the sphere (cells.sample_points: corner unit vectors blended and normalised,
weights = the map's area density), each point labelled by an exact point-in-polygon test against the GSHHS polygons
(label_points), the fraction = the weighted share of land points. Cells whose lon-lat box (padded by one tile) holds
no GSHHS edge are pure land or pure water: one test at the centre. The point-in-polygon test (crossing number,
polygons in lon-lat as GSHHS gives them): a tile index of TILE_DEG; the label of every tile centre by a sweep along its
row from a north-going ray at the row's first tile; a point's label from its tile centre's along an L-shaped path
(along the centre's latitude, then along the point's longitude) that stays inside the tile, so only the tile's edges
are tested. Polygons of one level are disjoint, so the parity per polygon fixes the label.

Interfaces: Land(gshhs_dir); land_cover(mesh, land) -> cover dict; gshhs_wet(cover) -> (wet, record);
node_depth_floor (node depth where GEBCO has no ocean pixel near a node: the floor, not neighbours' depth).
GSHHS: the shapefiles of GSHHG (www.soest.hawaii.edu/pwessel/gshhg/), `<gshhs_dir>/<res>/GSHHS_<res>_<level>.shp`.
"""
import time
from pathlib import Path

import numpy as np
from numba import njit, prange

from meshom.cappetal.cells import cell_km2

HALF = 0.5             # land if the GSHHS land fraction of the cell is > HALF
ISLAND_FRAC = 0.25     # an island of at least this share of the area of the cell it covers most keeps that cell
SAMPLES = 16           # sample points per cell side for cells that hold a coastline (256 per cell)
TILE_DEG = 0.05        # tile of the point-in-polygon index
OX, OY = 1.37e-7, 2.71e-7   # tile centres off the micro-degree lattice of GSHHS vertices (no vertex on a test line)
CHUNK = 20_000         # coastal cells per chunk of sample points


# ---------------------------------------------------------------------------------------------- GSHHS polygons

def _patch_ring(sid: str, level: str, p: np.ndarray) -> np.ndarray:
    """GSHHS f L5 '4-E' (East Antarctica, 0-180 E) is written with its closure along the pole broken: vertices 0, 1
    and the closing vertex carry lon 0 where the closure needs (180, -77.8725), (180, -90) (the other piece '4-W' and
    level 6 '5-E' have it right: down the cut meridian, along -90, up the other cut meridian). Left as it is, the ring
    closes with a chord from (180, -77.87) to (0, -69.59) and leaves the Ross Ice Shelf outside the land."""
    if level == "L5" and sid == "4-E":
        assert np.allclose(p[0], (0.0, -69.5863)) and np.allclose(p[1], (0.0, -90.0)) and \
            np.allclose(p[2], (0.0, -90.0)) and np.allclose(p[3], (0.0, -69.5863)) and \
            np.allclose(p[-2], (180.0, -77.8725)) and np.allclose(p[-1], (0.0, -69.5863)), "4-E pattern changed"
        p = p.copy()
        p[0] = p[-1] = (180.0, -77.8725)
        p[1] = (180.0, -90.0)
    return p


def load_polygons(gshhs_dir, res: str = "f", levels=("L1", "L5")) -> dict:
    """The GSHHS polygons of `levels` as edges per level: {level: dict(x1, y1, x2, y2 (float64, lon-lat degrees),
    lab (int32: the group of the edge's polygon))}, and the groups: one per GSHHS polygon id (pieces split at the
    antimeridian, 'id-E' / 'id-W', are one group): gid (str), level, area_km2 (the shapefile's area), the lon-lat box
    (lon0, lon1, lat0, lat1) of all its pieces; rings: per group the list of its rings (k, 2)."""
    import shapefile

    groups, gindex, rings = [], {}, []
    edges = {}
    for lvl in levels:
        r = shapefile.Reader(str(Path(gshhs_dir) / res / f"GSHHS_{res}_{lvl}.shp"))
        fields = [f[0] for f in r.fields[1:]]
        i_id, i_area = fields.index("id"), fields.index("area")
        X1, Y1, X2, Y2, LB = [], [], [], [], []
        for sr in r.iterShapeRecords():
            sid = str(sr.record[i_id])
            base = sid.split("-")[0]
            key = (lvl, base)
            if key not in gindex:
                gindex[key] = len(groups)
                groups.append({"gid": base, "level": lvl, "area_km2": float(sr.record[i_area]),
                               "box": [np.inf, -np.inf, np.inf, -np.inf]})
                rings.append([])
            g = gindex[key]
            p = _patch_ring(sid, lvl, np.asarray(sr.shape.points, np.float64))
            if not np.allclose(p[0], p[-1]):
                p = np.vstack([p, p[:1]])
            b = groups[g]["box"]
            b[0], b[1] = min(b[0], p[:, 0].min()), max(b[1], p[:, 0].max())
            b[2], b[3] = min(b[2], p[:, 1].min()), max(b[3], p[:, 1].max())
            rings[g].append(p)
            a, c = p[:-1], p[1:]
            keep = np.any(a != c, axis=1)
            X1.append(a[keep, 0]), Y1.append(a[keep, 1]), X2.append(c[keep, 0]), Y2.append(c[keep, 1])
            LB.append(np.full(int(keep.sum()), g, np.int32))
        edges[lvl] = dict(x1=np.concatenate(X1), y1=np.concatenate(Y1), x2=np.concatenate(X2), y2=np.concatenate(Y2),
                          lab=np.concatenate(LB))
    return {"edges": edges, "groups": groups, "rings": rings, "res": res, "levels": list(levels)}


# ---------------------------------------------------------------------------------------------- point in polygon

@njit(cache=True)
def _tile(v, lo, d, n):
    k = int(np.floor((v - lo) / d))
    return min(max(k, 0), n - 1)


@njit(cache=True)
def _tile_lists(x1, y1, x2, y2, d, nx, ny):
    """CSR (ptr, idx) of the edges per tile (row-major j * nx + i), an edge in every tile its lon-lat box touches."""
    cnt = np.zeros(nx * ny + 1, np.int64)
    for e in range(len(x1)):
        i0, i1 = _tile(min(x1[e], x2[e]), -180.0, d, nx), _tile(max(x1[e], x2[e]), -180.0, d, nx)
        j0, j1 = _tile(min(y1[e], y2[e]), -90.0, d, ny), _tile(max(y1[e], y2[e]), -90.0, d, ny)
        for j in range(j0, j1 + 1):
            for i in range(i0, i1 + 1):
                cnt[j * nx + i + 1] += 1
    ptr = np.cumsum(cnt)
    pos = ptr[:-1].copy()
    idx = np.empty(ptr[-1], np.int32)
    for e in range(len(x1)):
        i0, i1 = _tile(min(x1[e], x2[e]), -180.0, d, nx), _tile(max(x1[e], x2[e]), -180.0, d, nx)
        j0, j1 = _tile(min(y1[e], y2[e]), -90.0, d, ny), _tile(max(y1[e], y2[e]), -90.0, d, ny)
        for j in range(j0, j1 + 1):
            for i in range(i0, i1 + 1):
                t = j * nx + i
                idx[pos[t]] = e
                pos[t] += 1
    return ptr, idx


@njit(parallel=True, cache=True)
def _row_labels(x1, y1, x2, y2, lab, ptr, idx, start, d, nx, ny):
    """Label of every tile centre: per row, the crossings of the line y = yc with the edges (counted once, in the tile
    _tile gives the crossing: the same function that filed the edge in the tiles of its box, so a vertical edge on a
    tile border, as Antarctica's cut at lon 0, is not lost to rounding), swept east from the row's first centre whose
    label is `start[j]`."""
    ref = np.empty((ny, nx), np.int32)
    for j in prange(ny):
        yc = -90.0 + (j + 0.5) * d + OY
        m = 0
        for i in range(nx):
            t = j * nx + i
            for q in range(ptr[t], ptr[t + 1]):
                e = idx[q]
                if (y1[e] > yc) != (y2[e] > yc):
                    xc = x1[e] + (yc - y1[e]) * (x2[e] - x1[e]) / (y2[e] - y1[e])
                    if _tile(xc, -180.0, d, nx) == i:  # the tile the edge lists hold it in (not -180 + i d: rounding)
                        m += 1
        xs = np.empty(m)
        ps = np.empty(m, np.int32)
        m = 0
        for i in range(nx):
            t = j * nx + i
            for q in range(ptr[t], ptr[t + 1]):
                e = idx[q]
                if (y1[e] > yc) != (y2[e] > yc):
                    xc = x1[e] + (yc - y1[e]) * (x2[e] - x1[e]) / (y2[e] - y1[e])
                    if _tile(xc, -180.0, d, nx) == i:  # the tile the edge lists hold it in (not -180 + i d: rounding)
                        xs[m] = xc
                        ps[m] = lab[e]
                        m += 1
        order = np.argsort(xs)
        cur = start[j]
        k = 0
        x0 = -180.0 + 0.5 * d + OX
        while k < m and xs[order[k]] < x0:
            k += 1
        ref[j, 0] = cur
        for i in range(1, nx):
            xc = -180.0 + (i + 0.5) * d + OX
            while k < m and xs[order[k]] < xc:
                p = ps[order[k]]
                cur = -1 if cur == p else p
                k += 1
            ref[j, i] = cur
    return ref


@njit(parallel=True, cache=True)
def _label(lon, lat, x1, y1, x2, y2, lab, ptr, idx, ref, d, nx, ny):
    """Label (group, -1 = none) of each point: its tile centre's label, flipped by the crossings of the L-path centre
    -> (lon, lat) along the centre's latitude, then the point's longitude. Polygons are disjoint, so: the crossings of
    the centre's own polygon flip in or out of it; any other polygon crossed an odd number of times is the one the
    point lies in (XOR of the labels + 1: polygons crossed an even number of times cancel)."""
    out = np.empty(len(lon), np.int32)
    for k in prange(len(lon)):
        x0, y0 = lon[k], lat[k]
        i, j = _tile(x0, -180.0, d, nx), _tile(y0, -90.0, d, ny)
        xc, yc = -180.0 + (i + 0.5) * d + OX, -90.0 + (j + 0.5) * d + OY
        L = ref[j, i]
        xa, xb = min(xc, x0), max(xc, x0)
        ya, yb = min(yc, y0), max(yc, y0)
        X, par = 0, 0
        t = j * nx + i
        for q in range(ptr[t], ptr[t + 1]):
            e = idx[q]
            p = lab[e]
            if (y1[e] > yc) != (y2[e] > yc):
                xx = x1[e] + (yc - y1[e]) * (x2[e] - x1[e]) / (y2[e] - y1[e])
                if xa <= xx < xb:
                    if p == L:
                        par ^= 1
                    else:
                        X ^= p + 1
            if (x1[e] > x0) != (x2[e] > x0):
                yy = y1[e] + (x0 - x1[e]) * (y2[e] - y1[e]) / (x2[e] - x1[e])
                if ya <= yy < yb:
                    if p == L:
                        par ^= 1
                    else:
                        X ^= p + 1
        if X != 0:
            out[k] = X - 1
        else:
            out[k] = L if par == 0 else -1
    return out


def build_index(E: dict, d: float = TILE_DEG) -> dict:
    """Tile index of one level's edges E (load_polygons()['edges'][level]) with every tile centre's label."""
    nx, ny = int(round(360.0 / d)), int(round(180.0 / d))
    ptr, idx = _tile_lists(E["x1"], E["y1"], E["x2"], E["y2"], d, nx, ny)
    xs = -180.0 + 0.5 * d + OX                       # north-going ray at the first column's centres
    x1, y1, x2, y2, lab = E["x1"], E["y1"], E["x2"], E["y2"], E["lab"]
    s = (x1 > xs) != (x2 > xs)
    ycr = y1[s] + (xs - x1[s]) * (y2[s] - y1[s]) / (x2[s] - x1[s])
    ls = lab[s][np.argsort(-ycr)]
    ycr = np.sort(ycr)[::-1]
    start = np.empty(ny, np.int32)
    cur, k = -1, 0
    for j in range(ny - 1, -1, -1):
        yc = -90.0 + (j + 0.5) * d + OY
        while k < len(ycr) and ycr[k] > yc:
            cur = -1 if cur == ls[k] else int(ls[k])
            k += 1
        start[j] = cur
    ref = _row_labels(x1, y1, x2, y2, lab, ptr, idx, start, d, nx, ny)
    cnt = np.diff(ptr).reshape(ny, nx)
    return {"d": d, "nx": nx, "ny": ny, "ptr": ptr, "idx": idx, "ref": ref, "count": cnt, "E": E}


def label_points(index: dict, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Group label of each point (lon in [-180, 180), lat), -1 outside every polygon of the index's level."""
    E = index["E"]
    lon = np.where(lon >= 180.0, lon - 360.0, lon)
    return _label(np.ascontiguousarray(lon, np.float64), np.ascontiguousarray(lat, np.float64), E["x1"], E["y1"],
                  E["x2"], E["y2"], E["lab"], index["ptr"], index["idx"], index["ref"], index["d"], index["nx"],
                  index["ny"])


class Land:
    """GSHHS land of several levels (each level's polygons disjoint; a point's label = the first level's polygon that
    holds it)."""

    def __init__(self, gshhs_dir, res: str = "f", levels=("L1", "L5"), d: float = TILE_DEG, log=print):
        t0 = time.time()
        self.P = load_polygons(gshhs_dir, res, levels)
        self.idx = [build_index(self.P["edges"][lv], d) for lv in levels]
        self.d = d
        c = sum(ix["count"] for ix in self.idx)
        self.sat = np.zeros((c.shape[0] + 1, c.shape[1] + 1), np.int64)   # summed-area table of edge counts
        self.sat[1:, 1:] = c.cumsum(0).cumsum(1)
        self.area_km2 = np.array([g["area_km2"] for g in self.P["groups"]])
        log(f"GSHHS {res} {levels}: {len(self.P['groups'])} polygons, "
            f"{sum(len(e['x1']) for e in self.P['edges'].values())} edges, index {d} deg ({time.time() - t0:.0f} s)")

    def label(self, lon, lat):
        out = label_points(self.idx[0], lon, lat)
        for ix in self.idx[1:]:
            free = out < 0
            if free.any():
                out[free] = label_points(ix, lon[free], lat[free])
        return out

    def has_edges(self, lon0, lon1, lat0, lat1):
        """True where the lon-lat box (arrays) touches a tile holding a GSHHS edge (boxes are padded by one tile)."""
        d, ny, nx = self.d, self.sat.shape[0] - 1, self.sat.shape[1] - 1
        i0 = np.clip(np.floor((lon0 + 180.0) / d).astype(np.int64) - 1, 0, nx - 1)
        i1 = np.clip(np.floor((lon1 + 180.0) / d).astype(np.int64) + 1, 0, nx - 1)
        j0 = np.clip(np.floor((lat0 + 90.0) / d).astype(np.int64) - 1, 0, ny - 1)
        j1 = np.clip(np.floor((lat1 + 90.0) / d).astype(np.int64) + 1, 0, ny - 1)
        S = self.sat
        n = S[j1 + 1, i1 + 1] - S[j0, i1 + 1] - S[j1 + 1, i0] + S[j0, i0]
        return n > 0


# ---------------------------------------------------------------------------------------------- the cells

def _block_cover(land: Land, points, elems, off, samples, log):
    """land_cover for one block of elements (all triangles or all quads), element ids offset by `off`."""
    from meshom.cappetal.cells import sample_points
    from meshom.geo import xyz_to_lonlat

    n = len(elems)
    C = points[elems]
    lo, la = xyz_to_lonlat(C.reshape(-1, 3))
    lo, la = lo.reshape(n, -1), la.reshape(n, -1)
    lo0, lo1, la0, la1 = lo.min(1), lo.max(1), la.min(1), la.max(1)
    coastal = land.has_edges(lo0, lo1, la0, la1) | (lo1 - lo0 > 180.0) | (np.abs(la).max(1) > 89.5)
    cen = C.mean(1)
    clo, cla = xyz_to_lonlat(cen / np.linalg.norm(cen, axis=1, keepdims=True))
    frac = np.zeros(n)
    pure = np.flatnonzero(~coastal)
    lab = land.label(clo[pure], cla[pure])
    frac[pure[lab >= 0]] = 1.0
    cc, cg, cf = [off + pure[lab >= 0]], [lab[lab >= 0]], [np.ones(int((lab >= 0).sum()))]
    co = np.flatnonzero(coastal)
    t0 = time.time()
    for s0 in range(0, len(co), CHUNK):
        ids = co[s0:s0 + CHUNK]
        X, w = sample_points(points, elems[ids], samples)
        plo, pla = xyz_to_lonlat(X.reshape(-1, 3))
        lb = land.label(plo, pla).reshape(len(ids), -1)
        w = w / w.sum(1, keepdims=True)
        isl = lb >= 0
        frac[ids] = (w * isl).sum(1)
        rr, kk = np.nonzero(isl)
        key = ids[rr].astype(np.int64) * len(land.area_km2) + lb[rr, kk]
        u, inv = np.unique(key, return_inverse=True)
        cc.append(off + u // len(land.area_km2))
        cg.append((u % len(land.area_km2)).astype(np.int32))
        cf.append(np.bincount(inv, weights=w[rr, kk], minlength=len(u)))
    log(f"  block of {n} elements: {len(co)} with a coastline sampled {samples} x {samples}, {len(pure)} pure "
        f"({time.time() - t0:.0f} s)")
    return frac, np.concatenate(cc), np.concatenate(cg), np.concatenate(cf), coastal


def land_cover(mesh, land: Land, samples: int = SAMPLES, log=print) -> dict:
    """GSHHS land of every element of `mesh` (triangles, then quads): frac (land fraction of the cell's area),
    cell_km2, coastal (sampled: the cell's box holds a coastline), and the cover per (cell, polygon): cov_cell,
    cov_group, cov_frac (share of the cell's area that polygon covers); groups (land.P['groups'])."""
    t0 = time.time()
    parts = []
    if mesh.n_tris:
        parts.append(_block_cover(land, mesh.points, mesh.tris, 0, samples, log))
    parts.append(_block_cover(land, mesh.points, mesh.quads, mesh.n_tris, samples, log))
    frac = np.concatenate([p[0] for p in parts])
    km2 = np.r_[cell_km2(mesh.points, mesh.tris) if mesh.n_tris else np.zeros(0), cell_km2(mesh.points, mesh.quads)]
    cov = dict(cov_cell=np.concatenate([p[1] for p in parts]), cov_group=np.concatenate([p[2] for p in parts]),
               cov_frac=np.concatenate([p[3] for p in parts]))
    log(f"land_cover: {mesh.n_elems} cells, land fraction > 0 in {int((frac > 0).sum())}, > {HALF} in "
        f"{int((frac > HALF).sum())} ({time.time() - t0:.0f} s)")
    return dict(frac=frac, cell_km2=km2, coastal=np.concatenate([p[4] for p in parts]), **cov,
                group_area_km2=land.area_km2, group_gid=np.array([g["gid"] for g in land.P["groups"]]),
                group_level=np.array([g["level"] for g in land.P["groups"]]), samples=samples, tile_deg=land.d,
                res=land.P["res"], levels=land.P["levels"])


COVER_KEYS = ("frac", "cell_km2", "coastal", "cov_cell", "cov_group", "cov_frac", "group_area_km2", "group_gid",
              "group_level")


def save_cover(path, cover: dict):
    np.savez(path, **{k: cover[k] for k in COVER_KEYS},
             meta=np.array([cover["samples"], cover["tile_deg"], cover["res"], ",".join(cover["levels"])], dtype=object))


def load_cover(path) -> dict:
    with np.load(path, allow_pickle=True) as z:
        c = {k: z[k] for k in COVER_KEYS}
        s, d, r, lv = z["meta"]
    return dict(c, samples=int(s), tile_deg=float(d), res=str(r), levels=str(lv).split(","))


def patch_cover(cover: dict, mesh, elems: np.ndarray, land: Land, log=print) -> dict:
    """The cover of `mesh` from `cover` (made on the same topology before some nodes moved) with the elements `elems`
    covered anew on `mesh` (their land fraction, area, coastal flag and per-polygon shares replaced). A mesh with more
    elements than the cover (an insert block's quads appended after the old elements, which keep their ids): the
    per-cell arrays are padded and every new element must be in `elems`."""
    from meshom.mesh import Mesh

    elems = np.unique(np.asarray(elems, np.int64))
    n0 = len(cover["frac"])
    if mesh.n_elems > n0:
        assert np.isin(np.arange(n0, mesh.n_elems), elems).all(), "a new element not covered"
        cover = dict(cover)
        for k in ("frac", "cell_km2", "coastal"):
            cover[k] = np.r_[cover[k], np.zeros(mesh.n_elems - n0, cover[k].dtype)]
    T = mesh.n_tris
    et, eq = elems[elems < T], elems[elems >= T] - T
    sub = Mesh(mesh.points, mesh.tris[et], mesh.quads[eq], mesh.node_flag)
    c2 = land_cover(sub, land=land, log=log)
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in cover.items()}
    for k in ("frac", "cell_km2", "coastal"):
        out[k][elems] = c2[k]
    drop = np.isin(cover["cov_cell"], elems)
    out["cov_cell"] = np.r_[cover["cov_cell"][~drop], elems[c2["cov_cell"]]]
    out["cov_group"] = np.r_[cover["cov_group"][~drop], c2["cov_group"]]
    out["cov_frac"] = np.r_[cover["cov_frac"][~drop], c2["cov_frac"]]
    assert np.array_equal(c2["group_gid"], cover["group_gid"]), "another GSHHS set"
    log(f"patch_cover: {len(elems)} cells covered anew, land fraction > {HALF}: {int((cover['frac'][elems] > HALF).sum())}"
        f" -> {int((c2['frac'] > HALF).sum())}")
    return out


def gshhs_wet(cover: dict, half: float = HALF, island_frac: float = ISLAND_FRAC) -> tuple[np.ndarray, dict]:
    """(wet (n,), record) by the rule of the module docstring: land = GSHHS land fraction > half; then per island
    (GSHHS polygon) with area >= island_frac x the area of the cell it covers most, that cell becomes land.
    record: forced (bool (n,): land only by the island criterion), islands: one row per island that meets the
    criterion and touches the mesh (group, gid, area_km2, cell, cell_km2, frac of the cell, share of the cell the
    island covers, forced)."""
    frac, km2 = cover["frac"], cover["cell_km2"]
    land = frac > half
    c, g, f = cover["cov_cell"], cover["cov_group"], cover["cov_frac"]
    o = np.lexsort((-f * km2[c], g))                  # per polygon: its cells, the most covered first
    first = o[np.r_[True, g[o][1:] != g[o][:-1]]]
    gb, cb = g[first], c[first]
    area = cover["group_area_km2"][gb]
    qual = area >= island_frac * km2[cb]
    forced = np.zeros(len(frac), bool)
    forced[cb[qual & ~land[cb]]] = True
    land |= forced
    isl = [{"group": int(a), "gid": str(cover["group_gid"][a]), "area_km2": float(ar), "cell": int(e),
            "cell_km2": float(km2[e]), "cell_frac": float(frac[e]), "island_share": float(s), "forced": bool(x)}
           for a, e, ar, s, x in zip(gb[qual], cb[qual], area[qual], f[first][qual], (qual & ~(frac[cb] > half))[qual])]
    rec = {"half": half, "island_frac": island_frac, "land_by_half": int((frac > half).sum()),
           "islands_meeting_criterion": int(qual.sum()), "islands_below_criterion": int((~qual).sum()),
           "forced_cells": int(forced.sum()), "forced_islands": int(sum(r["forced"] for r in isl)),
           "forced": forced, "islands": isl}
    return ~land, rec
