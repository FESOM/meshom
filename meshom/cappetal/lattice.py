"""The all-cell lattice of a cap-and-petals mesh: every cell of the band, the ladder, the collar and the cap, land and
water alike, before any wet mask.

Two layouts ([lattice] layout in the config):

- "centre" (ring join): a square cap centred on the pole, corners at corner_lat on corner_lon + 90 k; the band's top
  row is the collar's row 0; one periodic ladder from the coarse band row near ladder_lats[0] to the fine row near
  ladder_lats[1] (band.two_density).
- "shift" (basin join): a square cap centred at `centre`, half-side half_sides_deg, turned so that its corners lie
  nearest to `corners`; the collar's row 0 conforms to the band on `arcs` (over water) and follows row0_knots between
  them (over land, where the band ends below it); one ladder per arc (band.basin_mesh).

Collar and cap are smoothed jointly (cap.smooth_joint) at each of the n_cols stages, each warm-started from the one
before. The last stage's grid gives the fine lattice; the coarse band is every third column and row of it.

Reproducibility: the L-BFGS path depends on the joint kernel's chunk count per stage (`chunks`: the order of the
gradient sums) and on the OpenBLAS thread count (`blas_threads`: the order of the dot products in the line search),
so a lattice is bit-identical only with the same settings and the same OpenBLAS build; elsewhere it is equivalent
(nodes within a fraction of a cell, the same topology for the same counts).
"""
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from meshom.cappetal import band, cap


def _tuples(v):
    return tuple(_tuples(x) for x in v) if isinstance(v, (list, tuple)) else v


def stage_specs(lat: dict, log=print) -> list:
    """The CapSpec of every smoothing stage of the [lattice] table `lat`."""
    common = dict(south_lat=float(lat["south_lat"]), wet_weight=float(lat["wet_weight"]),
                  wet_blur=float(lat["wet_blur_km"]), size_weight=float(lat["size_weight"]))
    n_cols, max_iter = list(lat["n_cols"]), list(lat["max_iter"])
    if lat["layout"] == "centre":
        s0 = cap.centred_square(n_cols[0], corner_lat=float(lat["corner_lat"]), corner_lon=float(lat["corner_lon"]),
                                band_top_lat=float(lat["band_top_lat"]), max_iter=int(max_iter[0]), **common)
    elif lat["layout"] == "shift":
        cl, cf = (float(x) for x in lat["centre"])
        hs = _tuples([float(x) for x in lat["half_sides_deg"]])
        turn, err = cap.fit_turn(cl, cf, hs, lat["corners"])
        log(f"cap turned {turn:.2f} deg (corners {err:.3f} deg from the given ones on average)")
        s0 = cap.CapSpec(n_cols[0], float(lat["band_top_lat"]), centre_lon=cl, centre_lat=cf, turn_deg=turn,
                         half_sides_deg=hs, lon0=float(lat["lon0"]), max_iter=int(max_iter[0]), join="basin",
                         arcs=_tuples(lat["arcs"]), row0_knots=_tuples(lat["row0_knots"]),
                         corner_guard_km=float(lat["corner_guard_km"]),
                         lattice_top_lat=float(lat["lattice_top_lat"]), **common)
    else:
        raise ValueError(f"[lattice] layout {lat['layout']!r}: 'centre' or 'shift'")
    return [replace(s0, n_cols=int(n), max_iter=int(m)) for n, m in zip(n_cols, max_iter)]


def grids(lat: dict, cache_dir, log=print) -> list:
    """The grids of every stage (cached in cache_dir), each warm-started from the one before."""
    specs = stage_specs(lat, log)
    chunks = list(lat["chunks"])
    assert len(chunks) == len(specs), "[lattice] chunks: one per stage"
    out, g = [], None
    for s, c in zip(specs, chunks):
        t0 = time.time()
        g = cap.cached_grid(s, cache_dir, log=log, collar_start_from=g, chunks=int(c), blas=int(lat["blas_threads"]))
        sm = g.info.get("smooth", [])
        log(f"grid {s.n_cols} columns (chunks {c}): K {g.K}, passes {[p.get('iters') for p in sm]}, "
            f"{time.time() - t0:.0f} s")
        out.append(g)
    return out


def build(lat: dict, cache_dir, log=print):
    """(Mesh, zones per element (triangles first), info) of the all-cell lattice of the [lattice] table `lat`."""
    gs = grids(lat, cache_dir, log)
    gc, gf = gs[-2], gs[-1]
    k = gf.N // gc.N
    if lat["layout"] == "shift":
        ladders = {float(a): (float(lo), float(hi)) for a, lo, hi in lat["ladders"]}
        m, z, info = band.basin_mesh(gf, k=k, ladder_lats=ladders)
    else:
        lo, hi = (float(x) for x in lat["ladder_lats"])
        R_c, R_f, _, _ = band.rows_for_lats(gf, lo, hi, k)
        m, z, info = band.two_density(gf, (R_c, R_f), k)
        T = m.n_tris                                             # cubic sampling may overshoot where land squeezes
        lq = z[T:] == 1                                          # cells: bilinear in the plane instead
        bad = int((~cap.quad_measures(m.points, m.quads[lq])["convex"]).sum()) + int(
            (~cap.tri_measures(m.points, m.tris)["convex"]).sum())
        info["nonconvex_cubic"] = bad
        if bad:
            log(f"{bad} non-convex ladder elements with cubic sampling: bilinear in the plane instead")
            m, z, info2 = band.two_density(gf, (R_c, R_f), k, method="linear")
            info2["nonconvex_cubic"] = bad
            info = info2
    info["grids"] = [dict(N=g.N, J=g.J, K=g.K, key=g.info.get("key"), chunks=g.info.get("chunks"),
                          blas_threads=g.info.get("blas_threads"), start=g.info.get("start"),
                          smooth=g.info.get("smooth"), joint=g.info.get("joint")) for g in gs]
    log(f"lattice: {m.n_nodes} nodes, {m.n_tris} triangles, {m.n_quads} quads")
    return m, z, info


def save(path, mesh, zones, info):
    """The lattice file (npz): points (N, 3), tris, quads, zones (int8 per element: 0 band, 1 ladder, 2 collar,
    3 cap), split_nodes, lines (basin join: per node the logical grid lines, for drawing), info (JSON)."""
    info = dict(info)
    split = np.asarray(info.pop("split_nodes", np.zeros(0, np.int64)))
    extra = {}
    if "_lines" in info:
        extra["lines"] = info.pop("_lines")
    np.savez(path, points=mesh.points, tris=mesh.tris, quads=mesh.quads, zones=zones, split_nodes=split, **extra,
             info=json.dumps(info, default=float))


def load(path):
    """(Mesh, zones, info) of a lattice file."""
    from meshom.mesh import Mesh
    d = np.load(path)
    m = Mesh(d["points"], d["tris"], d["quads"], np.zeros(len(d["points"]), np.int8))
    return m, d["zones"], json.loads(str(d["info"]))


def file_md5(path) -> str:
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def settings_key(lat: dict) -> str:
    """A key of the [lattice] table (md5 of its JSON, sorted): another setting, another lattice file."""
    import hashlib
    return hashlib.md5(json.dumps(lat, sort_keys=True).encode()).hexdigest()[:10]


def lattice_path(cfg) -> Path:
    """The lattice file of a config: [data] lattice_file, or <cache_dir>/lattice_<layout>_<settings_key>.npz."""
    lf = cfg["data"].get("lattice_file") or ""
    if lf:
        return Path(lf).expanduser()
    lat = cfg["lattice"]
    return Path(cfg["data"]["cache_dir"]).expanduser() / f"lattice_{lat['layout']}_{settings_key(lat)}.npz"
