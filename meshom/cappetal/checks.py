"""Measures and reports of a cap-and-petals mesh: cell size, aspect, skew and neighbour ratio per zone, the one-cell
through-passages by region, file md5."""
import hashlib
from pathlib import Path

import numpy as np

from meshom.cappetal.clean import PASSAGE_REGIONS, _region
from meshom.geo import R_EARTH_M, xyz_to_lonlat
from meshom.mesh import Mesh, build_topology

ZONE_NAMES = {0: "band", 1: "ladder", 2: "collar", 3: "cap", 4: "channel"}   # 4: zone table only


def _corner_angles(P: np.ndarray) -> np.ndarray:
    """(n, k) interior angles in degrees of the elements' corners P (n, k, 3), between the edges' tangent vectors."""
    prv, nxt = np.roll(P, 1, axis=1), np.roll(P, -1, axis=1)
    ta = prv - P - np.sum((prv - P) * P, -1, keepdims=True) * P
    tb = nxt - P - np.sum((nxt - P) * P, -1, keepdims=True) * P
    cs = np.sum(ta * tb, -1) / np.maximum(np.linalg.norm(ta, axis=-1) * np.linalg.norm(tb, axis=-1), 1e-300)
    return np.degrees(np.arccos(np.clip(cs, -1, 1)))


def cell_measures(mesh: Mesh) -> dict:
    """Per element (triangles, then quads): area_km2; size_km = the edge length of the regular cell of that area:
    sqrt(area) for a quad, sqrt(4 area / sqrt(3)) for a triangle (so a triangle and a square with the same edges have
    the same size, and size ratios across a ladder's triangles mean edge ratios); aspect (quads: the larger ratio of
    the mean lengths of opposite sides; triangles: longest / shortest edge), skew_deg (largest |angle - 90| of a
    quad, |angle - 60| of a triangle), nbr_ratio (largest size ratio to an edge neighbour), lon, lat of the
    centroid."""
    P = mesh.points
    area, aspect, skew, cent = [], [], [], []
    if mesh.n_tris:
        T = P[mesh.tris]
        area.append(0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1))
        e = np.linalg.norm(T - np.roll(T, -1, axis=1), axis=-1)
        aspect.append(e.max(1) / e.min(1))
        skew.append(np.abs(_corner_angles(T) - 60.0).max(1))
        cent.append(T.mean(1))
    if mesh.n_quads:
        Q = P[mesh.quads]
        area.append(0.5 * np.linalg.norm(np.cross(Q[:, 2] - Q[:, 0], Q[:, 3] - Q[:, 1]), axis=1))
        e = np.linalg.norm(Q - np.roll(Q, -1, axis=1), axis=-1)
        r = (e[:, 0] + e[:, 2]) / (e[:, 1] + e[:, 3])
        aspect.append(np.maximum(r, 1 / r))
        skew.append(np.abs(_corner_angles(Q) - 90.0).max(1))
        cent.append(Q.mean(1))
    area = np.concatenate(area) * (R_EARTH_M / 1e3) ** 2
    size = np.sqrt(area)
    size[:mesh.n_tris] *= np.sqrt(4.0 / np.sqrt(3.0))      # equilateral triangle of side s has area sqrt(3)/4 s^2
    ee = build_topology(mesh).edge_elems
    ee = ee[ee[:, 1] >= 0]
    q = np.maximum(size[ee[:, 0]], size[ee[:, 1]]) / np.minimum(size[ee[:, 0]], size[ee[:, 1]])
    nbr = np.ones(len(size))
    np.maximum.at(nbr, ee[:, 0], q)
    np.maximum.at(nbr, ee[:, 1], q)
    lon, lat = xyz_to_lonlat(np.concatenate(cent))
    return {"area_km2": area, "size_km": size, "aspect": np.concatenate(aspect), "skew_deg": np.concatenate(skew),
            "nbr_ratio": nbr, "lon": lon, "lat": lat}


def zone_table(mesh: Mesh, zones: np.ndarray, meas: dict | None = None) -> tuple[list, str]:
    """(rows, text) of the per-zone measures of the elements of `mesh` (all of them: pass the wet mesh)."""
    m = cell_measures(mesh) if meas is None else meas
    is_tri = np.r_[np.ones(mesh.n_tris, bool), np.zeros(mesh.n_quads, bool)]
    rows = []
    for z in sorted(set(np.asarray(zones).tolist())):
        s = np.asarray(zones) == z
        q = s & ~is_tri
        sz = m["size_km"][s]
        k = int(np.argmin(np.where(s, m["size_km"], np.inf)))
        rows.append({"zone": int(z), "name": ZONE_NAMES.get(int(z), str(z)), "cells": int(s.sum()),
                     "tris": int((s & is_tri).sum()),
                     "size_km_min": float(sz.min()), "size_km_median": float(np.median(sz)),
                     "size_km_max": float(sz.max()), "smallest_at": [round(float(m["lon"][k]), 2),
                                                                     round(float(m["lat"][k]), 2)],
                     "aspect_p99": float(np.quantile(m["aspect"][q], 0.99)) if q.any() else float("nan"),
                     "aspect_max": float(m["aspect"][q].max()) if q.any() else float("nan"),
                     "skew_p50": float(np.quantile(m["skew_deg"][q], 0.5)) if q.any() else float("nan"),
                     "skew_p99": float(np.quantile(m["skew_deg"][q], 0.99)) if q.any() else float("nan"),
                     "skew_max": float(m["skew_deg"][q].max()) if q.any() else float("nan"),
                     "nbr_ratio_p99": float(np.quantile(m["nbr_ratio"][s], 0.99)),
                     "nbr_ratio_max": float(m["nbr_ratio"][s].max())})
    head = (f"{'zone':<7}{'cells':>9}{'tris':>6}{'size km min / med / max':>26}{'  smallest at':<20}"
            f"{'aspect p99/max':>16}{'skew p50/p99/max deg':>23}{'nbr ratio p99/max':>19}")
    lines = [head]
    for r in rows:
        lines.append(f"{r['name']:<7}{r['cells']:>9}{r['tris']:>6}"
                     f"{r['size_km_min']:>10.2f} /{r['size_km_median']:>6.2f} /{r['size_km_max']:>6.2f}"
                     f"  ({r['smallest_at'][0]:7.2f}, {r['smallest_at'][1]:6.2f}) "
                     f"{r['aspect_p99']:>8.3f}/{r['aspect_max']:<6.3f}"
                     f"{r['skew_p50']:>9.2f}/{r['skew_p99']:5.2f}/{r['skew_max']:<6.2f}"
                     f"{r['nbr_ratio_p99']:>11.3f}/{r['nbr_ratio_max']:.3f}")
    return rows, "\n".join(lines)


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def one_cell_passages(mesh: Mesh) -> tuple[list, list, str]:
    """The through-passages of the wet mesh one cell across (meshom.passages.narrow_passages(mesh, 2): a 1-cell neck
    between two pools or round an island), by region (PASSAGE_REGIONS). Returns (passages [{region, at, kind,
    basin_km2}], per region [{region, n, pools, island, largest_basin_km2, largest_at}], text: one line per region).
    basin_km2 = the water behind the passage, cut off if it were closed (None: the water on its two sides is joined
    elsewhere as well: a parallel channel or a ring round an island)."""
    from meshom.passages import narrow_passages

    rows = []
    for p in narrow_passages(mesh, 2)["passages"]:
        lo, la = (p["at"][0] + 180.0) % 360.0 - 180.0, p["at"][1]
        reg = _region(lo, la)
        rows.append({"region": reg, "at": [round(lo, 3), round(la, 3)], "kind": p["kind"], "basin_km2": p["basin_km2"]})
    per = []
    for n, _ in PASSAGE_REGIONS:
        r = [x for x in rows if x["region"] == n]
        if not r:
            continue
        b = [x for x in r if x["basin_km2"] is not None]
        big = max(b, key=lambda x: x["basin_km2"]) if b else None
        per.append({"region": n, "n": len(r), "pools": sum(x["kind"] == "pools" for x in r),
                    "island": sum(x["kind"] == "island" for x in r),
                    "largest_basin_km2": big["basin_km2"] if big else None, "largest_at": big["at"] if big else None})
    lines = [f"{len(rows)} one-cell through-passages (meshom.passages, K = 2); per region: count (between pools / round "
             "an island), the largest water body behind one of them (cut off if it were closed)"]
    for q in per:
        tail = (f"{q['largest_basin_km2']:.0f} km2 behind the one at ({q['largest_at'][0]:.2f}, {q['largest_at'][1]:.2f})"
                if q["largest_basin_km2"] is not None else "none (each has water joined round it)")
        lines.append(f"  {q['region']:<33}{q['n']:>4} ({q['pools']} / {q['island']}); largest behind: {tail}")
    return rows, per, "\n".join(lines)
