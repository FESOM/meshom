"""From an all-cell cap-and-petals mesh and its wet mask to a FESOM3 mesh folder.

Steps, in this order (mesh_folder):

1. Named closures (cells made land and frozen), the strait channels' and insert blocks' cells (wet and pinned; their
   core land frozen), the named openings (host cells made wet and pinned).
2. The passage rule (clean.widen_passages): every through-passage below `passage_min_cells` cells across widened.
3. The tail trim (clean.trim_dead_ends) and the clean-up (meshom.orca.mesh.fesom_cleanup: spurs, pinches, only the
   largest sea kept), repeated until neither changes the mask.
4. The fjord rule with the strip rule and the neck guard (clean.fjord_rule), named cells protected.
5. Node depth from GEBCO (depth.node_depth_floor) with the floor (the depth of `min_layers` levels), the channels'
   depth before the smoothing, volume-conserving smoothing (meshom.bathymetry.depth_policy), the graded coastal
   smoothing (depth.coast_smooth_depth), the channels', blocks' and sills' depth, the openings' depth caps, the floor.
6. meshom.run.write_files (FESOM3 format), measures and reports.

Writes into out_dir: raw.npz (the kept mesh, src_elem / src_node: their ids in the all-cell mesh), depth.npy,
zones.npy, openings.npy, widened.npy, channel.npy, trimmed.npz, fjords.npz, fesom/ (nod2d.out, elem2d.out, aux3d.out),
write_checks.json, README.txt, READY.txt.
"""
import json
import time
from pathlib import Path

import numpy as np

from meshom.cappetal import checks as CK
from meshom.cappetal.cells import elem_km2
from meshom.cappetal.clean import (FJORD_MAX_KM2, FJORD_POCKET_CELLS, NECK_OLD_KM, SMALL_ISLAND_CELLS,
                                   TRIM_POCKET_CELLS, TRIM_REGIONS, fjord_rule, load_openings, opening_cells,
                                   trim_dead_ends, trim_region, widen_passages)
from meshom.cappetal.depth import COAST_SMOOTH_MAX_DEPTH_M, COAST_SMOOTH_SCHEDULE, coast_smooth_depth, node_depth_floor
from meshom.geo import xyz_to_lonlat
from meshom.mesh import Mesh, orient_ccw

TRIM_MAX_ROUNDS = 6       # tail trim and clean-up: rounds at most


def _in_polygon(polygon, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Points (lon, lat in deg) inside a lon-lat polygon, tested in a longitude frame centred on the polygon: its
    vertices unwrapped (each within 180 deg of the one before), the points moved by whole turns to within 180 deg of
    the polygon's middle longitude, so a polygon across 180 deg works. Only whole turns are added: a vertex or point
    that needs none keeps its value bit for bit."""
    from matplotlib.path import Path as MPath
    pv = np.asarray(polygon, float).copy()
    pv[1:, 0] += 360.0 * np.cumsum(-np.round(np.diff(pv[:, 0]) / 360.0))
    mid = 0.5 * (pv[:, 0].min() + pv[:, 0].max())
    lon = np.asarray(lon, float)
    return MPath(pv).contains_points(np.c_[lon + 360.0 * np.round((mid - lon) / 360.0), lat])


def _centres(mesh: Mesh) -> np.ndarray:
    return np.r_[mesh.points[mesh.tris].mean(1), mesh.points[mesh.quads].mean(1)]


def mesh_folder(mesh_all: Mesh, wet: np.ndarray, out_dir, *, gebco, shore: dict, fjords: dict,
                zones: np.ndarray | None = None, name: str | None = None, notes: str = "", wet_text: str = "",
                levels="core2", box_factor: float = 2.0, min_depth_m: float = 10.0, min_layers: int = 4,
                smooth_passes: int = 4, openings=None, passage_min_cells: int = 2, channel: dict | None = None,
                closures: list | None = None, coast_smooth: dict | None = None, depth_final=None) -> dict:
    """The FESOM3 mesh folder of the wet elements of mesh_all (module docstring). wet, zones: per element of mesh_all
    (triangles, then quads). gebco: the GEBCO netCDF path. shore: the GSHHS cover {"land_frac", "cell_km2", optional
    "island_km2"} per element (clean.widen_passages). fjords: {"pocket_cells", "max_km2", optional "keep": [{"name",
    "polygon"}, ...] (the kept cells with the centre in a polygon protected like the named cells), "strips"}.
    openings: the named openings (clean.load_openings). closures: [{"name", "polygon": [[lon, lat], ...]}, ...]: the
    cells whose centre lies in a polygon are made land and frozen (never opened by the passage rule); each polygon is
    drawn across a strait, coast to coast and at least two cells along it. channel: None or the strait treatments
    {"wet": cells forced wet and pinned, "land": cells forced land and frozen, "depth_pre": None or callable(mesh,
    depth, src_node, floor) -> depth (before the smoothing), "depth": callable(mesh, depth, src_node, floor) ->
    (depth, record) (after the coastal smoothing, before the openings' caps and the floor), "text": README lines,
    "record": its record}. coast_smooth: None or {"schedule", "max_depth_m", "keep": [{"name", "box"}, ...]}.
    depth_final: None or callable(mesh, depth, src_node) -> (depth, text): the last change of the node depth, after
    the openings' caps and the floor (the shallow variant of an insert block); text goes to README.txt.
    notes: the text that opens README.txt. Returns the record that also goes to write_checks.json."""
    from meshom import compete
    from meshom.bathymetry import depth_policy, min_depth_of
    from meshom.bathymetry import levels as level_set
    from meshom.orca.mesh import fesom_cleanup
    from meshom.run import write_files

    t0 = time.perf_counter()
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    name = name or out.name
    wet = np.asarray(wet, bool)
    zones = np.zeros(mesh_all.n_elems, np.int8) if zones is None else np.asarray(zones, np.int8)
    assert len(wet) == len(zones) == mesh_all.n_elems
    mesh_all = orient_ccw(mesh_all)
    ops = load_openings(openings)
    pinned, omark, orec = None, None, []
    cmark = None
    frozen = None if channel is None else np.asarray(channel["land"], bool).copy()
    xrec = None
    if closures:                                        # named closures: land, frozen
        call = _centres(mesh_all)
        clo, cla = xyz_to_lonlat(call / np.linalg.norm(call, axis=1, keepdims=True))
        frozen = np.zeros(mesh_all.n_elems, bool) if frozen is None else frozen
        wet = wet.copy()
        xrec = []
        for c in closures:
            inside = _in_polygon(c["polygon"], clo, cla)
            el = np.flatnonzero(inside)
            xrec.append({"name": c["name"], "polygon": [[float(x), float(y)] for x, y in c["polygon"]],
                         "cells": int(len(el)), "wet_closed": int(wet[el].sum()),
                         "km2_closed": round(float(elem_km2(mesh_all, el[wet[el]]).sum()), 1) if wet[el].any()
                         else 0.0,
                         "cells_closed": [[round(float(clo[e]), 4), round(float(cla[e]), 4)] for e in el[wet[el]]]})
            wet[el] = False
            frozen[el] = True
    if channel is not None:
        wet = wet.copy()
        wet[np.asarray(channel["land"], bool)] = False
        cmark = np.asarray(channel["wet"], bool)
        wet[cmark] = True
        pinned = cmark.copy()
    if ops:
        wet = wet.copy()
        pinned = np.zeros(mesh_all.n_elems, bool) if pinned is None else pinned
        omark = np.zeros(mesh_all.n_elems, np.int8)
        call = _centres(mesh_all)
        clo, cla = xyz_to_lonlat(call)
        for k, o in enumerate(ops, 1):
            ch, how = opening_cells(mesh_all, o, wet)
            el = np.flatnonzero(ch)
            orec.append({"name": o["name"], "how": how, "cells_across": int(o.get("cells", 2)),
                         "depth_cap_m": float(o["depth_cap_m"]), "cap_box": [float(x) for x in o["cap_box"]],
                         "channel_cells": int(ch.sum()), "already_wet": int((ch & wet).sum()),
                         "opened": int((ch & ~wet).sum()),
                         "channel": [[round(float(clo[e]), 4), round(float(cla[e]), 4), bool(wet[e])] for e in el]})
            wet |= ch
            pinned |= ch
            omark[ch & (omark == 0)] = k
    wrec, pmark = None, None
    if passage_min_cells:
        wet, pinned, pmark, wrec = widen_passages(mesh_all, wet, pinned, int(passage_min_cells), gebco, shore,
                                                  frozen=frozen)
    # the tail trim with the clean-up, until neither changes the mask
    _, kept0, cinfo0 = fesom_cleanup(mesh_all, wet, keep_seas=False, pinned=pinned)   # the mesh without the trim
    gone_all = np.zeros(mesh_all.n_elems, bool)
    cur, rounds, cinfo1 = wet.copy(), 0, None
    while True:
        rounds += 1
        cur, gone = trim_dead_ends(mesh_all, cur, pinned)
        gone_all |= gone
        mesh, kept, cinfo = fesom_cleanup(mesh_all, cur, keep_seas=False, pinned=pinned)
        cinfo1 = cinfo if cinfo1 is None else cinfo1
        if not gone.any() and np.array_equal(kept, cur) or rounds >= TRIM_MAX_ROUNDS:
            break
        cur = kept.copy()
    cinfo = dict(cinfo1, last_round=cinfo, without_trim=cinfo0)   # the README line: what the first clean-up removed
    call = _centres(mesh_all)
    ge = np.flatnonzero(kept0 & ~kept)                  # the cells the trim takes (the clean-up alone keeps them)
    glo, gla = xyz_to_lonlat(call[ge] / np.linalg.norm(call[ge], axis=1, keepdims=True))
    greg = np.array([trim_region(float(x), float(y)) for x, y in zip(glo, gla)])
    gkm2 = elem_km2(mesh_all, ge)
    E4 = np.r_[np.c_[mesh_all.tris, mesh_all.tris[:, :1]] if mesh_all.n_tris else np.zeros((0, 4), np.int64),
               mesh_all.quads]
    np.savez_compressed(out / "trimmed.npz", elem=ge, lon=glo, lat=gla, region=greg, km2=gkm2,
                        corners=mesh_all.points[E4[ge]].astype(np.float32))
    trec = dict(pocket_cells=TRIM_POCKET_CELLS, rounds=rounds, peeled_cells=int(gone_all.sum()),
                peeled_kept_without_trim=int((gone_all & kept0).sum()), added_cells=int((kept & ~kept0).sum()),
                cells=int(len(ge)), km2=float(gkm2.sum()),
                by_region={nm: dict(cells=int((greg == nm).sum()), km2=round(float(gkm2[greg == nm].sum()), 1))
                           for nm, _ in TRIM_REGIONS})
    # the fjord rule on the trimmed mask, named cells protected
    named = np.zeros(mesh_all.n_elems, bool)
    if cmark is not None:
        named |= cmark
    if omark is not None:
        named |= omark > 0
    pin_f = named & kept
    fkeep = []                                          # named keep polygons: their kept cells protected too
    if fjords.get("keep"):
        klo, kla = xyz_to_lonlat(call / np.linalg.norm(call, axis=1, keepdims=True))
        for kp in fjords["keep"]:
            el = np.flatnonzero(_in_polygon(kp["polygon"], klo, kla) & kept)
            pin_f[el] = True
            fkeep.append({"name": kp["name"], "polygon": [[float(x), float(y)] for x, y in kp["polygon"]],
                          "cells": int(len(el)), "km2": round(float(elem_km2(mesh_all, el).sum()), 1)})
    fkm2 = np.zeros(mesh_all.n_elems)
    fkm2[kept] = elem_km2(mesh_all, np.flatnonzero(kept))
    kept_t = kept.copy()
    cur, mesh, frounds, fpass, pin_g, grec = fjord_rule(mesh_all, kept_t, pin_f, fkm2, mesh, fjords)
    kept = cur
    fe = np.flatnonzero(kept_t & ~kept)
    flo, fla = xyz_to_lonlat(call[fe] / np.linalg.norm(call[fe], axis=1, keepdims=True))
    freg = np.array([trim_region(float(x), float(y)) for x, y in zip(flo, fla)])
    np.savez_compressed(out / "fjords.npz", elem=fe, lon=flo, lat=fla, region=freg, km2=fkm2[fe],
                        corners=mesh_all.points[E4[fe]].astype(np.float32))
    frec = dict(pocket_cells=int(fjords.get("pocket_cells", FJORD_POCKET_CELLS)),
                max_km2=fjords.get("max_km2", FJORD_MAX_KM2), keep=fkeep,
                protected="named (channel and opening cells" + (", keep polygons)" if fkeep else ")"),
                protected_cells=int(pin_f.sum()), rounds=frounds, passes=fpass, cells=int(len(fe)),
                neck_guard=dict(old_km=NECK_OLD_KM, rounds=grec, restored_cells=int((pin_g & ~pin_f).sum()),
                                new_necks_left=grec[-1]["new_necks"]),
                **({"strips": dict(
                    removed=[x for fp in fpass for x in (fp.get("strips") or [])
                             if not x["action"].startswith("kept")],
                    left=[x for x in (fpass[-1].get("strips") or []) if x["action"].startswith("kept")])}
                   if fjords.get("strips") else {}),
                km2=float(fkm2[fe].sum()), added_cells=int((kept & ~kept_t).sum()),
                widened_removed=int((pmark[kept_t & ~kept] > 0).sum()) if pmark is not None else 0,
                by_region={nm: dict(cells=int((freg == nm).sum()), km2=round(float(fkm2[fe][freg == nm].sum()), 1))
                           for nm, _ in TRIM_REGIONS})
    # node depth
    src_elem = np.flatnonzero(kept)
    T = mesh_all.n_tris
    src_node = np.unique(np.r_[mesh_all.tris[kept[:T]].ravel(), mesh_all.quads[kept[T:]].ravel()])
    z = zones[kept]
    zbar = level_set(levels)
    floor = min_depth_of(min_depth_m, zbar, min_layers)
    depth, dinfo = node_depth_floor(mesh, gebco, floor, box_factor=box_factor)
    if channel is not None and channel.get("depth_pre") is not None:    # a channel's depth before the smoothing
        depth = channel["depth_pre"](mesh, depth, src_node, floor)
    depth, policy = depth_policy(mesh, depth, floor, smooth_passes=int(smooth_passes), max_slope=0.0, straits=None,
                                 carve_taper=1.0)
    dinfo["policy"] = policy
    csrec = None
    if coast_smooth is not None:                    # graded coastal smoothing, before the channels' depth and sills
        depth, csrec = coast_smooth_depth(mesh, depth,
                                          schedule=tuple(coast_smooth.get("schedule", COAST_SMOOTH_SCHEDULE)),
                                          max_depth_m=float(coast_smooth.get("max_depth_m", COAST_SMOOTH_MAX_DEPTH_M)),
                                          keep=coast_smooth.get("keep", ()))
        dinfo["coast_smooth"] = csrec
    crec = None
    if channel is not None:
        depth, crec = channel["depth"](mesh, depth, src_node, floor)
    if ops:
        lon_n, lat_n = xyz_to_lonlat(mesh.points)
        for k, (o, r) in enumerate(zip(ops, orec), 1):
            b = r["cap_box"]
            inb = (lon_n >= b[0]) & (lon_n <= b[1]) & (lat_n >= b[2]) & (lat_n <= b[3])
            r["channel_cells_kept"] = int((kept & (omark == k)).sum())
            r["box_nodes"], r["capped_nodes"] = int(inb.sum()), int((inb & (depth > r["depth_cap_m"])).sum())
            depth[inb] = np.minimum(depth[inb], r["depth_cap_m"])
        depth = np.maximum(depth, floor)
        for k, r in enumerate(orec, 1):
            el = np.flatnonzero(omark[kept] == k)
            nd = np.unique(np.r_[mesh.tris[el[el < mesh.n_tris]].ravel(),
                                 mesh.quads[el[el >= mesh.n_tris] - mesh.n_tris].ravel()])
            r["channel_node_depth_m"] = [float(depth[nd].min()), float(depth[nd].max())] if len(nd) else None
    ftext = ""
    if depth_final is not None:
        depth, ftext = depth_final(mesh, depth, src_node)
    # files
    compete._save(mesh, out / "raw.npz", src_elem=src_elem, src_node=src_node)
    np.save(out / "depth.npy", depth)
    np.save(out / "zones.npy", z)
    if ops:
        np.save(out / "openings.npy", omark[kept])
    if wrec is not None:
        np.save(out / "widened.npy", pmark[kept])
    if cmark is not None:
        np.save(out / "channel.npy", cmark[kept].astype(np.int8))
    checks = write_files(mesh, "fesom3", out / "fesom", depth, levels)
    c = checks["fesom3_checks"]
    prow, pper, ptext = CK.one_cell_passages(mesh)
    prec = {"total": len(prow), "by_region": pper, "passages": prow}
    meas = CK.cell_measures(mesh)
    zt = z if cmark is None else np.where(cmark[kept], 4, z).astype(np.int8)
    rows, table = CK.zone_table(mesh, zt, meas)
    k = int(np.argmin(meas["size_km"]))
    smallest = {"size_km": float(meas["size_km"][k]), "lon": float(meas["lon"][k]), "lat": float(meas["lat"][k]),
                "zone": CK.ZONE_NAMES.get(int(z[k]), str(int(z[k]))), "element": k}
    zc_all = {CK.ZONE_NAMES.get(int(i), str(i)): int((zones == i).sum()) for i in np.unique(zones)}
    zc_wet = {CK.ZONE_NAMES.get(int(i), str(i)): int((z == i).sum()) for i in np.unique(z)}
    rec = {"name": name, "out_dir": str(out), "nodes": int(mesh.n_nodes), "elements": int(mesh.n_elems),
           "quads": int(mesh.n_quads), "triangles": int(mesh.n_tris),
           "all_cells": int(mesh_all.n_elems), "wet_cells_in": int(wet.sum()),
           "zones_all": zc_all, "zones_wet": zc_wet, "cleanup": cinfo, "depth": dinfo, "floor_m": floor,
           "smooth_passes": int(smooth_passes),
           **({"openings": orec} if ops else {}), "one_cell_passages": prec,
           **({"passage_widening": wrec} if wrec is not None else {}),
           "trim_tails": trec, "fjords": frec,
           **({"closures": xrec} if xrec is not None else {}),
           **({"channel": dict(channel.get("record", {}), depth=crec, channel_cells_kept=int(cmark[kept].sum()),
                               core_land_wet=int((np.asarray(channel["land"], bool) & kept).sum()))}
              if channel is not None else {}),
           "levels": levels if isinstance(levels, str) else list(map(float, zbar)), "n_levels": int(len(zbar)),
           "checks": checks, "zone_table": rows, "smallest_wet_cell": smallest,
           "wall_s": round(time.perf_counter() - t0, 1)}
    (out / "write_checks.json").write_text(json.dumps(rec, indent=1, default=str))
    md5 = {f: CK.md5(out / "fesom" / f) for f in ("nod2d.out", "elem2d.out", "aux3d.out")}
    stop = "none" if not c["stop"] else ",".join(c["stop"])
    (out / "READY.txt").write_text(
        f"{name}: FESOM3 mesh (fesom/nod2d.out, elem2d.out, aux3d.out), {time.strftime('%Y-%m-%d')}\n"
        + "".join(f"md5  {f:<11} {h}\n" for f, h in md5.items())
        + f"nodes {mesh.n_nodes}  elements {mesh.n_elems}  quads {mesh.n_quads}  triangles {mesh.n_tris}\n"
        f"levels {len(zbar)} ({levels if isinstance(levels, str) else 'list'})  floor {floor:g} m"
        + (f"  depth smoothed: {int(smooth_passes)} passes" if smooth_passes else "") + "\n"
        f"checks: fesom3_checks stop {stop}; {c['water_components']} water component(s)\n"
        + (f"passages widened to {wrec['cells']} cells: {wrec['opened_cells']} cells opened ({wrec['opened_km2']:.0f} "
           f"km2) in {len(wrec['rounds'])} round(s); {len(wrec['left'])} left\n" if wrec is not None else ""))
    (out / "README.txt").write_text(_readme(name, notes, wet_text, mesh, mesh_all, wet, cinfo, dinfo, policy, csrec,
                                            orec, channel, cmark, xrec, wrec, trec, frec, ptext, table, zc_all,
                                            zc_wet, smallest, depth, floor, levels, zbar, box_factor, min_layers,
                                            smooth_passes, ops, stop, c, ftext))
    return rec


def _readme(name, notes, wet_text, mesh, mesh_all, wet, cinfo, dinfo, policy, csrec, orec, channel, cmark, xrec,
            wrec, trec, frec, ptext, table, zc_all, zc_wet, smallest, depth, floor, levels, zbar, box_factor,
            min_layers, smooth_passes, ops, stop, c, ftext) -> str:
    """README.txt of a mesh folder: every step with its numbers."""
    lv = levels if isinstance(levels, str) else "list"
    s = (notes.rstrip() + "\n\n" if notes else f"{name}\n\n") + "MESH\n"
    s += (f"- {mesh.n_nodes} nodes, {mesh.n_elems} elements ({mesh.n_quads} quads, {mesh.n_tris} triangles), from "
          f"{mesh_all.n_elems} cells of the all-cell mesh, {int(wet.sum())} wet by the wet rule.\n")
    if wet_text:
        s += f"- {wet_text.strip()}\n"
    s += (f"- Clean-up (meshom.orca.mesh.fesom_cleanup, largest sea only): {cinfo['spurs_removed']} spur cells, "
          f"{cinfo['pinch_cells_removed']} pinch cells, {cinfo['other_bodies_cells']} cells of "
          f"{cinfo['water_bodies'] - 1} other water bodies removed.\n")
    s += (f"- Node depth (meshom.bathymetry.node_depth's rule): mean of GEBCO's ocean pixels in a lon-lat box of "
          f"half-width {box_factor:g} x half the node's mean edge length ({dinfo['n_without_ocean_cell']} nodes with no "
          f"ocean pixel in their box take the floor); floor {floor:g} m ({lv}, {min_layers} layers)")
    if smooth_passes:
        el = policy["elsewhere"]
        s += (f"; then {int(smooth_passes)} passes of meshom.bathymetry.depth_policy (volume-conserving diffusion, "
              f"max_slope 0), then the floor again: {el['n_moved_1m']} nodes moved > 1 m, up to "
              f"{el['max_up_m']:.1f} m shallower and {el['max_down_m']:.1f} m deeper, volume change "
              f"{policy['volume_change_rel']:.1e}, slope p99 {policy['slope_p99_before']:.4f} -> "
              f"{policy['slope_p99_after']:.4f}")
    s += f". Depth {depth.min():.1f}-{depth.max():.1f} m.\n"
    if csrec:
        jb, ja = csrec["jumps_by_ring_before"], csrec["jumps_by_ring_after"]
        s += (f"- Coastal depth smoothing (after the smoothing passes, before the channels' depths, the strait sills, "
              f"the openings' caps and the floor): nodes shallower than {csrec['max_depth_m']:.0f} m within k edge "
              f"steps of the mesh coast took one pass of meshom.bathymetry.smooth_depth for each k of "
              f"{tuple(csrec['schedule'])}: {csrec['band_nodes']} nodes in the band, {csrec['moved_10m']} moved > 10 m "
              f"and {csrec['moved_50m']} > 50 m, at most {csrec['max_change_m']:.0f} m, volume change "
              f"{csrec['volume_change_rel']:.1e}; neighbour depth ratio > 1.5 (edges of mean depth 50-1000 m) at the "
              f"coast (ring 0) {jb['0']} -> {ja['0']} %, ring 1 {jb['1']} -> {ja['1']} %, ring 2 {jb['2']} -> "
              f"{ja['2']} %"
              + "".join(f"; left out (named box): {k['name']} {k['box']}, {k['band_nodes']} band nodes"
                        for k in csrec["keep"]) + ".\n")
    s += "".join(f"- Opening {r['name']} (host cells made wet, pinned in the clean-up; {r['how']}): "
                 f"{r['channel_cells']} channel cells ({r['already_wet']} wet already, {r['opened']} opened, "
                 f"{r['channel_cells_kept']} kept), {r['cells_across']} cells across; node depth capped at "
                 f"{r['depth_cap_m']:g} m in the box {r['cap_box']} after the smoothing ({r['capped_nodes']} of "
                 f"{r['box_nodes']} nodes), then the floor; channel node depth {r['channel_node_depth_m']} m.\n"
                 for r in orec)
    if channel is not None:
        s += channel.get("text", "").rstrip() + "\n"
    if ftext:
        s += ftext.rstrip() + "\n"
    s += (f"- Levels: {lv} ({len(zbar)} level surfaces) in aux3d.out; fesom_ini makes the node and element levels.\n"
          f"- Smallest wet cell: {smallest['size_km']:.2f} km (size as in the zone table) at {smallest['lon']:.2f}, "
          f"{smallest['lat']:.2f} ({smallest['zone']}).\n\n")
    s += "ZONES (wet cells; zones.npy = one int8 per element of elem2d.out: 0 band, 1 ladder, 2 collar, 3 cap)\n"
    if cmark is not None:
        s += "the table lists the strait channels' cells apart (zone 'channel')\n"
    s += (f"all cells per zone {zc_all}; wet {zc_wet}\n"
          "size = edge of the regular cell of that area (quads sqrt(area), triangles sqrt(4 area / sqrt 3)); aspect = "
          "ratio of the mean lengths of opposite sides; skew = largest |corner angle - 90| (quads); nbr ratio = "
          "largest size ratio to an edge neighbour\n" + table + "\n\n")
    s += (f"ONE-CELL TAILS TRIMMED (trim_dead_ends, trimmed.npz: thin cells and pockets of at most "
          f"{trec['pocket_cells']} cells touching at most one other unit, removed until none is left; {trec['rounds']} "
          f"rounds with the clean-up): {trec['cells']} cells that the clean-up alone keeps, {trec['km2']:.0f} km2; "
          + ", ".join(f"{k} {v['cells']} cells ({v['km2']:.0f} km2)" for k, v in trec["by_region"].items()) + "\n\n")
    s += (f"FJORDS REMOVED (fjord_systems, fjords.npz: narrow dead-end systems with one mouth and pockets of at most "
          f"{frec['pocket_cells']} cells at their ends, pieces above {frec['max_km2']:.0f} km2 put back, only the "
          f"named cells protected" + "".join(f", {k['name']} {k['cells']} cells ({k['km2']:.0f} km2) kept by name"
                                             for k in frec.get("keep", []))
          + f"; {frec['rounds']} rounds with the one-cell trim and the clean-up): {frec['cells']} "
          f"cells, {frec['km2']:.0f} km2 ({frec['widened_removed']} of them opened by the passage rule; neck guard: "
          f"{frec['neck_guard']['restored_cells']} removed cells put back so the rule leaves no channel one "
          f"cell wide, {frec['neck_guard']['new_necks_left']} new one-cell necks left); "
          + ", ".join(f"{k} {v['cells']} cells ({v['km2']:.0f} km2)" for k, v in frec["by_region"].items()))
    if "strips" in frec:
        s += ("; ONE-CELL STRIPS (strip_rule, in every round of the loop: dead ends one cell wide removed with the "
              "pocket behind them up to the area cap, rings round islands and passages one cell wide closed): "
              + "; ".join(f"{x['kind']} at ({x['at'][0]:.2f}, {x['at'][1]:.2f}) {x['cells']} cells {x['km2']:.0f} km2"
                          + (f" + pocket {x['pocket_cells']} cells {x['pocket_km2']:.0f} km2" if x["pocket_cells"]
                             else "")
                          + f" {x['action']}" for x in frec["strips"]["removed"] + frec["strips"]["left"]))
    s += "\n\n"
    if xrec:
        s += ("STRAIT CLOSURES (named, the cells with the centre in the polygon made land and frozen): "
              + "; ".join(f"{c_['name']} {c_['wet_closed']} wet cells closed ({c_['km2_closed']:.0f} km2)"
                          for c_ in xrec) + "\n\n")
    if wrec is not None:
        s += (f"PASSAGE RULE (widen_passages, passage_min_cells = {wrec['cells']}: small islands (<= "
              f"{SMALL_ISLAND_CELLS} cells) protected, the cell with the least GSHHS land opened)\n"
              + "".join(f"- round {r['round']}: {r['passages']} passages ({r['pools']} between pools, {r['island']} "
                        f"round an island): {r['cells_opened']} cells opened, {r['small_islands_removed']} small "
                        f"islands made water; necks by the shore rule: {r['shore_actions']}, "
                        f"{r['necks_without_candidate']} without a cell to open\n" for r in wrec["rounds"])
              + f"- in all {wrec['opened_cells']} cells ({wrec['opened_km2']:.0f} km2) became water; left: "
              f"{len(wrec['left'])}\n"
              + "".join(f"  {q['region']:<33} passages {q['passages_round1']:>4}, cells {q['cells_opened']:>4}, "
                        f"{q['km2']:>8.0f} km2, left {q['left']}\n" for q in wrec["by_region"]) + "\n")
    s += f"ONE-CELL PASSAGES (after the passage rule)\n{ptext}\n\n"
    s += ("FILES\n"
          "- raw.npz          the kept mesh (meshom.compete._load), src_elem / src_node: ids in the all-cell mesh\n"
          "- depth.npy        node depth (m, positive down) = aux3d.out's\n"
          "- zones.npy        zone per element (elem2d.out order)\n"
          + ("- openings.npy     per element (elem2d.out order): k = a channel cell of the k-th opening, 0 elsewhere\n"
             if ops else "")
          + ("- widened.npy      per element (elem2d.out order): the round in which the passage rule opened it, 0 = "
             "wet by the rule or an opening\n" if wrec is not None else "")
          + ("- channel.npy      per element (elem2d.out order): 1 = a cell of a strait channel or block\n"
             if cmark is not None else "")
          + "- fesom/           nod2d.out, elem2d.out, aux3d.out (FESOM3 format; fesom_ini writes the rest)\n"
          "- write_checks.json  counts, clean-up, depth record, fesom3_checks, zone table, every rule's record\n"
          "- READY.txt        md5 and counts\n\n")
    s += (f"CHECKS\n- fesom3_checks stop {stop}; water components {c['water_components']}; "
          f"elements with < 2 neighbours {c['elems_lt2_neighbours']}; quads non-convex on the sphere "
          f"{c['quads_nonconvex_sphere']}; elements not clockwise {c['elems_not_clockwise']}\n")
    return s
