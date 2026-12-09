"""A cap-and-petals mesh from its config: the lattice step (the all-cell lattice and its GSHHS cover) and the build
(strait channels, the insert block, sills, the wet mask, the cleaning rules, the depth, the FESOM3 folder).

Rules shared by every config are the constants below (each has a row in docs/decisions.md); what differs between
meshes is in the config: the lattice, the named openings, closures and fjord keep polygons, the strait channels, the
insert block and its depth variant, the sills, the coastal smoothing's keep boxes, the levels.
"""
import json
import time
from pathlib import Path

import numpy as np

from meshom.cappetal import config as CF
from meshom.cappetal import lattice, wetmask
from meshom.cappetal.pipeline import mesh_folder

PASSAGE_MIN_CELLS = 2         # every through-passage narrower than this many cells is widened (no one-cell channel)
SMOOTH_PASSES = 4             # volume-conserving depth smoothing passes (meshom.bathymetry.depth_policy)
MIN_DEPTH_M = 10.0            # the depth floor: the depth of MIN_LAYERS levels, at least this
MIN_LAYERS = 4
BOX_FACTOR = 2.0              # node depth: GEBCO box half-width = BOX_FACTOR x half the node's mean edge length
FJORD_RULE = dict(pocket_cells=30, max_km2=2000.0, strips=True)   # clean.fjord_rule (with the one-cell strip rule)
WET_TEXT = ("Wet rule (meshom.cappetal.wetmask): land if GSHHS f land (level 1 + level 5 Antarctica to the ice front; "
            "lakes count as land) covers more than 0.5 of the cell's area (area fraction on the sphere: 16 x 16 points "
            "of the cell's bilinear map, exact point-in-polygon; cells without a coastline in their box: one test); "
            "an island (GSHHS polygon) of at least 0.25 of the area of the cell it covers most keeps that cell as land.")


def island_km2(cover):
    """Per cell of the all-cell mesh: the area (km2) of the GSHHS polygon covering the largest share of it (0: none)."""
    c, g, f = cover["cov_cell"], cover["cov_group"], cover["cov_frac"]
    o = np.lexsort((-f, c))
    first = o[np.r_[True, c[o][1:] != c[o][:-1]]]
    out = np.zeros(len(cover["frac"]))
    out[c[first]] = cover["group_area_km2"][g[first]]
    return out


def _cover_path(cfg, lat_path) -> Path:
    return Path(cfg["data"]["cache_dir"]) / f"cover_{lattice.file_md5(lat_path)[:12]}.npz"


def cover_of(cfg, mesh, lat_path, land_fn, log=print) -> dict:
    """The GSHHS cover of the lattice (wetmask.land_cover), cached in cache_dir under the lattice file's md5."""
    p = _cover_path(cfg, lat_path)
    if p.exists():
        cover = wetmask.load_cover(p)
        assert len(cover["frac"]) == mesh.n_elems, p
        return cover
    t0 = time.time()
    cover = wetmask.land_cover(mesh, land_fn(), log=log)
    p.parent.mkdir(parents=True, exist_ok=True)
    wetmask.save_cover(p, cover)
    log(f"cover of {mesh.n_elems} cells into {p} ({time.time() - t0:.0f} s)")
    return cover


def make_lattice(cfg, log=print):
    """The lattice step: the all-cell lattice into lattice.lattice_path (unless that file exists; [data] lattice_file
    names a file to use instead) and its GSHHS cover."""
    from meshom.cappetal import cap
    t0 = time.time()
    cache = Path(cfg["data"]["cache_dir"])
    cache.mkdir(parents=True, exist_ok=True)
    lp = lattice.lattice_path(cfg)
    if not lp.exists():
        if cfg["data"].get("lattice_file"):
            raise FileNotFoundError(lp)
        cap.set_land_source(cfg["data"]["gshhs_dir"], cache)
        m, z, info = lattice.build(cfg["lattice"], cache, log)
        lattice.save(lp, m, z, info)
        log(f"lattice into {lp} ({time.time() - t0:.0f} s)")
    m, _, _ = lattice.load(lp)
    cover_of(cfg, m, lp, lambda: wetmask.Land(cfg["data"]["gshhs_dir"], log=log), log)
    log(f"lattice step done ({time.time() - t0:.0f} s); lattice md5 {lattice.file_md5(lp)}")


def gshhs_extras(out, cover, grec, rec):
    """The GSHHS mask of every cell of the all-cell mesh into OUT/gshhs_mask.npz (land_frac, cell_km2, forced = land
    only by the island criterion, coastal = sampled) and the islands meeting the criterion; a README section."""
    isl = grec["islands"]
    np.savez_compressed(out / "gshhs_mask.npz", land_frac=cover["frac"].astype(np.float32),
                        cell_km2=cover["cell_km2"].astype(np.float32), forced=grec["forced"],
                        coastal=cover["coastal"], island_cell=np.array([r["cell"] for r in isl], np.int64),
                        island_area_km2=np.array([r["area_km2"] for r in isl]),
                        island_gid=np.array([r["gid"] for r in isl]),
                        island_cell_frac=np.array([r["cell_frac"] for r in isl]),
                        island_forced=np.array([r["forced"] for r in isl]))
    w = rec.get("passage_widening", {})
    lost = list(w.get("small_islands", []))
    txt = ("\nGSHHS WET MASK (gshhs_mask.npz: per cell of the all-cell mesh, raw.npz src_elem maps the kept cells)\n"
           f"- land by the half rule: {grec['land_by_half']} cells; islands meeting the criterion (area >= "
           f"{grec['island_frac']} x their most covered cell): {grec['islands_meeting_criterion']}, of them "
           f"{grec['forced_islands']} needed a forced cell ({grec['forced_cells']} cells made land below half land); "
           f"{grec['islands_below_criterion']} smaller polygons under water.\n"
           f"- passage rule: {len(lost)} small islands made water ("
           + ", ".join(f"{k} {sum(x.get('rule') == k for x in lost)}" for k in ("both_small", "alone", "fallback"))
           + f"); passages left: {len(w.get('left', []))}.\n")
    with open(out / "README.txt", "a") as f:
        f.write(txt)


def build(cfg, out_dir, log=print) -> dict:
    """The FESOM3 mesh folder of a config in out_dir."""
    from meshom.cappetal.straits import basin as SBA
    from meshom.cappetal.straits import boa as SBO
    from meshom.cappetal.straits import channel as SC
    from meshom.cappetal.straits import sill as SS

    t0 = time.time()
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    data, st = cfg["data"], cfg["straits"]
    gebco = data["gebco"]
    lp = lattice.lattice_path(cfg)
    m, z, info = lattice.load(lp)
    log(f"lattice {lp}: {m.n_nodes} nodes, {m.n_tris} tris, {m.n_quads} quads ({time.time() - t0:.0f} s)")
    land = {}

    def land_fn():
        if "f" not in land:
            land["f"] = wetmask.Land(data["gshhs_dir"], log=log)
        return land["f"]
    cover = cover_of(cfg, m, lp, land_fn, log)
    host_wet, _ = wetmask.gshhs_wet(cover)
    # strait channels: host nodes moved
    m, chan = SC.apply_many(m, tuple(st["channels"]), host_wet=host_wet)
    ctext = "".join(SC.readme_text(p) for p in chan["parts"])
    chook = SC.depth_hook_many(chan, gebco)
    patch = np.flatnonzero(chan["moved"])
    log(f"channels {list(chan['record'])} ({time.time() - t0:.0f} s)")
    # the insert block: nodes and quads appended
    kind = st["insert"]
    if kind == "basin":
        bmod, bspec = SBA, SBA.BASIN
        m, binfo = SBA.apply(m, bspec, host_wet=host_wet)
    elif kind == "boa":
        bmod, bspec = SBO, SBO.BOA
        m, binfo = SBO.apply(m, bspec, host_wet=host_wet if bspec.get("auto_mouths") else None)
    else:
        raise ValueError(f"[straits] insert {kind!r}: 'boa' or 'basin'")
    n = m.n_elems
    pad = lambda a: np.r_[np.asarray(a, bool), np.zeros(n - len(a), bool)]  # noqa: E731
    z = np.r_[np.asarray(z), np.zeros(n - len(z), np.asarray(z).dtype)]
    patch = np.union1d(patch, np.flatnonzero(binfo["moved"]))
    pre, post = bmod.depth_hooks(binfo, gebco)

    def hook(mesh, depth, src_node, floor):
        d, r1 = chook(mesh, depth, src_node, floor)
        d, r2 = post(mesh, d, src_node, floor)
        return d, {"channels": r1, kind: r2}
    log(f"{kind} block ({time.time() - t0:.0f} s)")
    # sills after the channels' and the block's depth
    preps = SS.prepare(tuple(st["sills"]), gebco, log)
    sh = SS.hook(preps)

    def hook_s(mesh, depth, src_node, floor):
        d, r1 = hook(mesh, depth, src_node, floor)
        d, r2 = sh(mesh, d, src_node, floor)
        return d, {"before_sills": r1, "sills": r2}
    channel = dict(wet=pad(chan["channel"]) | binfo["wet"], land=pad(chan["core_land"]) | binfo["land"],
                   depth=hook_s, depth_pre=pre, text=ctext + bmod.readme_text(binfo) + SS.readme_text(preps),
                   record={"channels": chan["record"], kind: binfo["record"],
                           "sills": {p["name"]: dict(S=p["S"], at=p["at"]) for p in preps}})
    depth_final = None
    if st.get("block_depth", "deep") == "shallow":       # the boa's channel at its shallow target
        if kind != "boa":
            raise ValueError("[straits] block_depth = 'shallow' needs insert = 'boa'")

        def depth_final(mesh, depth, src_node):
            pos = np.full(int(src_node.max()) + 1, -1, np.int64)
            pos[src_node] = np.arange(len(src_node))
            ids = np.array(list(post.fallback), np.int64)
            d = depth.copy()
            d[pos[ids]] = np.array([post.fallback[i] for i in ids])
            return d, (f"- The boa's channel at its shallow target (boa.Depth, shallow=True): {int((d != depth).sum())} "
                       "node depths differ from the deep variant, the mesh is the same.")
    # the wet mask: the cover of the moved and new cells made anew
    cover_p = wetmask.patch_cover(cover, m, patch, land_fn(), log=log)
    wet, grec = wetmask.gshhs_wet(cover_p)
    log(f"wet {int(wet.sum())} of {len(wet)} ({time.time() - t0:.0f} s)")
    shore = dict(land_frac=cover_p["frac"], cell_km2=cover_p["cell_km2"], island_km2=island_km2(cover_p))
    cl = cfg["clean"]
    fjords = dict(FJORD_RULE, **({"keep": cl["fjord_keep"]} if cl.get("fjord_keep") else {}))
    coast = cfg.get("depth", {}).get("coast_smooth_keep", [])
    notes = f"{cfg.get('name', out.name)}\n\n{cfg.get('about', '').strip()}\n\nBuilt by meshom.cappetal from " \
            f"{Path(cfg['_path']).name}; lattice {lp.name} (md5 {lattice.file_md5(lp)})."
    rec = mesh_folder(m, wet, out, gebco=gebco, shore=shore, fjords=fjords, zones=z, name=cfg.get("name", out.name),
                      notes=notes, wet_text=WET_TEXT, levels=cfg.get("depth", {}).get("levels", "core2"),
                      box_factor=BOX_FACTOR, min_depth_m=MIN_DEPTH_M, min_layers=MIN_LAYERS,
                      smooth_passes=SMOOTH_PASSES, openings=str(CF.openings_path(cfg)),
                      passage_min_cells=PASSAGE_MIN_CELLS, channel=channel, closures=cl.get("closures"),
                      coast_smooth={"keep": coast}, depth_final=depth_final)
    gshhs_extras(out, cover_p, grec, rec)
    for p in chan["parts"]:
        SC.save_lattice(out / f"channel_lattice_{p['record']['name'].lower().replace(' ', '_')}.npz", p)
    if kind == "basin":
        np.savez_compressed(out / "basin_block.npz", G=binfo["G"], RD=binfo["RD"], RB=binfo["RB"],
                            block_el=binfo["block_el"], land=np.flatnonzero(binfo["land"]),
                            wet=np.flatnonzero(binfo["wet"]),
                            record=np.array(json.dumps(dict(binfo["record"], depth=post.rec), default=float)))
    else:
        np.savez_compressed(out / "boa_block.npz", NID=binfo["NID"], rows_s=binfo["rows_s"],
                            rows_w=binfo["rows_w"], stations=binfo["stations"], block_el=binfo["block_el"],
                            land=np.flatnonzero(binfo["land"]), wet=np.flatnonzero(binfo["wet"]), D=post.D,
                            D30=post.D30, record=np.array(json.dumps(binfo["record"], default=float)))
    with open(out / "build.json", "w") as f:
        json.dump(dict(config=Path(cfg["_path"]).name, lattice=str(lp), lattice_info=info.get("grids"),
                       zone_table=rec["zone_table"], smallest_wet_cell=rec["smallest_wet_cell"],
                       triangles=rec["triangles"], seconds=round(time.time() - t0, 1)), f, indent=1, default=float)
    log(f"done {out.name} in {time.time() - t0:.0f} s")
    return rec
