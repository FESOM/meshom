"""Strait channels made of the host lattice: a strait the mesh does not resolve becomes a curvilinear channel of the
host grid's own lines. The host rows that enter the strait are squeezed smoothly into a narrow channel of `lanes` rows
and fan out again on the other side; the surrounding rows take up the freed length; only node positions change, the
topology stays the host's (all quads, nothing inserted).

An east-west strait in the band (a regular lon-lat lattice: 1/4 deg Mercator): only the latitudes of the row lines
move, meridian by meridian (a 1-D map per node column):
- along the strait a weight t per node column: 1 in the core (between the mouths), a smoothstep down to 0 over
  fade_cols host columns beyond each mouth; the lane height there is h_host * c^t (c = lane / host height), so it
  changes by about the same ratio from column to column;
- across, per column: the lanes get c^t, the tn rows beyond each bank grow geometrically back to the host height,
  and the length the squeeze frees goes to the other rows of a window of kw rows on each side as a stretch (1 + a b),
  b ramping in from the bank (over tn + 2 rows) and out to the window's edge (over its last 3 rows), with a per side
  so that the window's outer lines stay and the channel's centre goes to hc + t (axis - hc) (hc: the host centre of
  the channel rows).
A north-south strait (dir = "ns"): the same squeeze transposed, the longitudes of the column lines moving row by row
(along = latitude, across = longitude); its axis may be a list of points (along, across), the axis per node row
interpolated (np.interp, held at the end values beyond them), so the lanes follow a tilted straight line.
Wet mask: the GSHHS rule on the moved cells; in the core only the channel is water (core land: never opened by the
two-cell rule); core_land_lines = k: only the k host lines beside the channel on each side made land in the core
(default: the whole window); the channel lanes in the fade are forced wet where the host lanes hold water in that
column, or not at all (fade_force = "none": the lanes left to the wet rule); channel cells are pinned (no clean-up
rule removes them).
Depth: the two inner node lines of the channel take the strait's local sills (GEBCO, raw 15" pixels): per host column
span the deepest bottleneck between its two meridians (the strait's water within axis_band_deg of the axis), a node
the shallower of its two spans; the shallowest core span and its shallower neighbour (a two-span crest, so FESOM3's
node and element levels keep it) take the strait's sill (the deepest bottleneck between the two basins); the bank
lines in the core take the floor (the real section's coast); in the fade the inner lines blend t x sill profile +
(1 - t) x the normal node rule; elsewhere the normal rule. Applied after the depth smoothing, so the smoothing cannot
take the sill away.
"""
import numpy as np

from meshom.cappetal.straits import gebco as G

R_KM = 6371.0
KM_DEG = np.pi / 180 * R_KM
DLON = 0.25                      # the band's column width (deg)

GIBRALTAR = dict(name="Gibraltar", axis=35.96, width_km=24.0, lanes=3, core=(-6.0, -5.25), fade_cols=10, tn=4, kw=18,
                 west=(-7.5, -6.6, 35.6, 36.6), east=(-4.5, -3.2, 35.8, 36.6), axis_band_deg=0.5,
                 gebco_box=(-9.0, -2.0, 34.8, 37.2))
# Bab el Mandeb: north-south, the core the Perim narrows (12.6 - 13.1 N), whose centre runs NNW (43.42 E at 12.6 N,
# 43.18 E at 13.1 N); the axis takes half that tilt, 0.08 deg west of the narrows' centre line (43.32 -> 43.16 E over
# the core): 3 lanes of 9 km give a section on FESOM3's levels of 3.06 km2, near GEBCO's least (2.67 km2 at 12.79 N);
# "west" and "east" are the two basins (the Gulf of Aden, the deep Red Sea), as the sill's source and sink
BAB_EL_MANDEB = dict(name="Bab el Mandeb", dir="ns", axis=[(12.25, 43.40), (12.60, 43.32), (13.10, 43.16),
                                                            (13.70, 43.02)],
                     width_km=27.0, lanes=3, core=(12.60, 13.10), fade_cols=5, tn=3, kw=10,
                     west=(43.6, 44.1, 11.9, 12.2), east=(42.1, 42.5, 14.5, 14.75), axis_band_deg=0.35,
                     gebco_box=(40.0, 46.5, 10.6, 15.6), core_land_lines=1, fade_force="none")
CHANNELS = {"gibraltar": GIBRALTAR, "bab_el_mandeb": BAB_EL_MANDEB}


def _axis_per(x, axis):
    """The axis' across coordinate at the along coordinates x: a float, or np.interp through the points (along,
    across)."""
    if np.isscalar(axis):
        return np.full(len(x), float(axis))
    a = np.asarray(axis, float)
    return np.interp(x, a[:, 0], a[:, 1])


def _axis_mean(axis):
    return float(axis) if np.isscalar(axis) else float(np.mean(np.asarray(axis, float)[:, 1]))


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def along_t(lon, core, fade_cols, dlon=DLON):
    """1 between the core's meridians, a smoothstep down to 0 over fade_cols columns beyond each."""
    d = np.maximum(np.maximum(core[0] - lon, lon - core[1]), 0.0)
    return smoothstep(1.0 - d / (dlon * fade_cols))


def channel_lines(lats, axis, lanes):
    """Index of the south bank line: the `lanes` rows whose span is centred nearest the axis."""
    return min(range(len(lats) - lanes), key=lambda j: abs(0.5 * (lats[j] + lats[j + lanes]) - axis))


def moved_lats(lats, t, u, axis, j0, lanes, width_km, tn, kw, km_deg=KM_DEG):
    """Row-line latitudes per node column after the squeeze. lats (ny,) host row lines (the same for every column);
    t, u, axis (nx,) per node column: squeeze weight, centre weight, axis latitude. Returns LAT (ny, nx) (rows outside
    the window [j0 - kw, j1 + kw] unchanged), c_core (lane / host height in the core)."""
    j1 = j0 + lanes
    wh = np.diff(lats)
    c_core = (width_km / lanes) / (wh[j0:j1].mean() * km_deg)
    lo, hi = j0 - kw, j1 + kw
    assert lo >= 0 and hi < len(lats), (lo, hi, len(lats))
    rows = np.arange(lo, hi)
    ch = (rows >= j0) & (rows < j1)
    dist = np.where(rows < j0, j0 - rows, rows - j1 + 1)            # 1 = the first row beyond a bank
    edge = np.minimum(rows - lo, hi - 1 - rows)                     # 0 = the window's outer row
    bw = np.where(ch, 0.0, np.minimum(1.0, (edge + 1) / 4.0) * np.minimum(1.0, dist / (tn + 2.0)))
    hc = 0.5 * (lats[j0] + lats[j1])
    LAT = np.repeat(lats[:, None], len(t), 1).astype(np.float64)
    for i, (ti, ui, ax) in enumerate(zip(t, u, axis)):
        if ti <= 0 and ui <= 0:
            continue
        c = c_core ** ti
        prof = np.where(ch, c, np.where(dist <= tn, c ** np.clip(1 - dist / (tn + 1), 0, 1), 1.0))
        w = wh[lo:hi] * prof
        ctr = hc + ui * (ax - hc)
        cspan = w[ch].sum()
        for part, target in ((rows < j0, ctr - cspan / 2 - lats[lo]), (rows >= j1, lats[hi] - ctr - cspan / 2)):
            a = (target - w[part].sum()) / (w[part] * bw[part]).sum()
            w[part] = w[part] * (1 + a * bw[part])
        assert (w > 0).all(), f"column {i}: rows fold (min height {w.min():.4f} deg)"
        LAT[lo + 1:hi + 1, i] = lats[lo] + np.cumsum(w)
    return LAT, c_core


def _lonlat(P):
    r = np.linalg.norm(P, axis=1)
    return np.degrees(np.arctan2(P[:, 1], P[:, 0])), np.degrees(np.arcsin(np.clip(P[:, 2] / r, -1, 1))), r


def host_lattice(points, box):
    """The band's regular lattice in box (lon0, lon1, lat0, lat1): lons (nx,), lats (ny,), node id grid (ny, nx)."""
    lon, lat, _ = _lonlat(points)
    m = np.flatnonzero((lon > box[0]) & (lon < box[1]) & (lat > box[2]) & (lat < box[3]))
    lons = np.unique(np.round(lon[m] / DLON) * DLON)
    la = np.sort(lat[m])
    lats = la[np.r_[True, np.diff(la) > 1e-5]]
    i = np.rint((lon[m] - lons[0]) / DLON).astype(int)
    j = np.searchsorted(lats, lat[m] - 1e-5)
    assert np.allclose(lats[j], lat[m], atol=1e-5) and np.allclose(lons[i], lon[m], atol=1e-6)
    grid = np.full((len(lats), len(lons)), -1, np.int64)
    grid[j, i] = m
    assert (grid >= 0).all(), "the box holds no complete lattice"
    return lons, lats, grid


def _lattice_cells(mesh, grid, nlat, nlon):
    """(cell (nlat-1, nlon-1): element id of each lattice cell, j = its lowest row, i = its lowest column; nj, ni:
    the lattice row and column of each mesh node, -1 off the lattice)."""
    ids = grid.ravel()
    T = mesh.n_tris
    nj = np.full(mesh.n_nodes, -1, np.int64)
    ni = np.full(mesh.n_nodes, -1, np.int64)
    nj[ids] = np.repeat(np.arange(nlat), nlon)
    ni[ids] = np.tile(np.arange(nlon), nlat)
    q = mesh.quads
    qk = np.flatnonzero((nj[q] >= 0).all(1))
    cj, ci = nj[q[qk]].min(1), ni[q[qk]].min(1)
    assert ((nj[q[qk]].max(1) - cj) == 1).all() and ((ni[q[qk]].max(1) - ci) == 1).all()
    cell = np.full((nlat - 1, nlon - 1), -1, np.int64)
    cell[cj, ci] = qk + T
    return cell


def apply(mesh, spec, host_wet=None):
    """Move the nodes of the all-cell mesh `mesh` (meshom Mesh: triangles, then quads) for one channel (spec as
    GIBRALTAR: east-west with a constant axis latitude; dir = "ns": north-south). host_wet: the host's wet mask per
    element (the fade lanes are forced wet only in columns where the host lanes hold water). Returns (moved mesh,
    info): info holds the element masks (moved, channel, channel_core, channel_fade, core_land), the lattice and the
    record."""
    from meshom.mesh import Mesh

    if spec.get("dir", "ew") == "ns":
        return _apply_ns(mesh, spec, host_wet)
    ax, lanes, core, L = spec["axis"], spec["lanes"], spec["core"], spec["fade_cols"]
    kw, tn = spec["kw"], spec["tn"]
    dlat = DLON * np.cos(np.radians(ax))                    # about one row
    box = (core[0] - (L + 3) * DLON - 0.1, core[1] + (L + 3) * DLON + 0.1, ax - (kw + lanes + 6) * dlat,
           ax + (kw + lanes + 6) * dlat)
    lons, lats, grid = host_lattice(mesh.points, box)
    j0 = channel_lines(lats, ax, lanes)
    j1 = j0 + lanes
    t = along_t(lons, core, L)
    LAT, c_core = moved_lats(lats, t, t, np.full(len(lons), ax), j0, lanes, spec["width_km"], tn, kw)
    P = mesh.points.copy()
    ids = grid.ravel()
    lon, _, r = _lonlat(P[ids])
    la = np.radians(LAT.ravel())
    lo = np.radians(lon)
    P[ids] = r[:, None] * np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
    moved_node = np.zeros(mesh.n_nodes, bool)
    moved_node[ids[np.abs(LAT.ravel() - np.repeat(lats, len(lons))) > 1e-12]] = True
    T = mesh.n_tris
    q = mesh.quads
    cell = _lattice_cells(mesh, grid, len(lats), len(lons))
    n = mesh.n_elems
    moved = np.zeros(n, bool)
    moved[T + np.flatnonzero(moved_node[q].any(1))] = True
    if T:
        moved[:T] = moved_node[mesh.tris].any(1)
    cc = lons[:-1] + 0.5 * DLON
    core_col = (cc >= core[0]) & (cc <= core[1])
    fade_col = (along_t(cc, core, L) > 0) & ~core_col
    rows = np.arange(len(lats) - 1)
    ch_row = (rows >= j0) & (rows < j1)
    win_row = (rows >= j0 - kw) & (rows < j1 + kw)

    def mask(sel):
        m = np.zeros(n, bool)
        e = cell[sel]
        m[e[e >= 0]] = True
        return m
    chan_core = mask(ch_row[:, None] & core_col[None, :])
    chan_fade_all = mask(ch_row[:, None] & fade_col[None, :])
    if spec.get("core_land_lines") is not None:            # only the lines beside the channel
        kl = spec["core_land_lines"]
        win_row = (rows >= j0 - kl) & (rows < j1 + kl)
    core_land = mask(win_row[:, None] & core_col[None, :] & ~ch_row[:, None])
    if spec.get("fade_force") == "none":                   # fade lanes left to the wet rule (no forced cell)
        chan_fade = np.zeros(n, bool)
    elif host_wet is not None:                             # fade lanes: only columns where the host lanes are wet
        hw = np.zeros_like(cell, bool)
        hw[cell >= 0] = np.asarray(host_wet, bool)[cell[cell >= 0]]
        col_ok = hw[j0:j1].any(0)
        chan_fade = mask(ch_row[:, None] & (fade_col & col_ok)[None, :])
    else:
        chan_fade = chan_fade_all
    out = Mesh(P, mesh.tris, mesh.quads, mesh.node_flag, mesh.tri_zone)
    rec = {"name": spec["name"], "axis_lat": ax, "width_km": spec["width_km"], "lanes": lanes,
           "lane_km": spec["width_km"] / lanes, "c_core": float(c_core), "core": list(core), "fade_cols": L,
           "tn": tn, "kw": kw, "rows": [int(j0), int(j1)], "row_lats_host": [float(lats[j0]), float(lats[j1])],
           "window_lat": [float(lats[j0 - kw]), float(lats[j1 + kw])],
           "moved_lon": [float(lons[t > 0][0]), float(lons[t > 0][-1])],
           "moved_nodes": int(moved_node.sum()), "moved_cells": int(moved.sum()),
           "channel_core_cells": int(chan_core.sum()), "channel_fade_cells": int(chan_fade.sum()),
           "channel_fade_cells_all": int(chan_fade_all.sum()), "core_land_cells": int(core_land.sum())}
    info = dict(moved=moved, channel=chan_core | chan_fade, channel_core=chan_core, channel_fade=chan_fade,
                core_land=core_land, lons=lons, lats=lats, LAT=LAT, grid=grid, cell=cell, j0=j0, j1=j1, t=t,
                spec=spec, record=rec)
    return out, info


def _apply_ns(mesh, spec, host_wet=None):
    """apply() for a north-south strait (dir="ns"): the squeeze transposed (module docstring). info as apply's, with
    G (across x along: the node grid transposed), along (the row latitudes) and LON (the moved column longitudes)."""
    from meshom.mesh import Mesh

    axs, lanes, core, L = spec["axis"], spec["lanes"], spec["core"], spec["fade_cols"]
    kw, tn = spec["kw"], spec["tn"]
    am = _axis_mean(axs)
    lat_c = 0.5 * (core[0] + core[1])
    dlat = DLON * np.cos(np.radians(lat_c))
    box = (am - (kw + lanes + 6) * DLON, am + (kw + lanes + 6) * DLON, core[0] - (L + 3) * dlat - 0.1,
           core[1] + (L + 3) * dlat + 0.1)
    lons, lats, grid = host_lattice(mesh.points, box)
    i0 = channel_lines(lons, am, lanes)
    i1 = i0 + lanes
    drow = float(np.mean(np.diff(lats)))
    t = along_t(lats, core, L, drow)
    kmdeg = KM_DEG * np.cos(np.radians(lat_c))
    LONT, c_core = moved_lats(lons, t, t, _axis_per(lats, axs), i0, lanes, spec["width_km"], tn, kw, km_deg=kmdeg)
    LON = LONT.T                                            # (ny, nx)
    P = mesh.points.copy()
    ids = grid.ravel()
    _, la_d, r = _lonlat(P[ids])
    la = np.radians(la_d)
    lo = np.radians(LON.ravel())
    P[ids] = r[:, None] * np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
    moved_node = np.zeros(mesh.n_nodes, bool)
    moved_node[ids[np.abs(LON.ravel() - np.tile(lons, len(lats))) > 1e-12]] = True
    T = mesh.n_tris
    q = mesh.quads
    cell = _lattice_cells(mesh, grid, len(lats), len(lons))
    n = mesh.n_elems
    moved = np.zeros(n, bool)
    moved[T + np.flatnonzero(moved_node[q].any(1))] = True
    if T:
        moved[:T] = moved_node[mesh.tris].any(1)
    rc = 0.5 * (lats[:-1] + lats[1:])
    core_row = (rc >= core[0]) & (rc <= core[1])
    fade_row = (along_t(rc, core, L, drow) > 0) & ~core_row
    cols = np.arange(len(lons) - 1)
    ch_col = (cols >= i0) & (cols < i1)
    win_col = (cols >= i0 - kw) & (cols < i1 + kw)

    def mask(sel):
        m = np.zeros(n, bool)
        e = cell[sel]
        m[e[e >= 0]] = True
        return m
    chan_core = mask(core_row[:, None] & ch_col[None, :])
    chan_fade_all = mask(fade_row[:, None] & ch_col[None, :])
    if spec.get("core_land_lines") is not None:
        kl = spec["core_land_lines"]
        win_col = (cols >= i0 - kl) & (cols < i1 + kl)
    core_land = mask(core_row[:, None] & win_col[None, :] & ~ch_col[None, :])
    hw = np.zeros_like(cell, bool)
    if host_wet is not None:
        hw[cell >= 0] = np.asarray(host_wet, bool)[cell[cell >= 0]]
    if spec.get("fade_force") == "none":
        chan_fade = np.zeros(n, bool)
    elif host_wet is not None:
        row_ok = hw[:, i0:i1].any(1)
        chan_fade = mask((fade_row & row_ok)[:, None] & ch_col[None, :])
    else:
        chan_fade = chan_fade_all
    out = Mesh(P, mesh.tris, mesh.quads, mesh.node_flag, mesh.tri_zone)
    rec = {"name": spec["name"], "dir": "ns", "axis_points": None if np.isscalar(axs) else [list(p) for p in axs],
           "axis_lon": am, "width_km": spec["width_km"], "lanes": lanes, "lane_km": spec["width_km"] / lanes,
           "c_core": float(c_core), "core": list(core), "fade_rows": L, "tn": tn, "kw": kw,
           "cols": [int(i0), int(i1)], "col_lons_host": [float(lons[i0]), float(lons[i1])],
           "window_lon": [float(lons[i0 - kw]), float(lons[i1 + kw])],
           "moved_lat": [float(lats[t > 0][0]), float(lats[t > 0][-1])],
           "moved_nodes": int(moved_node.sum()), "moved_cells": int(moved.sum()),
           "channel_core_cells": int(chan_core.sum()), "channel_fade_cells": int(chan_fade.sum()),
           "channel_fade_cells_all": int(chan_fade_all.sum()), "core_land_cells": int(core_land.sum())}
    info = dict(moved=moved, channel=chan_core | chan_fade, channel_core=chan_core, channel_fade=chan_fade,
                core_land=core_land, lons=lons, lats=lats, LON=LON, grid=grid, G=grid.T, along=lats, cell=cell,
                j0=i0, j1=i1, t=t, spec=spec, record=rec)
    return out, info


# ---------------------------------------------------------------------------------------------- depth

def span_sills(spec, lons, g):
    """The strait's local sill per host column span [lons[i], lons[i+1]] (m; 0 where no water): the deepest d such
    that a 4-connected path of GEBCO pixels (g: gebco.Gebco) with depth >= d joins the span's west meridian to its
    east meridian inside the span, using the water within axis_band_deg of the axis (the window's largest water
    body). North-south: the same with parallels."""
    if spec.get("dir", "ew") == "ns":                      # transposed: rows of D = longitudes, columns = latitudes
        LO = g.lon[None, :] - _axis_per(g.lat, spec["axis"])[:, None]
        D = np.where(np.abs(LO) <= spec["axis_band_deg"], g.D, 0.0).T
        gx = g.lat
    else:
        band = np.abs(g.lat - spec["axis"]) <= spec["axis_band_deg"]
        D = g.D[band]
        gx = g.lon
    out = np.zeros(len(lons) - 1)
    for i in range(len(lons) - 1):
        cols = np.flatnonzero((gx >= lons[i]) & (gx <= lons[i + 1]))
        if len(cols) < 2:
            continue
        sub = D[:, cols]
        src = np.zeros_like(sub, bool)
        snk = np.zeros_like(sub, bool)
        src[:, 0] = sub[:, 0] > 0
        snk[:, -1] = sub[:, -1] > 0
        if src.any() and snk.any():
            out[i] = G.gebco_sill(sub, src, snk)
    return out


def depth_hook(info, gebco_path):
    """A callable(mesh, depth, src_node, floor) -> (depth, record) for the pipeline's channel option: the channel
    depth of the module docstring on the kept mesh (src_node: all-cell node id of each kept node)."""
    spec, t, j0, j1 = info["spec"], info["t"], info["j0"], info["j1"]
    lons, grid = info.get("along", info["lons"]), info.get("G", info["grid"])     # along lines; node grid across x along
    g = G.Gebco(spec["gebco_box"], gebco_path, stride=1)
    sp = span_sills(spec, lons, g)
    sp_node = np.r_[sp[0], np.minimum(sp[:-1], sp[1:]), sp[-1]]     # a node: the shallower of its two spans
    core = spec["core"]
    core_node = (lons >= core[0] - 1e-9) & (lons <= core[1] + 1e-9)
    # the strait's sill (the deepest bottleneck between the two basins): the span sills can exceed it (a path through
    # one span need not meet the next span's path on their shared meridian), so the crest below takes it
    LO, LA = np.meshgrid(g.lon, g.lat)
    box = lambda b: (LO >= b[0]) & (LO <= b[1]) & (LA >= b[2]) & (LA <= b[3]) & (g.D > 0)  # noqa: E731
    sill = G.gebco_sill(g.D, box(spec["west"]), box(spec["east"]))
    # the crest is two spans long: FESOM3 puts an element's bottom at the shallowest of its nodes' levels and a node at
    # the deepest of its elements, so a one-span crest between deeper spans is taken down to the shallower neighbour's
    # level; the second span is the crest span's shallower neighbour
    cspan = np.flatnonzero(core_node[:-1] & core_node[1:])
    ic = int(cspan[np.argmin(sp[cspan])])
    nb = [k for k in (ic - 1, ic + 1) if 0 <= k < len(sp)]
    i2 = min(nb, key=lambda k: sp[k])
    ca = min(ic, i2)
    sp_node[ca:ca + 3] = np.minimum(sp_node[ca:ca + 3], sill)

    def hook(mesh, depth, src_node, floor):
        pos = np.full(int(src_node.max()) + 1, -1, np.int64)
        pos[src_node] = np.arange(len(src_node))
        d = depth.copy()
        cols = np.flatnonzero(t > 0)
        rows_in = range(j0 + 1, j1)
        rec_cols = []
        for i in cols:
            for j in range(j0, j1 + 1):
                a = grid[j, i]
                k = pos[a] if a < len(pos) else -1
                if k < 0:
                    continue
                if j in rows_in:
                    d[k] = t[i] * max(sp_node[i], floor) + (1 - t[i]) * depth[k]
                elif core_node[i]:
                    d[k] = floor
            rec_cols.append([round(float(lons[i]), 3), round(float(t[i]), 3), round(float(sp_node[i]), 1)])
        d = np.maximum(d, floor)
        rec = {"span_sills_m": [[round(float(0.5 * (lons[i] + lons[i + 1])), 3), round(float(sp[i]), 1)]
                                for i in cols[:-1]],
               "node_columns": rec_cols, "span_sill_min_m": float(sp[cspan].min()), "strait_sill_m": float(sill),
               "crest_nodes": [float(lons[ca]), float(lons[ca + 2])]}
        return d, rec
    hook.span_sills, hook.sill = sp, sill
    return hook


def readme_text(info):
    r = info["record"]
    if r.get("dir") == "ns":
        return (f"- Strait channel {r['name']} (north-south): the host columns {r['cols'][0]}-{r['cols'][1]} of the "
                f"lattice (longitudes {r['col_lons_host'][0]:.2f}-{r['col_lons_host'][1]:.2f} E) squeezed into "
                f"{r['lanes']} lanes of {r['lane_km']:.1f} km along the axis {r['axis_points'] or str(r['axis_lon']) + ' E'}"
                f" between the parallels {r['core'][0]} and {r['core'][1]} N (the core: only the channel is water, "
                f"{r['core_land_cells']} core cells made land and never opened), a smoothstep fade over "
                f"{r['fade_rows']} host rows beyond each mouth, the columns beside the channel growing back over "
                f"{r['tn']} columns and the freed width spread over {r['kw']} columns on each side; only longitudes "
                f"move ({r['moved_nodes']} nodes, {r['moved_cells']} cells); the GSHHS cover of the moved cells made "
                f"anew; {r['channel_core_cells']} channel cells in the core and {r['channel_fade_cells']} lane cells in "
                f"the fade forced wet and pinned. Depth as in the east-west channels, the span sills between "
                f"parallels.\n")
    return (f"- Strait channel {r['name']}: the host rows {r['rows'][0]}-{r['rows'][1]} of the lattice (latitudes "
            f"{r['row_lats_host'][0]:.3f}-{r['row_lats_host'][1]:.3f} N) squeezed into {r['lanes']} lanes of "
            f"{r['lane_km']:.1f} km round the axis {r['axis_lat']} N between the meridians {r['core'][0]} and "
            f"{r['core'][1]} (the core: only the channel is water, {r['core_land_cells']} core cells made land and "
            f"never opened), a smoothstep fade over {r['fade_cols']} host columns beyond each mouth, the rows beside "
            f"the channel growing back over {r['tn']} rows and the freed length spread over {r['kw']} rows on each "
            f"side; only latitudes move ({r['moved_nodes']} nodes, {r['moved_cells']} cells in lon "
            f"{r['moved_lon'][0]} - {r['moved_lon'][1]}, lat {r['window_lat'][0]:.2f} - {r['window_lat'][1]:.2f}); the "
            f"GSHHS cover of the moved cells made anew; {r['channel_core_cells']} channel cells in the core and "
            f"{r['channel_fade_cells']} lane cells in the fade forced wet and pinned. Depth: the two inner node lines "
            f"take the strait's local sills (GEBCO, per host column span the deepest bottleneck between its meridians; "
            f"a node the shallower of its two spans; the shallowest core span and its shallower neighbour the strait's "
            f"sill), the bank lines in the core the floor, the fade blends to the node rule by the fade weight; applied "
            f"after the smoothing (channel.npy marks the cells; channel_lattice_*.npz holds the lattice before and "
            f"after).\n")


def save_lattice(path, info):
    if "LON" in info:                                       # north-south: the moved column longitudes
        np.savez_compressed(path, lons=info["lons"], lats=info["lats"], LON=info["LON"], grid=info["grid"],
                            cell=info["cell"], t=info["t"], j0=info["j0"], j1=info["j1"],
                            record=np.array(repr(info["record"])))
        return
    np.savez_compressed(path, lons=info["lons"], lats=info["lats"], LAT=info["LAT"], grid=info["grid"],
                        cell=info["cell"], t=info["t"], j0=info["j0"], j1=info["j1"],
                        record=np.array(repr(info["record"])))


def apply_many(mesh, names, host_wet=None):
    """Several channels (CHANNELS keys, in order) in one mesh: each moves its own window (they must not overlap).
    Returns (mesh, info): info holds the merged element masks (moved, channel, core_land), parts (each channel's
    info), record (name -> record)."""
    parts = []
    for nm in names:
        mesh, inf = apply(mesh, CHANNELS[nm], host_wet=host_wet)
        parts.append(inf)
    moved = np.zeros(mesh.n_elems, bool)
    for p in parts:
        assert not (moved & p["moved"]).any(), "two channel windows overlap"
        moved |= p["moved"]
    info = dict(moved=moved, channel=np.any([p["channel"] for p in parts], 0),
                core_land=np.any([p["core_land"] for p in parts], 0), parts=parts,
                record={p["record"]["name"]: p["record"] for p in parts})
    return mesh, info


def depth_hook_many(info, gebco_path):
    """The channels' depth hooks one after the other (their windows are apart)."""
    hooks = [(p["record"]["name"], depth_hook(p, gebco_path)) for p in info["parts"]]

    def hook(mesh, depth, src_node, floor):
        d, rec = depth, {}
        for nm, h in hooks:
            d, rec[nm] = h(mesh, d, src_node, floor)
        return d, rec
    return hook
