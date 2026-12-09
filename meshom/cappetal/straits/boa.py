"""The boa: the Dardanelles, the Sea of Marmara and the Bosphorus as one insert block (straits.insert) from the Aegean
to the Black Sea.

Geometry:
- Mouths of 2 lanes on 3 host nodes, placed from the geography (insert.find_mouth on the host's wet mask): mouth A on
  the column line nearest the Dardanelles' Aegean entrance, mouth B on the row line of the Black Sea's first water row
  nearest the Bosphorus' exit; the host's water beside the mouths' end nodes kept (keep_ends); the host's nodes move
  only round the two mouths (the pinch, A = 0.3).
- The axis one hook: a 5 km lead from mouth A, one convex curve to a turn at 40.7 N, a straight leg north into mouth
  B (the Bosphorus' funnel in the straight part; no S-bend).
- The widths from a design of 16 even spans (funnel 4, narrows 1, ramp 2, middle 2, ramp 2, narrows 1, funnel 4):
  the Dardanelles 8.8 km wide, the Bosphorus 4.4 km, Marmara's free width 14 km; the funnels geometric from the
  narrows to the mouths' own widths but at most 12 km wider per span (bank angle and skew <= about 20 deg); linear
  in log(width) between stations. Rows about 20 km long along the axis, at most 3 x the local lane width (growing back
  by at most 0.3 km per km of the axis).
- The host cells the block overlaps are land and frozen (never opened by the two-cell rule); the block's cells and
  the host cells next to each chain on the host side are water and pinned. The two openings of the base mesh that
  joined Marmara to the Aegean across Gallipoli are dropped (the boa replaces them).
- The Black Sea joins the ocean through the boa; the Sea of Azov stays out: the Kerch Strait's row of cells at 45.23 N
  is land and frozen ("close"), so Azov is a separate body and the clean-up drops it.

Depth (GEBCO 15" pixels; the real route a polyline Dardanelles -> Marmara -> Bosphorus on GEBCO's thalweg; the
block's rows mapped onto it piecewise linearly: narrows 1 onto the Dardanelles, the ramps and the wide part onto
Marmara, narrows 2 onto the Bosphorus), per lane line k (0 and K the banks, the others inner lines):
- narrows (each found against its own side's least width): the inner lines take GEBCO's local sill between the real
  positions of two neighbouring rows (the deepest bottleneck in the strait's corridor between the two cross lines; a
  node the shallower of its two spans), the strait's own sill on a two-span crest (FESOM3's levels erode a one-span
  crest), then no node deeper than both of its neighbours inside the narrows (pits filled from above); a narrows
  whose crest is at the floor stays flat at the floor (no level step in a 4-layer channel); banks at the floor;
- Marmara (the wide part): the real cross-section at the mapped position stretched onto the block: an inner line the
  mean GEBCO depth of the band of width 1 / K across the section's wet extent centred on it (islands as 0), banks at
  the floor; the ramps blend the narrows' end and Marmara's section geometrically by the width fraction;
- funnels: geometric blend from the narrows' end to the host's depth at the chain node of the same line;
- then along each line a cap carried from the narrows outward that only makes nodes shallower, counted in FESOM3's
  levels (CORE2): min(6, 1 + x / 2) levels per row from a cap at level index x (small steps where the layers are thin);
  the chain nodes are the host's and stay; then the floor. A narrows of 2 node rows (one span) at the floor takes the
  crest's third row from its shallower neighbour, set to the floor and made a source of the cap (else FESOM3 puts the
  span's cells one level deeper: each node takes the deepest level of its cells, an element the shallowest of its
  nodes').
The shallow variant: every node of the narrows, the ramps and Marmara at the floor (30 m), the funnels and the cap as
above. Both applied after the depth smoothing (a pre-hook puts the main target in before the smoothing, so the host
nodes near the mouths are not averaged with a land depth).
"""
import numpy as np

from meshom.cappetal.straits import gebco as G
from meshom.cappetal.straits import insert as SI

PINCH = dict(A=0.3, Y=6, X=4, Xb=2)
# the real route (lon, lat), on GEBCO 2024's thalweg
DARD = [(26.19, 40.03), (26.28, 40.07), (26.36, 40.11), (26.40, 40.15), (26.43, 40.20), (26.50, 40.24),
        (26.57, 40.30), (26.64, 40.37), (26.68, 40.41), (26.74, 40.45), (26.82, 40.48)]
MARM = [(26.82, 40.48), (27.2, 40.62), (27.6, 40.72), (28.0, 40.80), (28.5, 40.85), (28.9, 40.95), (29.0, 41.0)]
BOSP = [(29.0, 41.0), (29.02, 41.03), (29.045, 41.07), (29.06, 41.10), (29.07, 41.13), (29.09, 41.17), (29.12, 41.21),
        (29.14, 41.24)]
BOA = dict(
    name="boa", box=(23.3, 31.7, 37.8, 43.2),
    A=dict(line="col", at=26.25, first=39.996, lanes=2, side=+1, keep_ends=True, **PINCH),
    B=dict(line="row", at=41.511, first=29.0, lanes=2, side=-1, keep_ends=True, **PINCH),
    auto_mouths=dict(A=DARD[0], B=BOSP[-1], reach_km=120.0),
    axis="hook", lead_km=(5.0, 0.0), turn_lat=40.70, turn_radius_km=30.0, hook_along=0.5,
    lanes=2, row_km=20.0, skew_deg=None, cell_floor_km=0.0, aspect_max=3.0, aspect_slope=0.3, width_interp="geom",
    width_design=dict(parts=(4, 1, 2, 2, 2, 1, 4), narrows_km=(8.8, 4.4), mid_km=14.0, dmax_km=12.0),
    parts=(("dardanelles", DARD, 6.0), ("marmara", MARM, 40.0), ("bosphorus", BOSP, 3.0)),
    gebco_box=(25.9, 29.5, 39.85, 41.45), levels="core2", levels_per_row=6.0, ramp_w_km=None, narrows_per_side=True,
    drop_openings=("basin_27.38_40.47", "Marmara"),
    # cells (centre in the box) made land and frozen: the Kerch Strait's row at 45.23 N, so the Sea of Azov (joined to
    # the Black Sea by one GSHHS cell, widened to two) is a separate body and left out by the clean-up
    close=(("Kerch", (36.25, 37.25, 45.15, 45.32)),))


def apply(mesh, spec=BOA, log=print, host_wet=None):
    """Put the boa into the all-cell mesh `mesh` (meshom Mesh: triangles, then quads): the lattice nodes round the two
    mouths moved, the block's interior nodes appended after the mesh's nodes and its quads after the mesh's quads (so
    every old element keeps its id). Returns (mesh, info): info holds the element masks over the new mesh (wet:
    block cells and the mouths' host cells; land: erased host cells; moved: cells to cover anew), the node grid of
    the block (rows x lane lines, mesh node ids), the row positions and the record. host_wet (per element of `mesh`,
    the host's wet mask): needed by spec["auto_mouths"] (the mouths placed by insert.find_mouth from the geography)."""
    from meshom.cappetal.straits import channel as SC
    from meshom.insert.geom import Polyline
    from meshom.mesh import Mesh

    lons, lats, grid = SC.host_lattice(mesh.points, spec["box"])
    ny, nx = grid.shape
    T = mesh.n_tris
    cell = SC._lattice_cells(mesh, grid, ny, nx)
    assert (cell >= 0).all()
    q = mesh.quads
    qk = cell.ravel() - T
    found = {}
    if spec.get("auto_mouths"):
        assert host_wet is not None, "auto_mouths needs the host's wet mask"
        hw = np.asarray(host_wet, bool)[cell]
        L0 = SI.Lattice(lons, lats)
        spec = dict(spec)
        for k in ("A", "B"):
            spec[k], d = SI.find_mouth(L0, hw, spec[k], spec["auto_mouths"][k], spec["auto_mouths"].get("reach_km", 120.0))
            found[k] = dict(line=spec[k]["line"], at=round(spec[k]["at"], 4), first=round(spec[k]["first"], 4),
                            geo=list(spec["auto_mouths"][k]), km_from_geo=round(d, 1))
        log(f"mouths found: {found}")
    r = SI.scheme(dict(spec, lons=lons, lats=lats))
    L, blk = r["L"], r["blk"]
    log(f"block: {blk.M} rows x {spec['lanes']} lanes, {len(blk.quads)} quads")
    H = ny * nx
    mv = r["moved_node"]
    P = mesh.points.copy()
    ids = grid[mv]
    rn = np.linalg.norm(P[ids], axis=1)
    P[ids] = rn[:, None] * SI.xyz(L.LON[mv], L.LAT[mv])
    g = r["gmap"]
    new = g >= H
    assert np.array_equal(g[new], H + np.arange(new.sum()))
    newP = r["chart"].inv(blk.xy[new])
    newP /= np.linalg.norm(newP, axis=1, keepdims=True)
    gid = np.where(new, mesh.n_nodes + (g - H), grid.ravel()[np.minimum(g, H - 1)])
    P = np.vstack([P, newP])
    bq = gid[blk.quads]

    def sgn(qq):                                   # the host's orientation (the lattice quads) for the block's quads
        a, b, c = P[qq[:, 0]], P[qq[:, 1]], P[qq[:, 2]]
        return np.sign(np.einsum("ij,ij->i", np.cross(b - a, c - a), a))
    host_s = sgn(q[np.sort(qk)])
    assert (host_s == host_s[0]).all()
    bq = SI._ccw(P, bq)
    if host_s[0] < 0:
        bq = bq[:, ::-1]
    assert (sgn(bq) == host_s[0]).all()
    flag = mesh.node_flag[grid[0, 0]]
    out = Mesh(P, mesh.tris, np.vstack([mesh.quads, bq]),
               np.r_[mesh.node_flag, np.full(int(new.sum()), flag, mesh.node_flag.dtype)], mesh.tri_zone)
    n = out.n_elems
    nb = len(bq)
    block_el = mesh.n_elems + np.arange(nb)
    land = np.zeros(n, bool)
    land[cell[r["erased"]]] = True
    n_erased = int(land.sum())
    wet = np.zeros(n, bool)
    wet[block_el] = True
    mouth_el = [int(cell[j, i]) for mo in (spec["A"], spec["B"]) for (j, i) in SI._mouth_cells(L, mo)]
    wet[mouth_el] = True
    closed = {}
    if spec.get("close"):
        E4 = np.r_[np.c_[out.tris, out.tris[:, :1]] if T else np.zeros((0, 4), np.int64), out.quads]
        C = P[E4].mean(1)
        clo, cla = SI.lonlat(C / np.linalg.norm(C, axis=1, keepdims=True))
        for nm, b in spec["close"]:
            c = (clo >= b[0]) & (clo <= b[1]) & (cla >= b[2]) & (cla <= b[3])
            land |= c
            closed[nm] = dict(box=list(b), cells=int(c.sum()))
    assert not (wet & land).any()
    moved_ids = np.zeros(out.n_nodes, bool)
    moved_ids[ids] = True
    moved = np.zeros(n, bool)
    if T:
        moved[:T] = moved_ids[mesh.tris].any(1)
    moved[T:mesh.n_elems] = moved_ids[mesh.quads].any(1)
    moved[block_el] = True
    # the block's node grid (rows x lane lines) and its rows along the axis
    M, k = blk.M, spec["lanes"]
    NID = np.stack([gid[blk.off[i]:blk.off[i] + k + 1] for i in range(M + 1)])
    pl = Polyline(r["axis"])
    rows_s = np.array([float(pl.project(blk.xy[blk.off[i]:blk.off[i] + k + 1].mean(0, keepdims=True))[0])
                       for i in range(M + 1)])
    rows_w = np.array([float(np.linalg.norm(np.diff(r["chart"].inv(blk.xy[blk.off[i]:blk.off[i] + k + 1]), axis=0),
                                            axis=1).sum() * SI.R_KM * 1e3) for i in range(M + 1)])
    lo, la = SI.lonlat(newP)
    rec = {"name": spec["name"], "rows": int(M), "lanes": k, "block_quads": int(nb), "block_nodes_new": int(new.sum()),
           "axis_km": float(pl.L / 1e3), "row_km": [float(x) for x in np.diff(rows_s) / 1e3],
           "width_km": [float(x) for x in rows_w / 1e3], "stations_km": [float(s / 1e3) for s, _ in r["stations"]],
           "moved_nodes": int(mv.sum()), "erased_cells": n_erased, "closed": closed, "mouth_cells": len(mouth_el),
           "mouth_A": [float(x) for x in (spec["A"]["at"], L.lats[L.index(spec["A"])[1]])],
           "mouth_B": [float(x) for x in (L.lons[L.index(spec["B"])[1]], spec["B"]["at"])],
           "dropped_openings": list(spec["drop_openings"])}
    if found:
        rec["mouths_found"] = found
    if r.get("hook"):
        h = r["hook"]
        tlo, tla = SI.lonlat(r["chart"].inv(h["turn_xy"][None]))
        rec["hook"] = dict(turn=[round(float(tlo[0]), 3), round(float(tla[0]), 3)], leg_km=round(h["leg_km"], 1),
                           run_km=round(h["run_km"], 1), rise_km=round(h["rise_km"], 1), a_km=round(h["a_km"], 1),
                           b_km=round(h["b_km"], 1), turn_radius_km=spec["turn_radius_km"])
    if spec.get("width_design"):
        rec["width_design"] = dict(spec["width_design"], station_widths_km=[None if w is None else round(float(w), 2)
                                                                            for w in r["row_widths"]])
    log(f"{spec['name']}: {M} rows x {k} lanes, {nb} quads, {int(new.sum())} new nodes, {int(mv.sum())} host nodes moved, "
        f"{n_erased} host cells erased, closed {closed}, rows {np.diff(rows_s).min() / 1e3:.1f}-{np.diff(rows_s).max() / 1e3:.1f}"
        f" km along, new nodes lon {lo.min():.2f}-{lo.max():.2f} lat {la.min():.2f}-{la.max():.2f}")
    info = dict(wet=wet, land=land, moved=moved, block_el=block_el, NID=NID, rows_s=rows_s, rows_w=rows_w,
                stations=np.array([s for s, _ in r["stations"]]), spec=spec, record=rec, scheme=r)
    return out, info


# ---------------------------------------------------------------------------------------------- depth

def _route_coords(lon, lat, poly, lat0):
    """(s km along the polyline, signed distance km (> 0 left of the direction), length km, inside: the foot of the
    point is not clipped to an end of the polyline) of points, local equirectangular."""
    k = np.pi / 180 * SI.R_KM
    x, y = lon * np.cos(np.radians(lat0)) * k, lat * k
    p = np.asarray(poly, float)
    px, py = p[:, 0] * np.cos(np.radians(lat0)) * k, p[:, 1] * k
    seg = np.c_[np.diff(px), np.diff(py)]
    Ls = np.linalg.norm(seg, axis=1)
    s0 = np.r_[0, np.cumsum(Ls)]
    best = np.full(x.shape, np.inf)
    S = np.zeros(x.shape)
    D = np.zeros(x.shape)
    inside = np.zeros(x.shape, bool)
    for a in range(len(Ls)):
        t0 = ((x - px[a]) * seg[a, 0] + (y - py[a]) * seg[a, 1]) / Ls[a] ** 2
        t = np.clip(t0, 0, 1)
        d = np.hypot(x - (px[a] + t * seg[a, 0]), y - (py[a] + t * seg[a, 1]))
        sg = np.sign(seg[a, 0] * (y - py[a]) - seg[a, 1] * (x - px[a]))
        m = d < best
        best[m], S[m], D[m] = d[m], s0[a] + t[m] * Ls[a], (sg * d)[m]
        inside[m] = ~(((a == 0) & (t0[m] < 0)) | ((a == len(Ls) - 1) & (t0[m] > 1)))
    return S, D, float(s0[-1]), inside


class Route:
    """GEBCO round the route: per part (name, polyline, corridor half-width km) the pixels' along / across coordinates;
    span sills, strait sills and stretched cross-sections."""

    def __init__(self, spec, gebco_path):
        self.g = G.Gebco(spec["gebco_box"], gebco_path, stride=1)
        LO, LA = np.meshgrid(self.g.lon, self.g.lat)
        self.parts = []
        off = 0.0
        for name, poly, hw in spec["parts"]:
            S, D, Lp, ins = _route_coords(LO, LA, poly, float(np.mean(np.asarray(poly)[:, 1])))
            self.parts.append(dict(name=name, S=S, D=D, L=Lp, hw=hw, off=off, cor=ins & (np.abs(D) <= hw)))
            off += Lp
        self.L = off

    def part_at(self, sr):
        for p in self.parts:
            if sr <= p["off"] + p["L"] + 1e-9:
                return p
        return self.parts[-1]

    def sill(self, a, b):
        """GEBCO's deepest bottleneck between route positions a < b (km) inside the corridors (a span may cross two
        parts: their corridors joined)."""
        reg = np.zeros(self.g.D.shape, bool)
        src = np.zeros_like(reg)
        snk = np.zeros_like(reg)
        for p in self.parts:
            lo, hi = max(a, p["off"]) - p["off"], min(b, p["off"] + p["L"]) - p["off"]
            if hi <= lo:
                continue
            m = (p["S"] >= lo) & (p["S"] <= hi) & p["cor"] & (self.g.D > 0)
            reg |= m
            if abs(lo + p["off"] - a) < 1e-9:
                src |= m & (p["S"] <= lo + 0.5)
            if abs(hi + p["off"] - b) < 1e-9:
                snk |= m & (p["S"] >= hi - 0.5)
        if not (src.any() and snk.any()):
            return 0.0
        return float(G.gebco_sill(np.where(reg, self.g.D, 0.0), src, snk))

    def section_thirds(self, sr):
        """The real cross-section at route position sr: the mean depth (islands 0) of its middle thirds, right side
        first ([1/6, 1/2], [1/2, 5/6] of the wet extent across), and the extent (km)."""
        p = self.part_at(sr)
        s = sr - p["off"]
        m = (np.abs(p["S"] - s) <= 0.6) & p["cor"]
        wetm = m & (self.g.D > 0)
        if wetm.sum() < 3:
            return 0.0, 0.0, 0.0
        d0, d1 = p["D"][wetm].min(), p["D"][wetm].max()
        t = (p["D"][m] - d0) / max(d1 - d0, 1e-9)
        z = self.g.D[m]
        a = z[(t >= 1 / 6) & (t <= 0.5)]
        b = z[(t >= 0.5) & (t <= 5 / 6)]
        return (float(a.mean()) if len(a) else 0.0, float(b.mean()) if len(b) else 0.0, float(d1 - d0))

    def section_lines(self, sr, k):
        """The real cross-section's mean depth (islands 0) per inner lane line of a k-lane block, right side first:
        the band of width 1/k across the wet extent centred on line j / k (k = 3: section_thirds; k = 2: the middle
        half)."""
        if k == 3:
            return np.array(self.section_thirds(sr)[:2])
        p = self.part_at(sr)
        s = sr - p["off"]
        m = (np.abs(p["S"] - s) <= 0.6) & p["cor"]
        wetm = m & (self.g.D > 0)
        if wetm.sum() < 3:
            return np.zeros(k - 1)
        d0, d1 = p["D"][wetm].min(), p["D"][wetm].max()
        t = (p["D"][m] - d0) / max(d1 - d0, 1e-9)
        z = self.g.D[m]
        out = []
        for j in range(1, k):
            a = z[np.abs(t - j / k) <= 0.5 / k]
            out.append(float(a.mean()) if len(a) else 0.0)
        return np.array(out)


def _limit_levels(d, src, narrow, fixed, zbar, smax):
    """Cap d (along a line) from the source rows `src` (the narrows) outward, in FESOM3 levels: the continuous level
    index (linear between the level surfaces zbar) may grow by one level per row between two narrows rows and by
    min(smax, 1 + x / 2) from a cap at index x elsewhere (small steps where the layers are thin). The cap is carried
    from the sources only (a shallow real row elsewhere does not cap its neighbours); nodes are only made shallower;
    `fixed` rows (the chains) keep their value."""
    ix = np.arange(len(zbar), dtype=np.float64)
    x = np.interp(d, zbar, ix)
    n = len(x)
    step = lambda v, i: 1.0 if narrow[i] else min(smax, 1.0 + 0.5 * v)  # noqa: E731
    a = np.full(n, np.inf)
    for i in range(n):
        if src[i]:
            a[i] = x[i]
        elif i > 0 and np.isfinite(a[i - 1]):
            a[i] = a[i - 1] + step(a[i - 1], i - 1)
    b = np.full(n, np.inf)
    for i in range(n - 1, -1, -1):
        if src[i]:
            b[i] = x[i]
        elif i < n - 1 and np.isfinite(b[i + 1]):
            b[i] = b[i + 1] + step(b[i + 1], i)
    y = np.where(src | fixed, x, np.minimum(x, np.minimum(a, b)))
    return np.interp(y, ix, zbar)


def _fill_pits(d, idx):
    """No node of the rows idx (consecutive) deeper than both of its neighbours inside idx: repeated from above."""
    d = d.copy()
    for _ in range(len(idx) + 2):
        ch = False
        for j in range(1, len(idx) - 1):
            i = idx[j]
            cap = max(d[idx[j - 1]], d[idx[j + 1]])
            if d[i] > cap:
                d[i], ch = cap, True
        if not ch:
            break
    return d


class Depth:
    """The boa's depth targets (module docstring) from the host's depth at the two chains."""

    def __init__(self, info, gebco_path):
        sp = info["spec"]
        self.info, self.sp = info, sp
        self.route = Route(sp, gebco_path)
        from meshom.insert.geom import Polyline
        r = info["scheme"]
        ps, W = Polyline(r["axis"]).s, r["W"]           # the block's width profile along its axis (m)
        s, w = info["rows_s"], info["rows_w"]
        self.M = len(s) - 1
        # the two narrows: the runs where the width is within 10 % of the narrowest; between them the ramps and
        # Marmara (rows at least 95 % of the widest middle width), outside them the funnels
        first = ps < 0.5 * ps[-1]
        if sp.get("narrows_per_side"):          # narrows of different widths: each against its own side's least width
            wn = np.where(first, W[first].min(), W[~first].min())
        else:
            wn = np.full(len(W), W.min())
        nar = W <= 1.1 * wn
        edge = np.flatnonzero(np.diff(nar.astype(int)))
        assert len(edge) == 4, edge
        a1, b1, a2, b2 = (0.5 * (ps[e] + ps[e + 1]) for e in edge)
        self.runs_km = [round(float(x / 1e3), 1) for x in (a1, b1, a2, b2)]
        wmid = W[(ps > b1) & (ps < a2)].max()
        self.seg = np.full(self.M + 1, "", object)
        for i, x in enumerate(s):
            if x < a1:
                self.seg[i] = "funnel_a"
            elif x <= b1:
                self.seg[i] = "narrows_1"
            elif x < a2:
                self.seg[i] = "marmara" if w[i] >= 0.95 * wmid else ("ramp_1" if x < 0.5 * (b1 + a2) else "ramp_2")
            elif x <= b2:
                self.seg[i] = "narrows_2"
            else:
                self.seg[i] = "funnel_b"
        self.seg[0], self.seg[-1] = "chain_a", "chain_b"
        self.a1, self.b2, self.L = a1, b2, ps[-1]
        R = self.route
        LD, LM = R.parts[0]["L"], R.parts[1]["L"]
        self.sr = np.interp(s, [a1, b1, a2, b2], [0.0, LD, LD + LM, R.L])   # route position per row (km)
        w0, w1 = (np.array(sp["ramp_w_km"]) * 1e3) if sp.get("ramp_w_km") else (np.interp(s, ps, wn), wmid)
        self.omega = np.clip((w - w0) / (w1 - w0), 0, 1)     # the ramps' blend: 0 at the narrows' width, 1 at Marmara's
        # GEBCO per row and per span
        self.span = np.array([R.sill(min(a, b), max(a, b)) if abs(b - a) > 0.3 else 0.0
                              for a, b in zip(self.sr[:-1], self.sr[1:])])
        K = sp["lanes"]
        self.sec = np.array([R.section_lines(x, K) if self.seg[i] in ("ramp_1", "marmara", "ramp_2")
                             else np.zeros(K - 1) for i, x in enumerate(self.sr)])
        self.strait_sill = {"narrows_1": R.sill(0.0, LD), "narrows_2": R.sill(LD + LM, R.L)}
        from meshom.bathymetry import levels
        self.zbar = levels(sp["levels"])
        self.rec = None

    def target(self, chainA, chainB, floor, shallow=False):
        """(M+1, lanes+1) node depths: chainA / chainB the host's depth at the chains' nodes (lane line order)."""
        M, K = self.M, chainA.shape[0] - 1
        D = np.full((M + 1, K + 1), np.nan)
        D[0], D[-1] = chainA, chainB
        seg = self.seg
        rec = {}
        crests = []
        ext = np.zeros(M + 1, bool)             # crest rows outside a narrows at the floor (sources of the level cap)
        for nm in ("narrows_1", "narrows_2"):
            idx = np.flatnonzero(seg == nm)
            if not len(idx):
                continue
            if shallow:
                D[idx] = floor
                rec[nm] = {"rows": idx.tolist(), "flat_m": floor}
                continue
            spn = np.where(self.span > 0, self.span, np.nan)      # 0: a span of no length or no water
            node = np.fmin(spn[idx - 1], spn[np.minimum(idx, M - 1)])
            node = np.where(np.isnan(node), floor, node)
            # the strait's sill on a two-span crest: the narrows' shallowest span (with a node inside) and its
            # shallower neighbour
            spans = np.unique(np.r_[idx - 1, idx])
            spans = spans[(spans >= 0) & (spans < M)]
            ic = int(spans[np.nanargmin(spn[spans])])
            nbs = [x for x in (ic - 1, ic + 1) if 0 <= x < M and np.isfinite(spn[x])]
            i2 = min(nbs, key=lambda x: spn[x]) if nbs else ic
            ca = min(ic, i2)
            sill = self.strait_sill[nm]
            crest_rows = [x for x in range(ca, ca + 3) if 0 < x < M]
            full = np.full(M + 1, np.inf)
            full[idx] = node
            for x in crest_rows:
                full[x] = min(full[x], sill)
            prof = np.maximum(full, floor)
            prof = _fill_pits(prof, idx)
            crest = float(prof[idx].min())
            flat = crest <= floor + 1e-6
            if flat and len(idx) >= 3:          # at the floor a narrows of 3 node rows holds its crest inside
                crest_rows = [x for x in crest_rows if x in idx]
            elif flat:                          # one span: FESOM3 would take its cells one level deeper (each node at
                ext[[x for x in crest_rows if x not in idx]] = True     # the deepest of its cells): a floor row added
            crests.append((crest_rows, sill))
            for kk in range(K + 1):
                D[idx, kk] = floor if (flat or kk in (0, K)) else prof[idx]
            rec[nm] = {"rows": idx.tolist(), "span_sills_m": [round(float(x), 1) for x in self.span[spans]],
                       "spans": spans.tolist(), "strait_sill_m": float(sill), "crest_rows": crest_rows,
                       "flat_at_floor": bool(flat), "inner_m": [round(float(x), 1) for x in prof[idx]]}
        n1 = np.flatnonzero(seg == "narrows_1")
        n2 = np.flatnonzero(seg == "narrows_2")
        end1, start2 = D[n1[-1]], D[n2[0]]
        start1, end2 = D[n1[0]], D[n2[-1]]
        for i in range(1, M):
            nm = seg[i]
            if nm in ("ramp_1", "marmara", "ramp_2"):
                if shallow:
                    D[i] = floor
                    continue
                m = np.r_[floor, np.maximum(self.sec[i], floor), floor]
                if nm == "marmara":
                    D[i] = m
                else:
                    e = end1 if nm == "ramp_1" else start2
                    D[i] = np.exp((1 - self.omega[i]) * np.log(e) + self.omega[i] * np.log(m))
            elif nm == "funnel_a":
                f = (self.a1 - self.info["rows_s"][i]) / self.a1
                D[i] = np.exp((1 - f) * np.log(start1) + f * np.log(np.maximum(chainA, floor)))
            elif nm == "funnel_b":
                f = (self.info["rows_s"][i] - self.b2) / (self.L - self.b2)
                D[i] = np.exp((1 - f) * np.log(end2) + f * np.log(np.maximum(chainB, floor)))
        assert np.isfinite(D).all(), seg
        for rows, sill in crests:            # the two-span crest may reach a row next to the narrows (a funnel, a ramp)
            D[rows, 1:K] = np.minimum(D[rows, 1:K], max(sill, floor))
        narrow = np.isin(seg, ("narrows_1", "narrows_2"))
        nn = narrow[:-1] & narrow[1:]
        fixed = np.zeros(M + 1, bool)
        fixed[[0, M]] = True
        for kk in range(K + 1):
            D[:, kk] = _limit_levels(D[:, kk], narrow | ext, nn, fixed, self.zbar, self.sp["levels_per_row"])
        D[1:-1] = np.maximum(D[1:-1], floor)
        rec["rows"] = [{"row": i, "seg": str(seg[i]), "s_km": round(float(self.info["rows_s"][i] / 1e3), 1),
                        "width_km": round(float(self.info["rows_w"][i] / 1e3), 1),
                        "route_km": round(float(self.sr[i]), 1), "depth_m": [round(float(x), 1) for x in D[i]]}
                       for i in range(M + 1)]
        return D, rec


def depth_hooks(info, gebco_path):
    """(pre, post) for the pipeline's channel option: pre puts the main target on the block's nodes before the depth
    smoothing; post puts it there after (the host's smoothed depth at the chains) and keeps the shallow target
    (post.fallback: {all-cell node id: depth}) and the record."""
    dep = Depth(info, gebco_path)
    NID = info["NID"]

    def _apply(mesh, depth, src_node, floor, shallow=False):
        pos = np.full(int(max(src_node.max(), NID.max())) + 1, -1, np.int64)
        pos[src_node] = np.arange(len(src_node))
        kp = pos[NID]
        assert (kp >= 0).all(), "a node of the boa was cleaned away"
        D, rec = dep.target(depth[kp[0]], depth[kp[-1]], floor, shallow=shallow)
        d = depth.copy()
        d[kp[1:-1].ravel()] = D[1:-1].ravel()
        return d, D, rec, kp

    def pre(mesh, depth, src_node, floor):
        return _apply(mesh, depth, src_node, floor)[0]

    def post(mesh, depth, src_node, floor):
        d, D, rec, kp = _apply(mesh, depth, src_node, floor)
        _, D30, rec30, _ = _apply(mesh, depth, src_node, floor, shallow=True)
        post.fallback = {int(a): float(v) for a, v in zip(NID[1:-1].ravel(), D30[1:-1].ravel())}
        post.D, post.D30 = D, D30
        rec = dict(rec, strait_sills_m=dep.strait_sill, narrows_runs_km=dep.runs_km, shallow=rec30["rows"],
                   chain_a_m=[float(x) for x in D[0]], chain_b_m=[float(x) for x in D[-1]])
        return d, rec
    post.dep = dep
    return pre, post


def readme_text(info):
    r = info["record"]
    return (f"- The boa: the Dardanelles, the Sea of Marmara and the Bosphorus as one insert block of {r['lanes']} lanes "
            f"and {r['rows']} rows ({r['block_quads']} quads, {r['block_nodes_new']} new nodes; rows "
            f"{min(r['row_km']):.1f}-{max(r['row_km']):.1f} km along a {r['axis_km']:.0f} km axis), from "
            f"{r['lanes'] + 1} host nodes on the meridian {r['mouth_A'][0]} E (Aegean) to {r['lanes'] + 1} host nodes on "
            f"the row line {r['mouth_B'][1]:.2f} N (Black Sea); widths per node row (km) "
            f"{', '.join(f'{x:.1f}' for x in r['width_km'])}; the host's nodes moved only round the two mouths "
            f"({r['moved_nodes']} nodes, the coordinate along the mouth line); {r['erased_cells']} host cells under "
            f"the block made land and frozen; the block's cells and the {r['mouth_cells']} host cells at the mouths "
            f"water and pinned; the openings {', '.join(r['dropped_openings'])} of the base mesh dropped (replaced by "
            f"the boa); the Black Sea joined through the boa, the Sea of Azov left out ("
            + ", ".join(f"{k}: {v['cells']} cells at {v['box']} made land and frozen"
                        for k, v in r.get("closed", {}).items()) + "). Depth: the narrows GEBCO's local sills per row "
            "span (the strait's sill on a two-span crest, no isolated deeper node, a narrows at the floor flat), "
            "Marmara's own cross-sections stretched onto the block, geometric ramps and funnels, a cap carried from "
            "the narrows (min(6, 1 + x / 2) CORE2 levels per row from level index x); the shallow variant has the "
            "narrows, the ramps and Marmara at the floor (same nod2d / elem2d).\n")
