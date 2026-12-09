"""The Sea of Marmara as a basin with two straight transitions (the "mb" meshes).

Geometry:
- Mouths (2 lanes on 3 host nodes, the host's water beside the chains' end nodes kept): the Dardanelles' on the
  meridian 26.75 E from 40.378 N (the Gulf of Saros' east end), its lanes led west through at most lead_cells host
  cells per lane, forced water and pinned, to the first host water (the GSHHS half rule makes the gulf's narrow east end
  land); the Bosphorus' on the Black Sea's first water row (41.323 N) from 28.75 E, so the transition's axis lies on
  29.0 E (the real strait 29.0 - 29.14 E); both mouths pinched with A = 0.5 (host lanes about 11 km, so the funnels
  fit); the host's nodes move only round the two mouths.
- The basin: one structured block of `lanes` lanes (meshom.insert.block.harmonic_map: the two end chains fixed, the
  banks sliding), between a meridian chain at its west end (`lanes` cells of lane_D, centred on the Dardanelles mouth's
  row, as far west as the Dardanelles transition allows) and a meridian chain at east_lon (lane_E cells from east_s
  north); the banks clamped cubic curves through points of the real coast smoothed, leaving and reaching the end
  chains at right angles; the north bank flat on the Bosphorus join's parallel round the join (a plateau), straight
  from there to the east chain. Rows about cell_km long along the axis, at most `aspect` x the local lane width, the
  first row end_cap x the Dardanelles transition's last row, the row length changing by at most `gamma` per unit
  length; three rows snapped so that their north-bank nodes sit at the Bosphorus' meridian and lane_B either side
  along the bank; round the join the north lane thinner (wN of the others, blended by a Gaussian of width Lg km along
  the axis).
- Two straight 2-lane transitions with their cells long along the channel (design_along): from the mouth's 3 host
  nodes a funnel of geometric lanes (at most ratio_D / ratio_B per row, each row a x its mean lane with a linear from
  the host's value to the narrows'), the narrows (2 x 4.4 km for the Dardanelles in two rows of 1.6 x 4.4 km, 2 x 2.2
  km for the Bosphorus in one row of 2.5 x 2.2 km), a ramp to the join's lanes (rows 1.2 x the mean lane); the
  Dardanelles joins the middle two cells of the basin's west chain (west to east), the Bosphorus two cells of the
  north bank (north to south).
- The host cells the new water overlaps are land and frozen; the new cells and the host cells next to each chain on
  the host side are water and pinned; the openings of the base mesh across Gallipoli dropped; the Sea of Azov left out
  (the Kerch row closed), as for the boa.
Depth: the basin's nodes take GEBCO in place (the mean of the Sea of Marmara's pixels within depth_radius_km, else the
nearest pixel), scaled so that the basin's volume (cells x the mean of their node depths) equals GEBCO's volume of the
sea with the Gulf of Izmit (its pixels below 0 m, cut at the Dardanelles and the Bosphorus); the narrows at the floor;
the funnels geometric from the floor to the host's depth at the chain; the ramps geometric from the floor to the
join's depth; then a cap carried from the narrows outward over the new nodes that only makes nodes shallower, in
FESOM3's levels (CORE2), min(levels_per_row, 1 + x / 2) levels per edge from a cap at level index x (as the boa); the
scale found with the cap applied.
"""
import numpy as np

from meshom.cappetal.straits import boa as SB
from meshom.cappetal.straits import insert as SI

KM = SI.KM_DEG
PINCH = dict(SB.PINCH, A=0.5)
BASIN = dict(
    name="marmara_basin", box=SB.BOA["box"],
    A=dict(line="col", at=26.75, first=40.3779, lanes=2, side=+1, keep_ends=True, lead_cells=4, **PINCH),
    B=dict(line="row", at=41.3233, first=28.75, lanes=2, side=-1, keep_ends=True, **PINCH),
    lanes=6, cell_km=10.0, aspect=1.5, gamma=0.25, lane_D=6.0, lane_B=5.0, ratio_D=1.4, ratio_B=1.5,
    nar_D=8.8, nar_B=4.4, wN=0.55, Lg=30.0, east_lon=29.25, east_s=40.56, lane_E=6.0, end_cap=1.2,
    # design_along per transition: (a at the host, a at the narrows, narrows row / lane, ramp row / mean lane[, rows])
    along=dict(D=(1.2, 1.6, 1.6, 1.2, 2), B=(1.3, 1.6, 2.5, 1.2)),
    south=[(27.6, 40.38), (28.0, 40.362), (28.5, 40.367), (28.9, 40.425)],
    north=[(27.65, 40.83), (28.0, 40.915), (28.3, 40.948)], plateau_deg=(0.15, 0.075),
    gebco_box=(26.55, 30.05, 40.15, 41.12), sea_cut=(26.70, 41.03), sea_seed=(28.0, 40.75), depth_radius_km=5.0,
    levels="core2", levels_per_row=6.0,
    drop_openings=SB.BOA["drop_openings"], close=SB.BOA["close"])


# ---------------------------------------------------------------------------------------------- geometry
def design_along(lH, lN, lJ, ratio, a_host, a_nar, k_nar, a_ramp, n_nar=1):
    """Rows of one straight 2-lane transition with its cells long along the channel: (s, lane, seg) at the node rows,
    s from the host (0) to the join; funnel lanes geometric from lH to lN at most `ratio` per row, each funnel row a x
    its mean lane with a linear from a_host (at the host) to a_nar (at the narrows); n_nar narrows rows of k_nar x lN
    each; ramp lanes geometric from lN to lJ, rows a_ramp x the mean lane. The length S = s[-1] follows from the
    rows."""
    def geo(a, b):
        n = int(np.ceil(abs(np.log(b / a)) / np.log(ratio) - 0.1)) if abs(np.log(b / a)) > np.log(1.05) else 0
        return [a * (b / a) ** (k / n) for k in range(n + 1)] if n else [a]
    fl = geo(lH, lN)
    nf = len(fl) - 1
    al = np.linspace(a_host, a_nar, nf) if nf > 1 else np.array([a_host] * nf)
    fL = [al[k] * 0.5 * (fl[k] + fl[k + 1]) for k in range(nf)]
    rl = geo(lN, lJ)
    nr = len(rl) - 1
    rL = [a_ramp * 0.5 * (rl[k] + rl[k + 1]) for k in range(nr)]
    s = np.r_[0.0, np.cumsum(fL)]
    s = np.r_[s, s[-1] + k_nar * lN * np.arange(1, n_nar + 1)]
    s = np.r_[s, s[-1] + np.cumsum(rL)]
    lane = list(fl) + [lN] * n_nar + rl[1:]
    if not nr:
        lane[-1] = lJ
    nrow = len(s)
    seg = ["chain" if r == 0 else "join" if r == nrow - 1 else "funnel" if r < nf else
           "narrows" if r <= nf + n_nar else "ramp" for r in range(nrow)]
    return s, np.array(lane), seg


def _to_xy(chart, lon, lat):
    return chart.fwd(SI.xyz(np.atleast_1d(np.asarray(lon, float)), np.atleast_1d(np.asarray(lat, float))))


def _unit(chart, lon, lat, dlon, dlat):
    d = _to_xy(chart, lon + dlon, lat + dlat)[0] - _to_xy(chart, lon, lat)[0]
    return d / np.linalg.norm(d)


def _bank(chart, p0, t0, pts, p1, t1):
    from scipy.interpolate import CubicSpline
    from meshom.insert.geom import resample
    c = np.asarray(pts, float)
    Pk = np.vstack([p0, _to_xy(chart, c[:, 0], c[:, 1]), p1])
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Pk, axis=0), axis=1))]
    cs = CubicSpline(s, Pk, bc_type=((1, t0), (1, t1)))
    return resample(cs(np.linspace(0, s[-1], 4001)), 500.0)


def _grid(sp, chart, xyA, xyB, bS, bN, snap, a0):
    """The basin's node grid (M+1, lanes+1, 2) in the chart and the indices of the three snapped rows (module
    docstring)."""
    from meshom.insert.block import harmonic_map
    n = int(sp["lanes"])
    X, phi, info = harmonic_map(xyA, xyB, bS, bN, n)
    Mf, Nf = X.shape[0] - 1, X.shape[1] - 1
    sc = chart.scale
    xi_f = np.linspace(0, 1, Mf + 1)
    c = X[:, Nf // 2]
    ds = np.linalg.norm(np.diff(c, axis=0), axis=1) / sc(0.5 * (c[1:] + c[:-1])) / 1e3
    s = np.r_[0.0, np.cumsum(ds)]
    scf = sc(X.reshape(-1, 2)).reshape(X.shape[:2])
    wf = (np.linalg.norm(np.diff(X, axis=1), axis=2) / (0.5 * (scf[:, 1:] + scf[:, :-1]))).sum(1) / 1e3
    a = np.minimum(sp["cell_km"], sp["aspect"] * wf / n)
    a = np.minimum(a, a0 + sp["gamma"] * s)
    lonJ, laneJ = snap
    bk = X[:, Nf]
    blon, _ = SI.lonlat(chart.inv(bk))
    xi_c = float(np.interp(lonJ, blon, xi_f))
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(bk, axis=0), axis=1) / sc(0.5 * (bk[1:] + bk[:-1])) / 1e3)]
    ac = float(np.interp(xi_c, xi_f, arc))
    xi_m, xi_p = float(np.interp(ac - laneJ, arc, xi_f)), float(np.interp(ac + laneJ, arc, xi_f))
    aJ = 0.5 * (np.interp(xi_p, xi_f, s) - np.interp(xi_m, xi_f, s))
    a = np.minimum(a, aJ + sp["gamma"] * np.abs(s - np.interp(xi_c, xi_f, s)))
    a = np.min(a[None, :] + sp["gamma"] * np.abs(s[:, None] - s[None, :]), axis=1)
    q = np.r_[0.0, np.cumsum(ds / (0.5 * (a[1:] + a[:-1])))]

    def seg(x0, x1):
        q0, q1 = np.interp(x0, xi_f, q), np.interp(x1, xi_f, q)
        m = max(1, int(round(q1 - q0)))
        return np.interp(np.linspace(q0, q1, m + 1), q, xi_f)
    left = seg(0.0, xi_m)
    xi = np.r_[left, xi_c, seg(xi_p, 1.0)]
    J = len(left) - 1 + np.arange(3)
    eta = np.tile(np.arange(n + 1) / n, (len(xi), 1))
    cw = np.r_[0.0, np.cumsum(np.r_[np.ones(n - 1), sp["wN"]])]
    b = np.exp(-((np.interp(xi, xi_f, s) - np.interp(xi_c, xi_f, s)) / sp["Lg"]) ** 2)[:, None]
    eta = (1 - b) * eta + b * (cw / cw[-1])[None, :]
    xy = phi(np.clip(np.stack([np.repeat(xi, n + 1), eta.ravel()], -1), 0, 1)).reshape(len(xi), n + 1, 2)
    return xy, J, info


def geometry(L, sp):
    """The basin and the two transitions on the lattice L (insert.Lattice, pinched here): node rows in lattice terms
    (lattice node j * nx + i, new node H + k), the new nodes' unit vectors, the outlines (lon, lat) of the new water,
    the transitions' designs."""
    from meshom.insert.geom import Chart, Polyline
    n = int(sp["lanes"])
    mA, mB = sp["A"], sp["B"]
    L.pinch(mA)
    L.pinch(mB)
    jiD, loD, laD = L.chain(mA)
    jiB, loB, laB = L.chain(mB)
    lonD, latD = float(loD[1]), float(laD[1])
    lonB, latB = float(loB[1]), float(laB[1])
    lHD = 0.5 * (laD[2] - laD[0]) * KM
    lHB = 0.5 * abs(loB[2] - loB[0]) * KM * np.cos(np.radians(latB))
    dD = design_along(lHD, sp["nar_D"] / 2, sp["lane_D"], sp["ratio_D"], *sp["along"]["D"])
    dB = design_along(lHB, sp["nar_B"] / 2, sp["lane_B"], sp["ratio_B"], *sp["along"]["B"])
    SD, SBk = float(dD[0][-1]), float(dB[0][-1])
    xA = lonD + SD / (KM * np.cos(np.radians(latD)))
    latJ = latB - SBk / KM
    chart = Chart(SI.xyz(np.array([28.1]), np.array([40.7]))[0])
    kA = np.arange(n + 1) - n / 2
    xyA = _to_xy(chart, np.full(n + 1, xA), latD + kA * sp["lane_D"] / KM)                 # south -> north
    latE = sp["east_s"] + np.arange(n + 1) * sp["lane_E"] / KM
    xyB = _to_xy(chart, np.full(n + 1, sp["east_lon"]), latE)                                # south -> north
    east = _unit(chart, xA, latD, 0.01, 0.0)
    tB = _unit(chart, sp["east_lon"], float(latE.mean()), 0.01, 0.0)
    p0, p1 = sp["plateau_deg"]
    north = list(sp["north"]) + [(lonB + d, latJ) for d in (-p0, -p1, 0.0, p1, p0)]
    bS = _bank(chart, xyA[0], east, sp["south"], xyB[0], tB)
    bN = _bank(chart, xyA[-1], east, north, xyB[-1], tB)
    a0 = sp["end_cap"] * float(np.diff(dD[0])[-1])
    grid, Jr, hinfo = _grid(sp, chart, xyA, xyB, Polyline(bS), Polyline(bN), (lonB, sp["lane_B"]), a0)
    M = grid.shape[0] - 1
    ny, nx = L.LAT.shape
    H = ny * nx
    newP = []
    cnt = [0]

    def add(X):
        X = np.atleast_2d(X)
        ids = H + cnt[0] + np.arange(len(X))
        newP.append(X)
        cnt[0] += len(X)
        return ids
    gx = chart.inv(grid.reshape(-1, 2))
    gx /= np.linalg.norm(gx, axis=1, keepdims=True)
    G = add(gx).reshape(M + 1, n + 1)
    joinD = G[0, n // 2 - 1:n // 2 + 2]                                                       # south -> north
    joinB = G[Jr, n]                                                                          # west -> east
    chA = (jiD[:, 0] * nx + jiD[:, 1])[np.argsort(laD)]
    chB = (jiB[:, 0] * nx + jiB[:, 1])[np.argsort(loB)]
    s, lane, segD = dD
    rows = [chA]
    for k in range(1, len(s) - 1):
        lo = lonD + s[k] / (KM * np.cos(np.radians(latD)))
        dl = lane[k] / KM
        rows.append(add(SI.xyz(np.array([lo] * 3), np.array([latD - dl, latD, latD + dl]))))
    rows.append(joinD)
    RD = np.array(rows)
    s2, lane2, segB = dB
    rows = [chB]
    for k in range(1, len(s2) - 1):
        la = latB - s2[k] / KM
        dl = lane2[k] / (KM * np.cos(np.radians(la)))
        rows.append(add(SI.xyz(np.array([lonB - dl, lonB, lonB + dl]), np.array([la] * 3))))
    rows.append(joinB)
    RB = np.array(rows)
    quad = lambda R: np.stack([R[:-1, :-1], R[1:, :-1], R[1:, 1:], R[:-1, 1:]], -1).reshape(-1, 4)  # noqa: E731
    glo, gla = SI.lonlat(gx)
    GL = np.c_[glo, gla].reshape(M + 1, n + 1, 2)
    basin_ol = np.vstack([GL[:, 0], GL[-1, :], GL[::-1, n], GL[0, ::-1]])

    def lonlat_of(R):
        out = np.zeros(R.shape + (2,))
        allP = np.vstack(newP)
        for idx, v in np.ndenumerate(R):
            if v < H:
                out[idx] = (L.LON.flat[v], L.LAT.flat[v])
            else:
                lo_, la_ = SI.lonlat(allP[v - H][None])
                out[idx] = (lo_[0], la_[0])
        return out
    tD, tB_ = lonlat_of(RD), lonlat_of(RB)
    trans_ol = [np.vstack([T[:, 0], T[-1, :], T[::-1, -1], T[0, ::-1]]) for T in (tD, tB_)]
    return dict(newP=np.vstack(newP), G=G, RD=RD, RB=RB, quads=dict(basin=quad(G), dard=quad(RD), bosp=quad(RB)),
                outlines=[basin_ol] + trans_ol, segD=segD, segB=segB, dD=dD, dB=dB, SD=SD, SB=SBk, xA=xA, latJ=latJ,
                lonD=lonD, latD=latD, lonB=lonB, latB=latB, lHD=lHD, lHB=lHB, Jr=Jr, harmonic=hinfo)


def erase_mask(L, sp, geo):
    """Host cells under the new water (insert.scheme's rule): a cell with one of its 5 x 5 sample points inside an
    outline, or holding a new node; never the host side of a mouth line within the pinch's reach; the cells under the
    chains on the block side."""
    from matplotlib.path import Path
    k = 5
    u = (np.arange(k) + 0.5) / k
    U, V = np.meshgrid(u, u)

    def bil(Z):
        a, b, c, d = Z[:-1, :-1, None, None], Z[:-1, 1:, None, None], Z[1:, 1:, None, None], Z[1:, :-1, None, None]
        return (1 - U) * (1 - V) * a + U * (1 - V) * b + U * V * c + (1 - U) * V * d
    slo, sla = bil(L.LON), bil(L.LAT)
    ny, nx = slo.shape[:2]
    pts = np.c_[slo.ravel(), sla.ravel()]
    inside = np.zeros(len(pts), bool)
    for ol in geo["outlines"]:
        inside |= Path(ol).contains_points(pts)
    inside = inside.reshape(ny, nx, k * k).any(-1)
    nlo, nla = SI.lonlat(geo["newP"])
    for qlo, qla in zip(nlo, nla):
        i = int(np.floor((qlo - L.lons[0]) / SI.DLON))
        if not 0 <= i < nx:
            continue
        col = L.LAT[:, i:i + 2].mean(1)
        j = int(np.searchsorted(col, qla)) - 1
        if 0 <= j < ny:
            inside[j, i] = True
    protect = SI._protected(L, sp["A"]) | SI._protected(L, sp["B"])
    touch = SI._touch_ends(L, sp["A"]) | SI._touch_ends(L, sp["B"])
    return (inside | touch) & ~protect


def apply(mesh, spec=BASIN, log=print, host_wet=None):
    """Put the basin and its transitions into the all-cell mesh `mesh` (as boa.apply: the lattice nodes round the two
    mouths moved, the new nodes appended after the mesh's nodes and the new quads after its quads). host_wet: the
    host's wet mask per element (the Dardanelles' lanes are led on through host land to its first water). Returns
    (mesh, info): info holds the element masks over the new mesh (wet, land, moved), the node grids (mesh node ids) of
    the basin and the transitions, the spec and the record."""
    from meshom.cappetal.straits import channel as SC
    from meshom.mesh import Mesh

    assert host_wet is not None, "the basin's lead cells need the host's wet mask"
    lons, lats, grid = SC.host_lattice(mesh.points, spec["box"])
    ny, nx = grid.shape
    T = mesh.n_tris
    cell = SC._lattice_cells(mesh, grid, ny, nx)
    assert (cell >= 0).all()
    q = mesh.quads
    qk = np.sort(cell.ravel() - T)
    hw = np.asarray(host_wet, bool)[cell]
    L = SI.Lattice(lons, lats)
    spec = dict(spec)
    geo = geometry(L, spec)
    erased = erase_mask(L, spec, geo)
    H = ny * nx
    mv = (np.abs(L.LON - L.LON0) + np.abs(L.LAT - L.LAT0)) > 1e-12
    P = mesh.points.copy()
    ids = grid[mv]
    rn = np.linalg.norm(P[ids], axis=1)
    P[ids] = rn[:, None] * SI.xyz(L.LON[mv], L.LAT[mv])
    nnew = len(geo["newP"])
    P = np.vstack([P, geo["newP"]])

    def gid(a):
        a = np.asarray(a)
        return np.where(a >= H, mesh.n_nodes + (a - H), grid.ravel()[np.minimum(a, H - 1)])
    parts = ("basin", "dard", "bosp")
    nq = [len(geo["quads"][p]) for p in parts]
    bq = gid(np.vstack([geo["quads"][p] for p in parts]))

    def sgn(qq):
        a, b, c = P[qq[:, 0]], P[qq[:, 1]], P[qq[:, 2]]
        return np.sign(np.einsum("ij,ij->i", np.cross(b - a, c - a), a))
    host_s = sgn(q[qk])
    assert (host_s == host_s[0]).all()
    bq = SI._ccw(P, bq)
    if host_s[0] < 0:
        bq = bq[:, ::-1]
    assert (sgn(bq) == host_s[0]).all()
    flag = mesh.node_flag[grid[0, 0]]
    out = Mesh(P, mesh.tris, np.vstack([mesh.quads, bq]),
               np.r_[mesh.node_flag, np.full(nnew, flag, mesh.node_flag.dtype)], mesh.tri_zone)
    n = out.n_elems
    new_el = mesh.n_elems + np.arange(len(bq))
    off = np.r_[0, np.cumsum(nq)]
    part_el = {p: new_el[off[i]:off[i + 1]] for i, p in enumerate(parts)}
    land = np.zeros(n, bool)
    land[cell[erased]] = True
    n_erased = int(land.sum())
    wet = np.zeros(n, bool)
    wet[new_el] = True
    mouth_el = [int(cell[j, i]) for mo in (spec["A"], spec["B"]) for (j, i) in SI._mouth_cells(L, mo)]
    lead = []
    for mo in (spec["A"], spec["B"]):              # the lanes led on through host land to the first host water
        for (j, i) in SI._mouth_cells(L, mo):
            step = (0, -1 if mo["side"] > 0 else 1) if mo["line"] == "col" else (-1 if mo["side"] > 0 else 1, 0)
            path = []
            for _ in range(mo.get("lead_cells", 0)):
                j, i = j + step[0], i + step[1]
                if hw[j, i]:
                    break
                path.append(int(cell[j, i]))
            else:
                path = []                          # no host water within reach: nothing forced
            lead += path
    mouth_el += lead
    wet[mouth_el] = True
    land[mouth_el] = False
    closed = {}
    if spec.get("close"):
        E4 = np.r_[np.c_[out.tris, out.tris[:, :1]] if T else np.zeros((0, 4), np.int64), out.quads]
        C = P[E4].mean(1)
        clo, cla = SI.lonlat(C / np.linalg.norm(C, axis=1, keepdims=True))
        for nm, b in spec["close"]:
            cc = (clo >= b[0]) & (clo <= b[1]) & (cla >= b[2]) & (cla <= b[3])
            land |= cc
            closed[nm] = dict(box=list(b), cells=int(cc.sum()))
    assert not (wet & land).any()
    moved_ids = np.zeros(out.n_nodes, bool)
    moved_ids[ids] = True
    moved = np.zeros(n, bool)
    if T:
        moved[:T] = moved_ids[mesh.tris].any(1)
    moved[T:mesh.n_elems] = moved_ids[mesh.quads].any(1)
    moved[new_el] = True
    G, RD, RB = gid(geo["G"]), gid(geo["RD"]), gid(geo["RB"])
    rec = {"name": spec["name"], "basin_rows": int(G.shape[0] - 1), "basin_lanes": int(spec["lanes"]),
           "basin_quads": nq[0], "dardanelles_quads": nq[1], "bosphorus_quads": nq[2], "new_nodes": int(nnew),
           "dardanelles_km": geo["SD"], "bosphorus_km": geo["SB"], "west_end_lon": round(geo["xA"], 3),
           "bosphorus_join_lat": round(geo["latJ"], 3), "dardanelles_rows": [str(x) for x in geo["segD"]],
           "bosphorus_rows": [str(x) for x in geo["segB"]],
           "dardanelles_lanes_km": [round(float(x), 2) for x in geo["dD"][1]],
           "bosphorus_lanes_km": [round(float(x), 2) for x in geo["dB"][1]],
           "moved_nodes": int(mv.sum()), "erased_cells": n_erased, "closed": closed, "mouth_cells": len(mouth_el),
           "lead_cells": len(lead),
           "dropped_openings": list(spec["drop_openings"]), "harmonic_map": geo["harmonic"]}
    log(f"{spec['name']}: basin {G.shape[0] - 1} rows x {spec['lanes']} lanes ({nq[0]} quads), Dardanelles {nq[1]} quads "
        f"({geo['SD']:.1f} km), Bosphorus {nq[2]} quads ({geo['SB']:.1f} km), {nnew} new nodes, {int(mv.sum())} host "
        f"nodes moved, {n_erased} host cells erased, closed {closed}")
    info = dict(wet=wet, land=land, moved=moved, block_el=new_el, part_el=part_el, G=G, RD=RD, RB=RB,
                segD=geo["segD"], segB=geo["segB"], spec=spec, record=rec)
    return out, info


# ---------------------------------------------------------------------------------------------- depth
def gebco_sea(sp, gebco_path):
    """GEBCO's Sea of Marmara (module docstring): pixel lon, lat, depth (m, > 0), area (km2) of the sea pixels."""
    import netCDF4
    from scipy.ndimage import label
    a, b, c, d = sp["gebco_box"]
    with netCDF4.Dataset(gebco_path) as ds:
        lon, lat = ds["lon"][:], ds["lat"][:]
        i0, i1 = np.searchsorted(lon, a), np.searchsorted(lon, b)
        j0, j1 = np.searchsorted(lat, c), np.searchsorted(lat, d)
        z = np.asarray(ds["elevation"][j0:j1, i0:i1], float)
        lo, la = np.asarray(lon[i0:i1], float), np.asarray(lat[j0:j1], float)
    LO, LA = np.meshgrid(lo, la)
    w = (z < 0) & (LO >= sp["sea_cut"][0]) & (LA <= sp["sea_cut"][1])
    lab, _ = label(w)
    seed = lab[np.argmin(np.abs(la - sp["sea_seed"][1])), np.argmin(np.abs(lo - sp["sea_seed"][0]))]
    assert seed > 0
    sea = lab == seed
    dlo, dla = np.radians(lo[1] - lo[0]), np.radians(la[1] - la[0])
    area = SI.R_KM ** 2 * dlo * dla * np.cos(np.radians(LA))
    return LO[sea], LA[sea], -z[sea], area[sea]


class Depth:
    """The basin's and the transitions' node depth targets (module docstring)."""

    def __init__(self, info, gebco_path):
        from scipy.spatial import cKDTree
        from meshom.bathymetry import levels
        sp = info["spec"]
        self.info, self.sp = info, sp
        lo, la, dep, ar = gebco_sea(sp, gebco_path)
        self.vol_km3 = float((dep * ar).sum() / 1e3)
        self.area_km2 = float(ar.sum())
        self.zbar = levels(sp["levels"])
        self.tree = cKDTree(np.c_[lo * np.cos(np.radians(40.7)) * KM, la * KM])
        self.dep = dep

    def gebco_at(self, P):
        lo, la = SI.lonlat(P)
        q = np.c_[lo * np.cos(np.radians(40.7)) * KM, la * KM]
        out = np.zeros(len(q))
        for k, p in enumerate(q):
            idx = self.tree.query_ball_point(p, self.sp["depth_radius_km"])
            out[k] = float(np.mean(self.dep[idx])) if idx else float(self.dep[self.tree.query(p)[1]])
        return out

    def target(self, mesh, chainA, chainB, floor):
        """{mesh node id: depth} for the new nodes; chainA / chainB the host's depth at the chains' 3 nodes."""
        info = self.info
        G, RD, RB = info["G"], info["RD"], info["RB"]
        P = mesh.points
        g0 = self.gebco_at(P[G.ravel()]).reshape(G.shape)
        Q = np.stack([G[:-1, :-1], G[1:, :-1], G[1:, 1:], G[:-1, 1:]], -1).reshape(-1, 4)
        X = P / np.linalg.norm(P, axis=1, keepdims=True)
        area = 0.5 * np.linalg.norm(np.cross(X[Q[:, 2]] - X[Q[:, 0]], X[Q[:, 3]] - X[Q[:, 1]]), axis=1) * SI.R_KM ** 2
        pos = {int(v): k for k, v in enumerate(G.ravel())}
        Ql = np.vectorize(pos.get)(Q)
        # the new nodes' graph (transitions' interior rows and the basin) for the cap
        new = np.unique(np.r_[G.ravel(), RD[1:].ravel(), RB[1:].ravel()])
        idx = {int(v): k for k, v in enumerate(new)}
        edges = set()
        for R in (G, RD, RB):
            for i in range(R.shape[0]):
                for j in range(R.shape[1]):
                    for di, dj in ((1, 0), (0, 1)):
                        if i + di < R.shape[0] and j + dj < R.shape[1]:
                            a, b = int(R[i, j]), int(R[i + di, j + dj])
                            if a in idx and b in idx:
                                edges.add((idx[a], idx[b]))
        nbr = [[] for _ in new]
        for a, b in edges:
            nbr[a].append(b)
            nbr[b].append(a)
        src = np.zeros(len(new), bool)
        for R, seg in ((RD, info["segD"]), (RB, info["segB"])):
            for i, sname in enumerate(seg):
                if sname == "narrows":
                    for v in R[i]:
                        src[idx[int(v)]] = True

        def transitions(Gd):
            d = np.zeros(len(new))
            for R, seg, ch in ((RD, info["segD"], chainA), (RB, info["segB"], chainB)):
                nar = [i for i, s in enumerate(seg) if s == "narrows"]
                i0, i1 = nar[0], nar[-1]
                for i in range(1, R.shape[0] - 1):
                    for kk, v in enumerate(R[i]):
                        if seg[i] == "narrows":
                            val = floor
                        elif i < i0:                      # funnel: geometric from the floor to the chain's depth
                            f = (i0 - i) / i0
                            val = np.exp((1 - f) * np.log(floor) + f * np.log(max(ch[kk], floor)))
                        else:                             # ramp: geometric from the floor to the join's depth
                            jn = R[-1, kk]
                            f = (i - i1) / (R.shape[0] - 1 - i1)
                            val = np.exp((1 - f) * np.log(floor) + f * np.log(max(Gd[pos[int(jn)]], floor)))
                        d[idx[int(v)]] = val
            return d

        def cap(d):
            import heapq
            ix = np.arange(len(self.zbar), dtype=float)
            x = np.interp(d, self.zbar, ix)
            c = np.full(len(d), np.inf)
            h = []
            for v in np.flatnonzero(src):
                c[v] = x[v]
                heapq.heappush(h, (c[v], v))
            smax = self.sp["levels_per_row"]
            while h:
                cv, v = heapq.heappop(h)
                if cv > c[v]:
                    continue
                for u in nbr[v]:
                    cu = cv + min(smax, 1.0 + 0.5 * cv)
                    if cu < c[u]:
                        c[u] = cu
                        heapq.heappush(h, (cu, u))
            y = np.where(src, x, np.minimum(x, c))
            return np.interp(y, ix, self.zbar)

        def full(scale):
            Gd = np.maximum(g0 * scale, floor).ravel()
            d = transitions(Gd)
            for k, v in enumerate(G.ravel()):
                d[idx[int(v)]] = Gd[k]
            d = np.maximum(cap(d), floor)
            Gc = np.array([d[idx[int(v)]] for v in G.ravel()])
            vol = float((area * Gc[Ql].mean(1)).sum() / 1e3)
            return d, Gc, vol
        s = 1.0
        for _ in range(40):
            d, Gc, vol = full(s)
            if abs(vol / self.vol_km3 - 1) < 1e-4:
                break
            s *= self.vol_km3 / vol
        self.rec = dict(gebco_volume_km3=round(self.vol_km3, 1), gebco_area_km2=round(self.area_km2, 1),
                        basin_volume_km3=round(vol, 1), basin_area_km2=round(float(area.sum()), 1),
                        basin_mean_depth_m=round(vol / float(area.sum()) * 1e3, 1), scale=round(s, 4),
                        basin_depth_m=[round(float(Gc.min()), 1), round(float(Gc.max()), 1)],
                        volume_in_place_km3=round(float((area * g0.ravel()[Ql].mean(1)).sum() / 1e3), 1))
        self.D = {int(v): float(d[k]) for k, v in enumerate(new)}
        return self.D, self.rec


def depth_hooks(info, gebco_path):
    """(pre, post) for the pipeline's channel option, as boa.depth_hooks (no shallow variant: the narrows are at the
    floor already)."""
    dep = Depth(info, gebco_path)
    RD, RB = info["RD"], info["RB"]

    def _apply(mesh, depth, src_node, floor):
        new = np.unique(np.r_[info["G"].ravel(), RD.ravel(), RB.ravel()])
        pos = np.full(int(max(src_node.max(), new.max())) + 1, -1, np.int64)
        pos[src_node] = np.arange(len(src_node))
        assert (pos[new] >= 0).all(), "a node of the basin was cleaned away"
        Gk = pos[info["G"]]
        # the target needs the kept mesh's points at the grids: map the grids to kept ids
        sub = dict(info, G=Gk, RD=pos[RD], RB=pos[RB])
        dep.info = sub
        D, rec = dep.target(mesh, depth[pos[RD[0]]], depth[pos[RB[0]]], floor)
        d = depth.copy()
        for v, val in D.items():
            d[v] = val
        return d, rec

    def pre(mesh, depth, src_node, floor):
        return _apply(mesh, depth, src_node, floor)[0]

    def post(mesh, depth, src_node, floor):
        d, rec = _apply(mesh, depth, src_node, floor)
        post.D = dict(dep.D)
        post.rec = rec
        return d, rec
    post.dep = dep
    return pre, post


def readme_text(info):
    r, sp = info["record"], info["spec"]
    return (f"- The Sea of Marmara as a basin: one structured block of {r['basin_lanes']} lanes and {r['basin_rows']} "
            f"rows ({r['basin_quads']} quads) shaped like the real sea smoothed, from {r['west_end_lon']} E to "
            f"{sp['east_lon']} E; the Dardanelles a straight 2-lane transition of {r['dardanelles_km']:.1f} km "
            f"({r['dardanelles_quads']} quads) from 3 host nodes on the meridian {sp['A']['at']} E (the Gulf of Saros' "
            f"east end; {r['lead_cells']} host cells led on to its water) into the basin's west end; the Bosphorus a "
            f"straight 2-lane transition of {r['bosphorus_km']:.1f} km ({r['bosphorus_quads']} quads) from 3 host nodes "
            f"on the row line {sp['B']['at']:.3f} N (the Black Sea's first water row) south into the basin's north bank "
            f"at {r['bosphorus_join_lat']} N, its axis on the meridian {sp['B']['first'] + 0.25:.2f} E; the cells of "
            f"both transitions long along the channel; narrows 2 x 4.4 km (Dardanelles) and 2 x 2.2 km (Bosphorus) at "
            f"the floor; the host's nodes moved only round the two mouths ({r['moved_nodes']} nodes); "
            f"{r['erased_cells']} host cells under the new water made land and frozen; the openings "
            f"{', '.join(r['dropped_openings'])} of the base mesh dropped; the Sea of Azov left out ("
            + ", ".join(f"{k}: {v['cells']} cells made land" for k, v in r.get("closed", {}).items()) + "). Depth: the "
            "basin GEBCO in place scaled to GEBCO's volume of the sea (Gulf of Izmit included), the narrows at the "
            "floor, geometric funnels and ramps, a cap in CORE2 levels carried from the narrows.\n")
