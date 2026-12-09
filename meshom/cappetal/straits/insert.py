"""Strait channels as insert blocks: the host cells along the channel's path are erased (land); the channel is one
structured block of quads, `lanes` lanes along a smooth axis (it may turn), conforming at both mouths on host nodes (no
hanging nodes, no triangles); the host's nodes move only in a small zone round each mouth (the pinch), so its cells
grade into the lanes.

- Mouth: `lanes` + 1 consecutive host nodes on one host grid line (a meridian "col" or a row line "row") at the edge
  of the host's water; the block lies on one side of the line, the host's water on the other; the block's lanes leave
  the line at a right angle, so they continue the host's rows (col line) or columns (row line) without a kink.
  find_mouth places a mouth from the geography: the lattice line nearest a given point whose lanes' host cells are
  water and whose cells under the chain are land.
- Pinch: only the coordinate along the mouth line moves (latitudes for a col line, longitudes for a row line), in
  lattice index units: index y (along the line, from the mouth's centre) -> y - A y b(y / Y) b(x / X), x the index
  distance from the line, b(t) = (1 - t^2)^3 on |t| < 1 (a C2 bump with compact support). At the line the mouth's
  cells shrink to about 1 - A of the host's, the cells beside it take the freed length (stretch <= ~1.2), and the
  displacement fades to 0 at Y cells along the line, X cells into the host and Xb cells into the block's side.
- Axis: in a stereographic chart (meshom.insert.geom.Chart) from mouth A to mouth B, normal to both chains at its ends:
  a clamped cubic spline through control points, or a hook (a straight lead from mouth A, one convex cubic Bezier curve
  to a turn point, then straight along mouth B's normal; no S-bend).
- Width: a profile between stations (the chord of each pinched chain at the mouths), smoothstep or geometric between
  neighbours; a width design gives one width per station of an even split of the axis (funnels, narrows, ramps,
  middle). The banks are the axis offset by +- width / 2, their ends on the chains' end nodes.
- Block: meshom.insert.block's harmonic map (chains fixed, banks sliding), the same `lanes` count all along, rows about
  row_km long along the axis, at most aspect_max x the local lane width (growing back by at most aspect_slope per unit
  length).
- Erased: every host cell the block overlaps (one of its 5 x 5 sample points in the block's outline, or a bank or
  block node in the cell) and the cells on the block's side of a mouth line under the chain; the host side of each
  mouth line within the pinch's reach is never erased.
"""
import numpy as np

DLON = 0.25
R_KM = 6371.0
KM_DEG = np.pi / 180 * R_KM


def xyz(lon, lat):
    lo, la = np.radians(lon), np.radians(lat)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


def lonlat(P):
    P = np.atleast_2d(P)
    r = np.linalg.norm(P, axis=1)
    return np.degrees(np.arctan2(P[:, 1], P[:, 0])), np.degrees(np.arcsin(np.clip(P[:, 2] / r, -1, 1)))


def bump(t):
    t = np.asarray(t, dtype=np.float64)
    return np.where(np.abs(t) < 1, (1 - t ** 2) ** 3, 0.0)


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


class Lattice:
    """A window of the band's lattice: lons (nx,), lats (ny,) of the host as it is; LON, LAT (ny, nx) node positions
    (moved by the pinches)."""

    def __init__(self, lons, lats):
        self.lons, self.lats = np.asarray(lons, float), np.asarray(lats, float)
        self.LON, self.LAT = np.meshgrid(self.lons, self.lats)
        self.LON0, self.LAT0 = self.LON.copy(), self.LAT.copy()

    def lat_at(self, jf):
        return np.interp(jf, np.arange(len(self.lats)), self.lats)

    def lon_at(self, i_f):
        return self.lons[0] + DLON * np.asarray(i_f)

    def index(self, mouth):
        """(line index, first node index along the line) of a mouth given in degrees."""
        if mouth["line"] == "col":
            return int(np.argmin(np.abs(self.lons - mouth["at"]))), int(np.argmin(np.abs(self.lats - mouth["first"])))
        return int(np.argmin(np.abs(self.lats - mouth["at"]))), int(np.argmin(np.abs(self.lons - mouth["first"])))

    def pinch(self, mouth):
        """Move the nodes round one mouth (module docstring). Returns the node mask of the zone (displacement > 0)."""
        m, f = self.index(mouth)
        n, A, Y, X, Xb = mouth["lanes"], mouth["A"], mouth["Y"], mouth["X"], mouth.get("Xb", mouth["X"])
        J, I = np.meshgrid(np.arange(len(self.lats)), np.arange(len(self.lons)), indexing="ij")
        if mouth["line"] == "col":
            y, x = J - (f + n / 2), (m - I) * mouth["side"]       # x > 0 on the host side
        else:
            y, x = I - (f + n / 2), (m - J) * mouth["side"]
        d = A * y * bump(y / Y) * np.where(x >= 0, bump(x / X), bump(x / Xb))
        zone = np.abs(d) > 1e-12
        assert not (zone & (np.abs(self.LON - self.LON0) + np.abs(self.LAT - self.LAT0) > 0)).any(), "zones overlap"
        if mouth["line"] == "col":
            self.LAT[zone] = self.lat_at((J - d)[zone])
        else:
            self.LON[zone] = self.lon_at((I - d)[zone])
        return zone

    def chain(self, mouth):
        """(node index pairs (n+1, 2) as (j, i), lon, lat) of a mouth's chain, along the line by increasing index."""
        m, f = self.index(mouth)
        k = np.arange(f, f + mouth["lanes"] + 1)
        ji = np.c_[k, np.full_like(k, m)] if mouth["line"] == "col" else np.c_[np.full_like(k, m), k]
        return ji, self.LON[ji[:, 0], ji[:, 1]], self.LAT[ji[:, 0], ji[:, 1]]

    def host_side(self, mouth):
        """Cell mask (ny-1, nx-1) of the host side of a mouth's line (never erased)."""
        m, _ = self.index(mouth)
        ny, nx = len(self.lats) - 1, len(self.lons) - 1
        J, I = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
        c = I if mouth["line"] == "col" else J
        return c >= m if mouth["side"] < 0 else c < m


def axis_curve(chart, A, B, ctrl, lead_km, step_km=1.0):
    """The axis in the chart: a clamped cubic spline (chord-length parameter) through P_A, P_A + t_A lead, the control
    points (lon, lat), P_B + t_B lead, P_B; t_A, t_B the unit normals of the chains toward the block; resampled at
    step_km. A, B: dicts with the chain's chart points `xy` and the block side direction `t`."""
    from scipy.interpolate import CubicSpline

    from meshom.insert.geom import resample
    pa, pb = 0.5 * (A["xy"][0] + A["xy"][-1]), 0.5 * (B["xy"][0] + B["xy"][-1])
    pts = [pa, pa + A["t"] * lead_km[0] * 1e3]
    if len(ctrl):
        c = np.asarray(ctrl, float)
        pts += list(chart.fwd(xyz(c[:, 0], c[:, 1])))
    pts += [pb + B["t"] * lead_km[1] * 1e3, pb]
    pts = np.array(pts)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    cs = CubicSpline(s, pts, bc_type=((1, A["t"]), (1, -B["t"])))
    ss = np.linspace(0, s[-1], int(np.ceil(s[-1] / 200.0)) + 1)
    return resample(cs(ss), step_km * 1e3)


def width_profile(sx, stations, interp="smooth"):
    """Width (m) at arc lengths sx from stations [(s_m, w_m), ...] (increasing s): smoothstep between neighbours
    (interp "smooth", the default) or linear in log(width) ("geom": the same width ratio per unit length between two
    stations)."""
    st = np.asarray(stations, float)
    w = np.full_like(sx, st[0, 1])
    for (s0, w0), (s1, w1) in zip(st[:-1], st[1:]):
        k = (sx >= s0) & (sx <= s1)
        t = (sx[k] - s0) / max(s1 - s0, 1e-9)
        w[k] = w0 * (w1 / w0) ** t if interp == "geom" else w0 + (w1 - w0) * smoothstep(t)
    w[sx > st[-1, 0]] = st[-1, 1]
    return w


def funnel_widths(nar, mouth, n, dmax):
    """Widths (km) from a narrows of width nar to a mouth of width `mouth` in n even spans: geometric at the least
    ratio that reaches the mouth when no span widens by more than dmax km (a bank angle and skew of about atan(dmax /
    2 / span) at most)."""
    def run(r):
        w = [nar]
        for _ in range(n):
            w.append(min(w[-1] * r, w[-1] + dmax))
        return w
    lo, hi = 1.0, 20.0
    for _ in range(60):
        r = 0.5 * (lo + hi)
        lo, hi = (lo, r) if run(r)[-1] >= mouth else (r, hi)
    w = run(hi)
    w[-1] = mouth
    return w


def design_widths(design, wa_km, wb_km):
    """One width (km, None at the two chains) per station of an even split of the axis from a width design: parts
    (funnel A, narrows 1, ramp 1, middle, ramp 2, narrows 2, funnel B) in spans, narrows_km (the two narrows), mid_km
    (the middle part), dmax_km (funnel_widths); the funnels end at the mouths' widths wa_km, wb_km (the host's, after
    the pinch); the ramps geometric between the narrows and the middle."""
    fa, n1, ra, m, rb, n2, fb = design["parts"]
    w1, w2 = design["narrows_km"]
    wm, dmax = design["mid_km"], design["dmax_km"]
    wa, wb = funnel_widths(w1, wa_km, fa, dmax), funnel_widths(w2, wb_km, fb, dmax)
    w = [None] + wa[::-1][1:-1] + [w1] * (n1 + 1)
    w += [w1 * (wm / w1) ** (i / ra) for i in range(1, ra)] + [wm] * (m + 1)
    w += [w2 * (wm / w2) ** ((rb - i) / rb) for i in range(1, rb)] + [w2] * (n2 + 1) + wb[1:-1] + [None]
    assert len(w) == sum(design["parts"]) + 1
    return w


def find_mouth(L, wet, mouth, geo, reach_km=120.0):
    """Place a mouth on the host lattice from the geography: the line (mouth["line"]: "col" or "row") and the first
    node whose chain of mouth["lanes"] cells lies nearest the point geo (lon, lat) such that the lanes' host cells
    (the cells beyond the line on the host side, mouth["side"] as in Lattice.host_side) are all water and the cells
    under the chain on the block side all land (nothing wet erased under the mouth). wet: (ny-1, nx-1) bool, the
    host's wet cells. Returns dict(mouth, at=..., first=...) and the distance (km)."""
    n = mouth["lanes"]
    ny, nx = wet.shape
    best = None
    lines = range(1, nx) if mouth["line"] == "col" else range(1, ny)
    for m in lines:
        host = m - 1 if (mouth["side"] > 0) else m          # the cell index across the line on the host side
        blkc = m if (mouth["side"] > 0) else m - 1
        along = ny if mouth["line"] == "col" else nx
        for f in range(0, along - n + 1):
            if mouth["line"] == "col":
                hc, bc = wet[f:f + n, host], wet[f:f + n, blkc]
                lon, lat = L.lons[m], float(np.mean(L.lats[f:f + n + 1][[0, -1]]))
            else:
                hc, bc = wet[host, f:f + n], wet[blkc, f:f + n]
                lon, lat = float(np.mean(L.lons[f:f + n + 1][[0, -1]])), L.lats[m]
            if not hc.all() or bc.any():
                continue
            d = KM_DEG * np.hypot((lon - geo[0]) * np.cos(np.radians(0.5 * (lat + geo[1]))), lat - geo[1])
            if d <= reach_km and (best is None or d < best[0]):
                best = (d, m, f)
    assert best is not None, f"no mouth within {reach_km} km of {geo}"
    d, m, f = best
    at = float(L.lons[m] if mouth["line"] == "col" else L.lats[m])
    first = float(L.lats[f] if mouth["line"] == "col" else L.lons[f])
    return dict(mouth, at=at, first=first), float(d)


def hook_axis(chart, A, B, lead_a_km, turn_lat, turn_radius_km, along=0.5, step_km=1.0):
    """The axis in the chart as one hook: a straight lead of lead_a_km from mouth A along its normal, one convex cubic
    Bezier curve to the turn point T, then straight along mouth B's normal into mouth B. T lies on mouth B's normal at
    the latitude turn_lat (the straight leg); the Bezier leaves the lead along A's normal (its control `along` x the
    run along that normal) and reaches T along B's normal with the radius of curvature turn_radius_km at T (its last
    control b = sqrt(2/3 (run - a) R), at most the rise, so the curve never bends back: no S-bend). A, B: dicts with the
    chain's chart points `xy` and the block side direction `t`."""
    from meshom.insert.geom import resample
    pa, pb = 0.5 * (A["xy"][0] + A["xy"][-1]), 0.5 * (B["xy"][0] + B["xy"][-1])
    p0 = pa + A["t"] * lead_a_km * 1e3
    blo, bla = lonlat(chart.inv(pb[None]))
    d_leg = KM_DEG * abs(float(bla[0]) - turn_lat) * 1e3
    T = pb + B["t"] * d_leg
    run = float(np.dot(T - p0, A["t"]))
    rise = float(np.dot(T - p0, -B["t"]))
    assert run > 0 and rise > 0, (run, rise)
    a = along * run
    b = min(np.sqrt(2.0 / 3.0 * (run - a) * turn_radius_km * 1e3), rise)
    p1, p2 = p0 + A["t"] * a, T + B["t"] * b
    u = np.linspace(0, 1, 2001)[:, None]
    bez = (1 - u) ** 3 * p0 + 3 * (1 - u) ** 2 * u * p1 + 3 * (1 - u) * u ** 2 * p2 + u ** 3 * T
    pts = np.vstack([pa, bez, np.linspace(T, pb, 200)[1:]])
    return resample(pts, step_km * 1e3), dict(turn_xy=T, leg_km=d_leg / 1e3, run_km=run / 1e3, rise_km=rise / 1e3,
                                              a_km=a / 1e3, b_km=b / 1e3)


def banks(axis_xy, w):
    """(right bank, left bank) of an axis polyline at widths w (m): the axis offset by -+ w / 2 along its normal."""
    t = np.gradient(axis_xy, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    right = np.c_[t[:, 1], -t[:, 0]]
    return axis_xy + right * (w / 2)[:, None], axis_xy - right * (w / 2)[:, None]


def mouth_frame(chart, lon, lat, toward):
    """Chart points of a chain and the unit normal of its chord pointing to `toward` (a chart point)."""
    xy = chart.fwd(xyz(lon, lat))
    c = xy[-1] - xy[0]
    t = np.array([-c[1], c[0]]) / np.linalg.norm(c)
    if np.dot(toward - 0.5 * (xy[0] + xy[-1]), t) < 0:
        t = -t
    return dict(xy=xy, t=t)


def order_chain(xy, travel):
    """Index order of a chain so that it runs from the right bank to the left bank for travel direction `travel`."""
    right = np.array([travel[1], -travel[0]])
    return np.arange(len(xy)) if np.dot(xy[0] - xy.mean(0), right) > 0 else np.arange(len(xy))[::-1]


def _skew2d(Q):
    """Largest |corner angle - 90| (deg) of quads Q (..., 4, 2) in a conformal chart."""
    prv, nxt = np.roll(Q, 1, axis=-2) - Q, np.roll(Q, -1, axis=-2) - Q
    cs = (prv * nxt).sum(-1) / np.maximum(np.linalg.norm(prv, axis=-1) * np.linalg.norm(nxt, axis=-1), 1e-300)
    return np.abs(np.degrees(np.arccos(np.clip(cs, -1, 1))) - 90.0).max(-1)


def block_rows(xyA, xyB, bS, bN, lanes, row_m, scale=None, skew_deg=None, slope=0.5, floor_m=0.0, rounds=12,
               aspect_max=None, aspect_slope=0.3):
    """The block with `lanes` lanes all along and rows about row_m long along the axis (sphere m), shorter only where
    a row interval holds a cell with skew above skew_deg (None: off): there the target shrinks by skew_deg / skew, its
    slope along the axis limited to `slope`, never below floor_m; at most `rounds` rounds. aspect_max (None: off): the
    target is also at most aspect_max x the local lane width (the map's width / lanes), its slope along the axis
    limited to aspect_slope (rows shortened where the lanes are thin, growing back gradually). The harmonic map is
    meshom.insert.block's (chains fixed, banks sliding); a node is the map at (xi of its row, k / lanes), so lane k
    joins node k of chain A to node k of chain B. Returns a meshom.insert.block.Block (no triangles)."""
    from meshom.insert.block import Block, harmonic_map

    X, phi, info = harmonic_map(xyA, xyB, bS, bN, lanes)
    Mf, Nf = X.shape[0] - 1, X.shape[1] - 1
    c = X[:, Nf // 2]
    mid = 0.5 * (c[1:] + c[:-1])
    sc = np.asarray(scale(mid)) if scale is not None else 1.0
    ds = np.linalg.norm(np.diff(c, axis=0), axis=1) / sc
    s = np.r_[0.0, np.cumsum(ds)]
    xi_f = np.linspace(0, 1, Mf + 1)
    a = np.full(Mf + 1, float(row_m))
    if aspect_max is not None:
        scf = np.asarray(scale(X.reshape(-1, 2))).reshape(X.shape[:2]) if scale is not None else np.ones(X.shape[:2])
        wf = (np.linalg.norm(np.diff(X, axis=1), axis=2) / (0.5 * (scf[:, 1:] + scf[:, :-1]))).sum(1)
        a = np.minimum(a, aspect_max * wf / lanes)
        a = np.min(a[None, :] + aspect_slope * np.abs(s[:, None] - s[None, :]), axis=1)
    n = lanes
    hist = []
    for rnd in range(rounds):
        q = np.r_[0, np.cumsum(ds / (0.5 * (a[1:] + a[:-1])))]
        M = max(2, int(round(q[-1])))
        xi = np.interp(np.linspace(0, q[-1], M + 1), q, xi_f)
        Gm = np.stack(np.meshgrid(xi, np.arange(n + 1) / n, indexing="ij"), -1).reshape(-1, 2)
        xy = phi(np.clip(Gm, 0, 1)).reshape(M + 1, n + 1, 2)
        xy[0], xy[-1] = xyA, xyB
        Q = np.stack([xy[:-1, :-1], xy[1:, :-1], xy[1:, 1:], xy[:-1, 1:]], 2)
        sk = _skew2d(Q).max(1)
        hist.append([int(M), float(sk.max())])
        if skew_deg is None or sk.max() <= skew_deg or rnd == rounds - 1:
            break
        need = a.copy()
        for i in np.flatnonzero(sk > skew_deg):
            lo = max(int(np.searchsorted(xi_f, xi[i])) - 1, 0)
            hi = min(int(np.searchsorted(xi_f, xi[i + 1])) + 1, Mf)
            need[lo:hi + 1] = np.minimum(need[lo:hi + 1], a[lo:hi + 1] * skew_deg / sk[i])
        need = np.maximum(need, floor_m)
        if np.allclose(need, a):
            break
        a = np.min(need[None, :] + slope * np.abs(s[:, None] - s[None, :]), axis=1)    # slope-limited
    ids = np.arange((M + 1) * (n + 1)).reshape(M + 1, n + 1)
    quads = np.stack([ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]], -1).reshape(-1, 4)
    info.update(rows=int(M), row_target_m=[float(a.min()), float(a.max())], skew_rounds=hist)
    return Block(xy.reshape(-1, 2), quads, np.zeros((0, 3), np.int64), np.repeat(np.arange(M + 1), n + 1), ids[:, 0],
                 np.full(M + 1, n), xi, X, a, info)


def scheme(spec):
    """The block of one insert on the host lattice window (spec: lons, lats; mouths A and B (dicts: line, at, first,
    lanes, side, A, Y, X, Xb, keep_ends); the axis (axis = "hook" with lead_km, turn_lat, turn_radius_km, hook_along;
    else ctrl (lon, lat) points and lead_km); the widths (width_design, row_widths or stations [(where, offset_km,
    width_km or None)] with where "A", "B" or (lon, lat)); width_interp; lanes; row_km, skew_deg, row_slope,
    cell_floor_km, aspect_max, aspect_slope). Returns a dict: the lattice L (pinched), the chart, the axis, the width
    profile W, the banks, the block, the erased host cells, the moved lattice nodes, the stations, the block's node
    map gmap (lattice node j * nx + i, or H + k for the block's k-th new node) and the hook's numbers."""
    from matplotlib.path import Path

    from meshom.insert.geom import Chart, Polyline

    L = Lattice(spec["lons"], spec["lats"])
    zones = [L.pinch(spec["A"]), L.pinch(spec["B"])]
    chains = [L.chain(spec["A"]), L.chain(spec["B"])]
    cen = np.array([[np.mean(c[1]), np.mean(c[2])] for c in chains])
    chart = Chart(xyz(cen[:, 0].mean(), cen[:, 1].mean()))
    pa, pb = (chart.fwd(xyz(*cen[0]))[0], chart.fwd(xyz(*cen[1]))[0])
    fa = mouth_frame(chart, chains[0][1], chains[0][2], pb)
    fb = mouth_frame(chart, chains[1][1], chains[1][2], pa)
    # the block side of each mouth must be the side away from its host: t points into the block
    for f, mo in ((fa, spec["A"]), (fb, spec["B"])):
        ax = np.array([1.0, 0.0]) if mo["line"] == "col" else np.array([0.0, 1.0])     # chart x ~ east, y ~ north
        if np.sign(np.dot(f["t"], ax)) != np.sign(mo["side"]):
            f["t"] = -f["t"]
    hook = None
    if spec.get("axis") == "hook":              # one convex curve from mouth A to a turn, straight into mouth B
        axis, hook = hook_axis(chart, fa, fb, spec["lead_km"][0], spec["turn_lat"], spec["turn_radius_km"],
                               spec.get("hook_along", 0.5))
    else:
        axis = axis_curve(chart, fa, fb, spec["ctrl"], spec["lead_km"])
    pl = Polyline(axis)
    oa, ob = order_chain(fa["xy"], fa["t"]), order_chain(fb["xy"], -fb["t"])
    xyA, xyB = fa["xy"][oa], fb["xy"][ob]
    wA, wB = np.linalg.norm(xyA[-1] - xyA[0]), np.linalg.norm(xyB[-1] - xyB[0])
    st = []
    if spec.get("width_design"):                # the widths from a design and the mouths' own widths
        spec = dict(spec, row_widths=design_widths(spec["width_design"], wA / 1e3, wB / 1e3))
    if spec.get("row_widths"):                  # one width (km, None: the chain) per node row of an even split
        rw = spec["row_widths"]
        n = len(rw) - 1
        spec = dict(spec, stations=[("A", i * pl.L / n / 1e3, w) for i, w in enumerate(rw[:-1])] + [("B", 0, rw[-1])])
    for where, off, w in spec["stations"]:
        if where == "A":
            s = off * 1e3
            w = wA if w is None else w * 1e3
        elif where == "B":
            s = pl.L + off * 1e3
            w = wB if w is None else w * 1e3
        else:
            s = float(pl.project(chart.fwd(xyz(*where)))[0]) + off * 1e3
            w = w * 1e3
        st.append((s, w))
    W = width_profile(pl.s, st, spec.get("width_interp", "smooth"))
    bS, bN = banks(axis, W)
    bS[0], bN[0], bS[-1], bN[-1] = xyA[0], xyA[-1], xyB[0], xyB[-1]
    blk = block_rows(xyA, xyB, Polyline(bS), Polyline(bN), spec["lanes"], spec["row_km"] * 1e3, chart.scale,
                     skew_deg=spec.get("skew_deg"), slope=spec.get("row_slope", 0.5),
                     floor_m=spec.get("cell_floor_km", 0.0) * 1e3, aspect_max=spec.get("aspect_max"),
                     aspect_slope=spec.get("aspect_slope", 0.3))
    assert len(blk.tris) == 0, "the block has triangles"
    # the block in lon / lat
    blo, bla = lonlat(chart.inv(blk.xy))
    outline = np.vstack([bS, xyB, bN[::-1], xyA[::-1]])
    olo, ola = lonlat(chart.inv(outline))
    path = Path(np.c_[olo, ola])
    # erase: host cells the block overlaps
    k = 5
    u = (np.arange(k) + 0.5) / k
    U, V = np.meshgrid(u, u)

    def bil(Z):
        a, b, c, d = Z[:-1, :-1, None, None], Z[:-1, 1:, None, None], Z[1:, 1:, None, None], Z[1:, :-1, None, None]
        return (1 - U) * (1 - V) * a + U * (1 - V) * b + U * V * c + (1 - U) * V * d
    slo, sla = bil(L.LON), bil(L.LAT)
    ny, nx = slo.shape[:2]
    inside = path.contains_points(np.c_[slo.ravel(), sla.ravel()]).reshape(ny, nx, k * k).any(-1)
    pts_lo, pts_la = np.r_[blo, olo], np.r_[bla, ola]
    if spec["A"].get("keep_ends") or spec["B"].get("keep_ends"):    # the chains' nodes are host nodes: not tested
        cxy = np.vstack([xyA, xyB])
        far = np.min(np.linalg.norm(np.r_[blk.xy, outline][:, None, :] - cxy[None], axis=2), axis=1) > 1.0
        pts_lo, pts_la = pts_lo[far], pts_la[far]
    for qlo, qla in zip(pts_lo, pts_la):                       # a block / bank point inside a host cell
        i = int(np.floor((qlo - L.lons[0]) / DLON))
        if not 0 <= i < nx:
            continue
        col = L.LAT[:, i:i + 2].mean(1)
        j = int(np.searchsorted(col, qla)) - 1
        if 0 <= j < ny:
            inside[j, i] = True
    protect = _protected(L, spec["A"]) | _protected(L, spec["B"])
    erased = inside & ~protect
    touch = _touch_ends(L, spec["A"]) | _touch_ends(L, spec["B"])
    erased |= touch & ~protect
    # the block's node map: its chains on host nodes, its other nodes new
    nyn, nxn = L.LAT.shape
    hid = np.arange(nyn * nxn).reshape(nyn, nxn)
    ia, ib = blk.joins()
    gmap = np.full(len(blk.xy), -1, np.int64)
    ca, cb = chains[0][0][oa], chains[1][0][ob]
    gmap[ia] = hid[ca[:, 0], ca[:, 1]]
    gmap[ib] = hid[cb[:, 0], cb[:, 1]]
    new = gmap < 0
    gmap[new] = nyn * nxn + np.arange(new.sum())
    moved_node = (np.abs(L.LON - L.LON0) + np.abs(L.LAT - L.LAT0)) > 1e-12
    return dict(L=L, zones=zones, chains=chains, chart=chart, axis=axis, W=W, bS=bS, bN=bN, blk=blk, erased=erased,
                moved_node=moved_node, stations=st, gmap=gmap, wA=wA, wB=wB, hook=hook,
                row_widths=spec.get("row_widths"))


def _protected(L, mouth):
    """The host side of a mouth line within the pinch zone's reach (never erased)."""
    m, f = L.index(mouth)
    ny, nx = len(L.lats) - 1, len(L.lons) - 1
    J, I = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    y, x = (J, I) if mouth["line"] == "col" else (I, J)
    near = (np.abs(y + 0.5 - (f + mouth["lanes"] / 2)) < mouth["Y"] + 1) & (np.abs(x + 0.5 - m) < mouth["X"] + 1)
    return near & L.host_side(mouth)


def _touch_ends(L, mouth):
    """Cells on the block side of the line that hold a node of the chain (its end nodes included); with
    mouth["keep_ends"] only the cells under the chain (the cells beside its two end nodes stay as the host has
    them)."""
    ji, _, _ = L.chain(mouth)
    ny, nx = len(L.lats) - 1, len(L.lons) - 1
    out = np.zeros((ny, nx), bool)
    for j, i in ji:
        for dj in (-1, 0):
            for di in (-1, 0):
                if 0 <= j + dj < ny and 0 <= i + di < nx:
                    out[j + dj, i + di] = True
    if mouth.get("keep_ends"):
        m, f = L.index(mouth)
        n = mouth["lanes"]
        J, I = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
        along = J if mouth["line"] == "col" else I
        out &= (along >= f) & (along < f + n)
    return out & ~L.host_side(mouth)


def _mouth_cells(L, mouth):
    """The host cells next to the chain on the host side (the lanes' continuation)."""
    ji, _, _ = L.chain(mouth)
    out = []
    for (j0, i0), (j1, i1) in zip(ji[:-1], ji[1:]):
        if mouth["line"] == "col":
            out.append((min(j0, j1), i0 if mouth["side"] < 0 else i0 - 1))
        else:
            out.append((j0 if mouth["side"] < 0 else j0 - 1, min(i0, i1)))
    return out


def _ccw(P, q):
    """Quads ordered counter-clockwise seen from outside the sphere."""
    a, b, c = P[q[:, 0]], P[q[:, 1]], P[q[:, 2]]
    s = np.einsum("ij,ij->i", np.cross(b - a, c - a), a)
    q = q.copy()
    q[s < 0] = q[s < 0][:, ::-1]
    return q
