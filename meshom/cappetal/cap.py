"""The cap and the collar of a cap-and-petals lattice: the logical map of the band, the collar and the cap, and the
smoother that places the collar's and the cap's nodes.

Index space. The band-and-collar block has N = n_cols columns (periodic; on the band, column i is the meridian
lon0 + i 360 / N) and the rows Y = 0 .. J (band: Mercator rows, d phi = d lambda cos phi, counted from the band top
down to the south row) and Y = J .. J + K (collar: row J is the band top, row J + K the cap's outline). The cap is an
(My + 1) x (Mx + 1) block of nodes; its outline walked counter-clockwise (seen from outside the sphere) from corner 0
is the collar's top row node for node, N = 2 (Mx + My). The 4 cap corners are the only irregular nodes (valence 3).
A cube-sphere-like cap over the pole joined to a Mercator band is the layout of the LLC grids of MITgcm (Forget et al.,
2015, doi:10.5194/gmd-8-3071-2015); here the cap is one face, the band is the global Mercator band, and the collar
between them is smoothed.

The cap: a Cartesian grid in the Lambert azimuthal plane of its centre. Corners: (+-A, +-B) in that plane, turned by
turn_deg from east toward north; half_sides_deg = the angular distance from the centre to the mid-sides in that
plane (2 arcsin(A / 2)).

The collar: curved spokes (cubic Hermite in the stereographic plane of the cap centre: normal to the outline at the
cap, along the meridian at the band; rows graded from the band's cell to the cap's), then collar and cap smoothed
jointly (smooth_joint) in that plane (conformal, so the shape measure is the sphere's): the Winslow functional
sum_corners w (|e1|^2 + |e2|^2) / (2 det(e1, e2)) plus a size term toward sphere-area targets, w = wet_weight on wet
cells and 1 on land ("land cushion", blurred on the sphere), only row 0 fixed.

Two joins of band and collar: "ring" (a pole-centred cap; row 0 = the band's top row) and "basin" (a shifted cap; row
0 conforms to the band only on arcs over water, the band ends below it on the land between the arcs).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace

import numpy as np

R_KM = 6371.0


# ---- sphere and planes ------------------------------------------------------------------------------------------

def xyz(lon, lat):
    lo, la = np.broadcast_arrays(np.radians(lon), np.radians(lat))
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


def lonlat(P):
    P = np.asarray(P)
    return (np.degrees(np.arctan2(P[..., 1], P[..., 0])),
            np.degrees(np.arcsin(np.clip(P[..., 2] / np.linalg.norm(P, axis=-1), -1, 1))))


def unit(P):
    return P / np.linalg.norm(P, axis=-1, keepdims=True)


def frame(lon_c, lat_c, turn_deg=0.0):
    """(u, v, z): z the centre, u east turned by turn_deg toward north, v = z x u (u x v = z: CCW seen from
    outside). At the pole, east is the east of the meridian lon_c."""
    l, p = np.radians(lon_c), np.radians(lat_c)
    z = np.array([np.cos(p) * np.cos(l), np.cos(p) * np.sin(l), np.sin(p)])
    e = np.array([-np.sin(l), np.cos(l), 0.0])
    n = np.cross(z, e)
    t = np.radians(turn_deg)
    u = np.cos(t) * e + np.sin(t) * n
    return u, np.cross(z, u), z


AZ = {  # rho(theta), theta(rho) on the unit sphere
    "lambert": (lambda t: 2 * np.sin(t / 2), lambda r: 2 * np.arcsin(np.clip(r / 2, 0, 1))),
    "stereo": (lambda t: 2 * np.tan(t / 2), lambda r: 2 * np.arctan(r / 2)),
    "equidistant": (lambda t: t, lambda r: r),
}


class Plane:
    """An azimuthal plane of (lon_c, lat_c), axes turned by turn_deg."""

    def __init__(self, lon_c, lat_c, turn_deg=0.0, kind="stereo"):
        self.u, self.v, self.z = frame(lon_c, lat_c, turn_deg)
        self.kind = kind
        self.f, self.g = AZ[kind]

    def fwd(self, P):
        P = np.asarray(P, float)
        th = np.arccos(np.clip(P @ self.z, -1, 1))
        az = np.arctan2(P @ self.v, P @ self.u)
        r = self.f(th)
        return np.stack([r * np.cos(az), r * np.sin(az)], -1)

    def inv(self, xy):
        xy = np.asarray(xy, float)
        r = np.hypot(xy[..., 0], xy[..., 1])
        th = self.g(r)
        az = np.arctan2(xy[..., 1], xy[..., 0])
        return (np.cos(th)[..., None] * self.z
                + np.sin(th)[..., None] * (np.cos(az)[..., None] * self.u + np.sin(az)[..., None] * self.v))

    def scale(self, P):
        """Plane length per unit sphere length at P (isotropic for the stereographic plane only)."""
        th = np.arccos(np.clip(np.asarray(P) @ self.z, -1, 1))
        return 1.0 / np.cos(th / 2) ** 2 if self.kind == "stereo" else np.ones_like(th)


def merc_rows(lat_s, lat_n, dlam_deg):
    """Latitudes (south to north) of Mercator rows with d phi = d lambda cos phi, counted from lat_n down."""
    y = lambda p: np.log(np.tan(np.pi / 4 + np.radians(p) / 2))   # noqa: E731
    n = int(np.floor((y(lat_n) - y(lat_s)) / np.radians(dlam_deg) + 1e-9))
    yy = y(lat_n) - np.arange(n, -1, -1) * np.radians(dlam_deg)
    return np.degrees(2 * np.arctan(np.exp(yy)) - np.pi / 2)


def merc_lat(y_merc):
    return np.degrees(2 * np.arctan(np.exp(y_merc)) - np.pi / 2)


def merc_y(lat):
    return np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


BASE_N = 720              # basin join: row 0's index layout is fitted at this many columns (nested over N = f BASE_N)


def lattice_lat(lat, dlam_deg=360.0 / BASE_N, top=60.0):
    """The band lattice row (Mercator rows d phi = d lambda cos phi counted from `top`) nearest to lat."""
    d = np.radians(dlam_deg)
    m = round(float((merc_y(top) - merc_y(lat)) / d))
    return float(merc_lat(merc_y(top) - m * d))


_LAND = {}
_SOURCE = {}


def set_land_source(gshhs_dir, cache_dir):
    """Where land_raster reads GSHHS (<gshhs_dir>/<res>/GSHHS_<res>_L1.shp, L5, L6) and caches its raster."""
    _SOURCE.update(gshhs_dir=str(gshhs_dir), cache_dir=str(cache_dir))
    _LAND.clear()
    _TREE.clear()


def land_raster(res="i", pix_deg=0.05):
    """Global lon-lat land raster (True = land) from GSHHS level 1 (+ Antarctica, levels 5 and 6), cached in the
    cache folder (set_land_source); lakes count as land. Also the coast vertices (unit vectors) for land distances.
    The smoother's land cushion and the corner guard use it (GSHHS resolution `i`)."""
    key = (res, pix_deg)
    if key in _LAND:
        return _LAND[key]
    path = os.path.join(_SOURCE["cache_dir"], f"land_gshhs_{res}_{pix_deg:g}.npz")
    if os.path.exists(path):
        d = np.load(path)
        _LAND[key] = (d["land"], d["coast"])
        return _LAND[key]
    import shapefile
    from PIL import Image, ImageDraw
    nx, ny = int(round(360 / pix_deg)), int(round(180 / pix_deg))
    img = Image.new("1", (nx, ny), 0)
    dr = ImageDraw.Draw(img)
    coast = []
    for lvl in ("L1", "L5", "L6"):
        f = os.path.join(_SOURCE["gshhs_dir"], res, f"GSHHS_{res}_{lvl}.shp")
        if not os.path.exists(f):
            continue
        for sh in shapefile.Reader(f).shapes():
            pts = np.asarray(sh.points)
            if len(pts) < 3:
                continue
            parts = list(sh.parts) + [len(pts)]
            for a, b in zip(parts[:-1], parts[1:]):
                q = pts[a:b]
                x = (q[:, 0] + 180.0) / pix_deg
                y = (90.0 - q[:, 1]) / pix_deg
                dr.polygon(list(zip(x.tolist(), y.tolist())), fill=1)
                keep = np.abs(q[:, 1]) < 89.0             # drop the polygon's closure along the pole / dateline
                keep &= np.abs(np.abs(q[:, 0]) - 180.0) > 1e-6
                coast.append(q[keep])
    land = np.array(img, bool)
    cq = np.concatenate(coast)
    cxyz = xyz(cq[:, 0], cq[:, 1]).astype(np.float32)
    os.makedirs(_SOURCE["cache_dir"], exist_ok=True)
    np.savez_compressed(path, land=land, coast=cxyz)
    _LAND[key] = (land, cxyz)
    return _LAND[key]


def is_land(P, res="i", pix_deg=0.05):
    land, _ = land_raster(res, pix_deg)
    lo, la = lonlat(P)
    ny, nx = land.shape
    i = np.clip(((lo + 180.0) / pix_deg).astype(np.int64), 0, nx - 1)
    j = np.clip(((90.0 - la) / pix_deg).astype(np.int64), 0, ny - 1)
    return land[j, i]


_TREE = {}


def cell_centres(P4):
    """(..., 4, 3) quad nodes -> (..., 3) unit centres."""
    return unit(P4.sum(-2))


@dataclass
class CapSpec:
    n_cols: int                         # band columns N = 2 (Mx + My)
    band_top_lat: float                 # ring join: the band's top row; basin join: the Atlantic arc's row
    centre_lon: float = 0.0
    centre_lat: float = 90.0
    turn_deg: float = -89.0             # with centre (0, 90): corner 0 at lon 315 + turn
    half_sides_deg: tuple = (17.6116, 17.6116)   # Lambert half-sides as angles: 2 arcsin(A / 2)
    south_lat: float = -79.0            # the band's south row
    wet_weight: float = 10.0            # land cushion: weight of wet cells (land 1)
    wet_blur: float = 50.0              # land cushion: the wet set dilated by 2 sigma, then blurred by sigma (km)
    size_weight: float = 3.0            # weight of the size term (J / Jt + Jt / J - 2) next to the shape term
    beta: float = 1.0                   # Hermite tangent length / spoke chord of the collar's start
    lon0: float | None = None           # band column 0 (None: least squares to the cap outline)
    max_iter: int = 3000                # L-BFGS iterations of each smoothing pass at most
    nominal_corner_lat: float = 65.0    # ring join: the cap's nominal cell, the Lambert cell of the centred square
                                        # with corners at this latitude
    k_scale: float = 1.0                # K = k_scale x the area budget's rows
    # the band's top by basin (join="basin", shifted cap): row 0 of the collar is a closed curve that conforms to the
    # band only on the arcs (band columns at a lattice row); on the land gaps between arcs its nodes follow the cap
    # outline (see basin_row0); collar targets graded per column
    join: str = "ring"                  # "ring": row 0 = the band top circle; "basin"
    arcs: tuple = ()                    # basin: ((lon_a, lon_b), ...) the conforming arcs, east, on the base lattice
    row0_knots: tuple = ()              # basin: ((lon, lat), ...) the row-0 curve; smoothstep between knots
    corner_guard_km: float = 0.0        # free corners kept this far from the GSHHS coast (penalty; 0: none)
    lattice_top_lat: float = 60.0       # basin: the band lattice's anchor row

    def corners_xy(self, kind="lambert"):
        """(4, 2) the corners in the `kind` plane of the centre (turned), CCW from corner 0 = (-A, -B)."""
        a, b = (2 * np.sin(np.radians(h) / 2) for h in self.half_sides_deg)
        cl = np.array([[-a, -b], [a, -b], [a, b], [-a, b]])
        if kind == "lambert":
            return cl
        pl, pk = Plane(self.centre_lon, self.centre_lat, self.turn_deg, "lambert"), \
            Plane(self.centre_lon, self.centre_lat, self.turn_deg, kind)
        return pk.fwd(pl.inv(cl))

    def corners(self):
        return Plane(self.centre_lon, self.centre_lat, self.turn_deg, "lambert").inv(self.corners_xy())

    def counts(self):
        """(Mx, My): cells along the u and v sides, Mx + My = n_cols / 2, in proportion to the side lengths."""
        c = self.corners()
        la = np.arccos(np.clip(c[0] @ c[1], -1, 1))
        lb = np.arccos(np.clip(c[1] @ c[2], -1, 1))
        half = self.n_cols // 2
        if abs(la - lb) < 1e-9 * la:
            if self.n_cols % 4:
                raise ValueError("a square cap needs n_cols divisible by 4")
            return half // 2, half // 2
        mx = int(round(half * la / (la + lb) / 2)) * 2           # even: the Chebyshev net needs it
        return mx, half - mx


def centred_square(n_cols, corner_lat=65.0, corner_lon=-128.0, band_top_lat=60.0, **kw):
    """A pole-centred square cap with corners at corner_lat on corner_lon + 90 k (corner 0 at corner_lon)."""
    th = np.radians(90.0 - corner_lat)
    a = 2 * np.sin(th / 2) / np.sqrt(2)
    half = float(np.degrees(2 * np.arcsin(a / 2)))
    turn = ((corner_lon - 315.0 + 180.0) % 360.0) - 180.0
    return CapSpec(n_cols, band_top_lat, 0.0, 90.0, turn, (half, half), **kw)


def fit_turn(centre_lon, centre_lat, half_sides_deg, corners_lonlat):
    """turn_deg that brings the 4 corners nearest to the given ones (any start corner, CCW)."""
    target = xyz(*np.asarray(corners_lonlat, float).T)
    best = (np.inf, 0.0)
    for t in np.arange(-180.0, 180.0, 0.05):
        s = CapSpec(4, 0.0, centre_lon, centre_lat, t, half_sides_deg)
        c = s.corners()
        d = min(np.arccos(np.clip((np.roll(c, k, 0) * target).sum(-1), -1, 1)).sum() for k in range(4))
        if d < best[0]:
            best = (d, t)
    return float(best[1]), float(np.degrees(best[0]) / 4)


def outline_index(Mx, My):
    """(N, 2) the (jy, ix) of the cap's outline nodes, CCW from corner 0 = (0, 0)."""
    s1 = [(0, i) for i in range(Mx)]
    s2 = [(j, Mx) for j in range(My)]
    s3 = [(My, i) for i in range(Mx, 0, -1)]
    s4 = [(j, 0) for j in range(My, 0, -1)]
    return np.array(s1 + s2 + s3 + s4, np.int64)


def cap_cartesian(s: CapSpec, Mx, My):
    """(My + 1, Mx + 1, 3) the cap's nodes: a Cartesian grid in the Lambert azimuthal plane of the centre."""
    kind = "lambert"
    c = s.corners_xy(kind)
    a, b = c[2]
    u = np.linspace(-a, a, Mx + 1)
    v = np.linspace(-b, b, My + 1)
    U, V = np.meshgrid(u, v)                                     # (My + 1, Mx + 1)
    return Plane(s.centre_lon, s.centre_lat, s.turn_deg, kind).inv(np.stack([U, V], -1))


def _lbfgs(fg, x, max_iter, tol, log=None, tag="lbfgs", stats=None):
    """L-BFGS (memory 10) with Armijo backtracking; fg(x) -> (E, g), E = inf refuses the step. Returns x, E0, E,
    iterations. stats (dict): filled with exit ("converged": dE < tol E; "max_iter"; "linesearch": no step found)
    and the gradient norms g2_0 (start), g2, ginf (end)."""
    E, g = fg(x)
    if not np.isfinite(E):
        raise ValueError(f"{tag}: the start has inverted corners")
    E0 = E
    g2_0 = float(np.linalg.norm(g))
    reason = "max_iter"
    S, Yh = [], []
    it = 0
    for it in range(max_iter):
        q = g.copy()
        al = []
        for s_, y_ in zip(reversed(S), reversed(Yh)):
            a = (s_ @ q) / (y_ @ s_)
            al.append(a)
            q -= a * y_
        if S:
            q *= (S[-1] @ Yh[-1]) / (Yh[-1] @ Yh[-1])
        for (s_, y_), a in zip(zip(S, Yh), reversed(al)):
            b = (y_ @ q) / (y_ @ s_)
            q += (a - b) * s_
        d = -q
        if d @ g >= 0:
            d = -g
            S, Yh = [], []
        t = 1.0
        while True:
            xn = x + t * d
            En, gn = fg(xn)
            if np.isfinite(En) and En <= E + 1e-4 * t * (d @ g):
                break
            t *= 0.5
            if t < 1e-12:
                break
        if t < 1e-12:
            reason = "linesearch"
            break
        s_, y_ = xn - x, gn - g
        if s_ @ y_ > 1e-30:
            S.append(s_)
            Yh.append(y_)
            if len(S) > 10:
                S.pop(0)
                Yh.pop(0)
        dE = E - En
        x, E, g = xn, En, gn
        if dE < tol * max(abs(E), 1e-12):
            reason = "converged"
            break
        if log and it % 500 == 0:
            log(f"    {tag} it {it} E {E:.6g}")
    if stats is not None:
        stats.update(exit=reason, g2_0=g2_0, g2=float(np.linalg.norm(g)), ginf=float(np.abs(g).max()))
    if log:
        log(f"    {tag}: {reason} after {it + 1} iterations, |g| {g2_0:.3e} -> {np.linalg.norm(g):.3e}")
    return x, E0, E, it + 1


def collar_start(s: CapSpec, lons, cap_outline, K):
    """(K + 1, N, 3) curved spokes from the band top (row 0) to the cap outline (row K) and the K used."""
    pl = Plane(s.centre_lon, s.centre_lat, 0.0, "stereo")
    N = len(lons)
    band = xyz(lons, np.full(N, s.band_top_lat))
    ci = pl.fwd(band)
    sq = pl.fwd(cap_outline)
    tng = np.roll(sq, -1, 0) - np.roll(sq, 1, 0)                 # central difference: the bisector at a corner
    nrm = np.c_[tng[:, 1], -tng[:, 0]]
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    rad = pl.fwd(xyz(lons, np.full(N, s.band_top_lat - 0.01))) - ci   # along the meridian, away from the pole
    rad /= np.linalg.norm(rad, axis=1, keepdims=True)
    L = np.linalg.norm(ci - sq, axis=1)[:, None] * s.beta
    tt = np.linspace(0, 1, 801)[:, None, None]
    h00, h10, h01, h11 = 2 * tt ** 3 - 3 * tt ** 2 + 1, tt ** 3 - 2 * tt ** 2 + tt, -2 * tt ** 3 + 3 * tt ** 2, tt ** 3 - tt ** 2
    cur = h00 * sq[None] + h10 * (L * nrm)[None] + h01 * ci[None] + h11 * (L * rad)[None]   # cap (t = 0) -> band
    Pc = pl.inv(cur)
    seg = np.arccos(np.clip((Pc[1:] * Pc[:-1]).sum(-1), -1, 1))   # arcs on the sphere
    al = np.r_[np.zeros((1, N)), np.cumsum(seg, 0)]
    spoke = al[-1].copy()                                         # spoke length (rad) per column
    al /= al[-1]
    h1 = 2 * np.pi * np.cos(np.radians(s.band_top_lat)) / N      # band cell at the top (rad)
    hc = np.arccos(np.clip((cap_outline * np.roll(cap_outline, -1, 0)).sum(-1), -1, 1)).mean()
    wk = h1 + (hc - h1) * (np.arange(K) + 0.5) / K
    sk = np.r_[0.0, np.cumsum(wk) / wk.sum()]                     # band (0) -> cap (1)
    tr = np.zeros((K + 1, N, 2))
    for i in range(N):
        for d in range(2):
            tr[:, i, d] = np.interp(1 - sk, al[:, i], cur[:, i, d])
    tr[0], tr[-1] = ci, sq
    out = pl.inv(tr)
    out[0], out[-1] = band, cap_outline
    return out, K, {"h1_km": float(h1 * R_KM), "hc_km": float(hc * R_KM), "spoke_km": [float(spoke.min() * R_KM),
                    float(spoke.mean() * R_KM), float(spoke.max() * R_KM)]}


def _joint_fg_py(Y, P, Qn, Rn, ws, wz, At):
    """Per corner: ws (f - 1) + wz (det / jt + jt / det - 2), f = (|e1|^2 + |e2|^2) / (2 det), jt = At k(m)^2 with
    k = 1 + |m|^2 / 4 the scale of the stereographic plane (unit sphere) at the corner triangle's centroid m: the
    size target is a sphere area, wherever the corner moves."""
    n = len(Y)
    G = np.zeros((n, 2))
    E = 0.0
    for c in range(len(P)):
        p, q, r = P[c], Qn[c], Rn[c]
        e1x, e1y = Y[q, 0] - Y[p, 0], Y[q, 1] - Y[p, 1]
        e2x, e2y = Y[r, 0] - Y[p, 0], Y[r, 1] - Y[p, 1]
        det = e1x * e2y - e1y * e2x
        if det <= 0.0:
            return np.inf, G, False
        f = 0.5 * (e1x * e1x + e1y * e1y + e2x * e2x + e2y * e2y) / det
        a = ws[c]
        b = wz[c]
        E += a * (f - 1.0)
        mx = (Y[p, 0] + Y[q, 0] + Y[r, 0]) / 3.0
        my = (Y[p, 1] + Y[q, 1] + Y[r, 1]) / 3.0
        k = 1.0 + 0.25 * (mx * mx + my * my)
        jt = At[c] * k * k
        E += b * (det / jt + jt / det - 2.0)
        dd = b * (1.0 / jt - jt / (det * det))                  # dE / d det
        dj = b * (1.0 / det - det / (jt * jt))                  # dE / d jt
        sa = a / det
        af = sa * f
        g1x = sa * e1x - af * e2y + dd * e2y
        g1y = sa * e1y + af * e2x - dd * e2x
        g2x = sa * e2x + af * e1y - dd * e1y
        g2y = sa * e2y - af * e1x + dd * e1x
        gm = dj * At[c] * k / 3.0                                # d jt / d m = At k m; d m / d Y = 1 / 3
        gmx, gmy = gm * mx, gm * my
        G[q, 0] += g1x + gmx
        G[q, 1] += g1y + gmy
        G[r, 0] += g2x + gmx
        G[r, 1] += g2y + gmy
        G[p, 0] += gmx - g1x - g2x
        G[p, 1] += gmy - g1y - g2y
    return E, G, True


try:
    from numba import njit
    _joint_fg = njit(cache=True, fastmath=False)(_joint_fg_py)
except Exception:                                                # pragma: no cover
    _joint_fg = _joint_fg_py


def _joint_fg_chunks_py(Y, P, Qn, Rn, ws, wz, At, Gs, Es, bad):
    """_joint_fg over nt chunks of the corners in parallel, each into its own gradient Gs[t] (summed by the caller)."""
    nt = Gs.shape[0]
    m = len(P)
    for t in prange(nt):
        Gt = Gs[t]
        Gt[:] = 0.0
        Es[t] = 0.0
        bad[t] = False
        for c in range(t * m // nt, (t + 1) * m // nt):
            p, q, r = P[c], Qn[c], Rn[c]
            e1x, e1y = Y[q, 0] - Y[p, 0], Y[q, 1] - Y[p, 1]
            e2x, e2y = Y[r, 0] - Y[p, 0], Y[r, 1] - Y[p, 1]
            det = e1x * e2y - e1y * e2x
            if det <= 0.0:
                bad[t] = True
                break
            f = 0.5 * (e1x * e1x + e1y * e1y + e2x * e2x + e2y * e2y) / det
            a = ws[c]
            b = wz[c]
            mx = (Y[p, 0] + Y[q, 0] + Y[r, 0]) / 3.0
            my = (Y[p, 1] + Y[q, 1] + Y[r, 1]) / 3.0
            k = 1.0 + 0.25 * (mx * mx + my * my)
            jt = At[c] * k * k
            Es[t] += a * (f - 1.0) + b * (det / jt + jt / det - 2.0)
            dd = b * (1.0 / jt - jt / (det * det))
            dj = b * (1.0 / det - det / (jt * jt))
            sa = a / det
            af = sa * f
            g1x = sa * e1x - af * e2y + dd * e2y
            g1y = sa * e1y + af * e2x - dd * e2x
            g2x = sa * e2x + af * e1y - dd * e1y
            g2y = sa * e2y - af * e1x + dd * e1x
            gm = dj * At[c] * k / 3.0
            gmx, gmy = gm * mx, gm * my
            Gt[q, 0] += g1x + gmx
            Gt[q, 1] += g1y + gmy
            Gt[r, 0] += g2x + gmx
            Gt[r, 1] += g2y + gmy
            Gt[p, 0] += gmx - g1x - g2x
            Gt[p, 1] += gmy - g1y - g2y


def _sum_chunks_py(Gs, G):
    nt, n = Gs.shape[0], Gs.shape[1]
    for i in prange(n):
        a0 = 0.0
        a1 = 0.0
        for t in range(nt):
            a0 += Gs[t, i, 0]
            a1 += Gs[t, i, 1]
        G[i, 0] = a0
        G[i, 1] = a1


try:
    from numba import prange
    _joint_fg_chunks = njit(cache=True, parallel=True)(_joint_fg_chunks_py)
    _sum_chunks = njit(cache=True, parallel=True)(_sum_chunks_py)
except Exception:                                                # pragma: no cover
    prange = range
    _joint_fg_chunks, _sum_chunks = _joint_fg_chunks_py, _sum_chunks_py


def joint_targets(s: CapSpec, N, Mx, My, K=None):
    """Sphere-area targets (unit sphere): the cap's nominal cell h_c (the Lambert cell of the centred square with
    corners at nominal_corner_lat), collar rows graded from the band's top cell h_b to h_c; K from the area budget
    (area north of the band top minus Mx My h_c^2) unless given; the collar targets scaled to fill that area."""
    phb = np.radians(s.band_top_lat)
    h_b = 2 * np.pi * np.cos(phb) / N
    th = np.radians(90.0 - s.nominal_corner_lat)
    h_c = np.sqrt(8 * np.sin(th / 2) ** 2 / (Mx * My))
    A_col = 2 * np.pi * (1 - np.sin(phb)) - Mx * My * h_c ** 2
    mean_h2 = (h_b ** 2 - h_c ** 2) / (2 * np.log(h_b / h_c)) if abs(h_b - h_c) > 1e-12 else h_c ** 2
    if K is None:
        K = max(2, int(round(s.k_scale * A_col / (N * mean_h2))))
    t = (np.arange(K) + 0.5) / K
    h = h_b * (h_c / h_b) ** t
    Ak = h ** 2 * A_col / (N * (h ** 2).sum())
    return dict(h_b=float(h_b), h_c=float(h_c), K=int(K), A_rows=Ak, A_cap=float(h_c ** 2), A_col=float(A_col))


GUARD_WEIGHT = 1.0        # corner guard: GUARD_WEIGHT ((d_g - d) / d_g)^2 per corner inside d_g of the coast


def row0_lat_fn(knots):
    """lat(lon) through the knots ((lon, lat), ... increasing lon, one turn, periodic): smoothstep between knots."""
    L = np.asarray(knots, float)
    xs = np.r_[L[:, 0], L[0, 0] + 360.0]
    ys = np.r_[L[:, 1], L[0, 1]]

    def f(lon):
        lo = (np.asarray(lon, float) - xs[0]) % 360.0 + xs[0]
        k = np.clip(np.searchsorted(xs, lo, side="right") - 1, 0, len(L) - 1)
        t = (lo - xs[k]) / (xs[k + 1] - xs[k])
        return ys[k] + (ys[k + 1] - ys[k]) * t * t * (3.0 - 2.0 * t)
    return f


def basin_row0(s: CapSpec, N=None):
    """Row 0 of the basin join at N columns: lon (N,), lat (N,), arcs (list of dicts: ring index of the arc's first
    node `idx`, nodes `n`, `lon_a`, `lon_b`, `lat`, the lattice column of its first node `col` (mod N) and its
    lattice row counted from the lattice top `m_top`; `gap_after`: the gap to the next arc). Arc k has the band's
    columns; its start index is fitted at BASE_N (the arc's middle on the outline node of the same longitude: no mean
    drift) and scaled by f = N / BASE_N. On a gap (land) the node follows the outline node of the same index, lon =
    lon_outline - drift(u), u the fraction of the gap, drift a cubic Hermite between the arcs' end drifts with their
    slopes (row 0's spacing is continuous at the arc ends, and the spokes stay short where the collar is thin, at the
    cap's corners).    The same functions at every N: row 0 at N contains row 0 at BASE_N node for node."""
    N = N or s.n_cols
    f = N // BASE_N
    if f * BASE_N != N:
        raise ValueError(f"basin join: n_cols {N} is not a multiple of {BASE_N}")
    lat_fn = row0_lat_fn(s.row0_knots)
    D0 = 360.0 / BASE_N

    def outline_lon(n):
        sn = replace(s, n_cols=n)
        Mx, My = sn.counts()
        cap = cap_cartesian(sn, Mx, My)
        oi = outline_index(Mx, My)
        lo, _ = lonlat(cap[oi[:, 0], oi[:, 1]])
        return np.degrees(np.unwrap(np.radians(lo)))

    lou0 = outline_lon(BASE_N)
    louN = lou0 if N == BASE_N else outline_lon(N)
    louN = louN + (lou0[0] - louN[0])
    wrap = lambda x: ((np.asarray(x) + 180.0) % 360.0) - 180.0   # noqa: E731
    arcs = [(float(a), float(b)) for a, b in s.arcs]
    n0 = [int(round((b - a) / D0)) + 1 for a, b in arcs]
    st = []
    for (a, b), n in zip(arcs, n0):
        if abs((a - s.lon0) / D0 - round((a - s.lon0) / D0)) > 1e-9 or abs((b - a) / D0 - (n - 1)) > 1e-9:
            raise ValueError(f"basin join: arc {a}..{b} is not on the {BASE_N}-column lattice from lon0 {s.lon0}")
        x = (0.5 * (a + b) - lou0[0]) % 360.0 + lou0[0]
        c = float(np.interp(x, lou0, np.arange(BASE_N)))
        st.append(int(round(c - (n - 1) / 2.0)) % BASE_N)
    order = np.argsort(st)
    arcs = [arcs[i] for i in order]
    n0 = [n0[i] for i in order]
    st = [st[i] for i in order]
    lon = np.full(N, np.nan)
    out = []
    for (a, b), n, s0 in zip(arcs, n0, st):
        la = float(lat_fn(np.array([0.5 * (a + b)]))[0])
        if np.abs(lat_fn(np.linspace(a, b, 50)) - la).max() > 1e-9:
            raise ValueError(f"basin join: row 0 is not flat on the arc {a}..{b}")
        nN = f * (n - 1) + 1
        lon[(f * s0 + np.arange(nN)) % N] = a + np.arange(nN) * 360.0 / N
        m_top = int(round(float((merc_y(s.lattice_top_lat) - merc_y(la)) / np.radians(360.0 / N))))
        out.append(dict(idx=int(f * s0), n=int(nN), lon_a=a, lon_b=b, lat=la, m_top=m_top,
                        col=int(round((a - s.lon0) / (360.0 / N))) % N))
    na = len(arcs)
    for k in range(na):
        b0, a1 = arcs[k][1], arcs[(k + 1) % na][0]
        e0 = st[k] + n0[k] - 1                                   # BASE_N index of arc k's last node
        s1 = st[(k + 1) % na] + (BASE_N if k == na - 1 else 0)   # ... of arc k + 1's first node (unwrapped)
        m0 = s1 - e0
        if m0 < 2:
            raise ValueError(f"basin join: arcs {k} and {k + 1} overlap on the ring")
        i0 = lambda j: lou0[j % BASE_N] + 360.0 * (j // BASE_N)  # noqa: E731
        d_e = float(wrap(i0(e0) - b0))
        d_s = float(wrap(i0(s1) - a1))
        sl_e = (i0(e0) - i0(e0 - 1) - D0) * m0                   # d drift / d u at the gap's ends
        sl_s = (i0(s1 + 1) - i0(s1) - D0) * m0
        M = f * m0
        u = np.arange(M + 1) / M
        # knots: the gap's ends (the arcs' drift and slope) and every cap corner inside the gap (drift 0: the corner's
        # spoke starts straight below it, where the collar is thinnest); slopes inside: centred differences
        cidx = [c for c in (BASE_N // 4) * np.arange(4) for c in (c, c + BASE_N) if e0 < c < s1]
        ku = np.r_[0.0, (np.array(sorted(cidx), float) - e0) / m0, 1.0]
        kd = np.r_[d_e, np.zeros(len(cidx)), d_s]
        ks = np.r_[sl_e, [(kd[j + 1] - kd[j - 1]) / (ku[j + 1] - ku[j - 1]) for j in range(1, len(ku) - 1)], sl_s]
        seg = np.clip(np.searchsorted(ku, u, side="right") - 1, 0, len(ku) - 2)
        hh = ku[seg + 1] - ku[seg]
        t = (u - ku[seg]) / hh
        h00, h10, h01, h11 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t, -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
        drift = h00 * kd[seg] + h10 * hh * ks[seg] + h01 * kd[seg + 1] + h11 * hh * ks[seg + 1]
        jj = f * e0 + np.arange(M + 1)
        lg = louN[jj % N] + 360.0 * (jj // N) - drift
        lg = lg + (b0 - lg[0])                                   # exact ends (equal up to a turn and rounding)
        lg = lg + (a1 + 360.0 * round((lg[-1] - a1) / 360.0) - lg[-1]) * u
        sp = np.diff(lg)
        if (sp <= 0).any():
            raise ValueError(f"basin join: gap {k} folds (row-0 spacing <= 0)")
        lon[jj[1:-1] % N] = lg[1:-1]
        out[k]["gap_after"] = dict(segments=int(M), lon_deg=float((a1 - b0) % 360.0),
                                   spacing_over_band_min_max=[float(sp.min() / (360.0 / N)), float(sp.max() / (360.0 / N))],
                                   drift_ends_deg=[d_e, d_s], corner_anchors=len(cidx))
    lat = lat_fn(lon)
    for a in out:
        ii = (a["idx"] + np.arange(a["n"])) % N
        lat[ii] = a["lat"]
    lon = np.degrees(np.unwrap(np.radians(lon)))
    return lon, lat, out


def basin_hc(s: CapSpec, Mx, My):
    """The cap's own nominal cell (unit sphere): the Lambert cell of the cap, sqrt(4 A B / (Mx My))."""
    a, b = (2 * np.sin(np.radians(h) / 2) for h in s.half_sides_deg)
    return float(np.sqrt(4 * a * b / (Mx * My)))


def basin_targets(s: CapSpec, row0, Mx, My, K=None):
    """Sphere-area targets of the basin join (unit sphere): cap cells the cap's Lambert cell h_c; collar cell (r, i)
    graded log-linearly in the row from row 0's cell width h1_i (the arc between row-0 nodes i, i + 1) to h_c; K from
    the area budget (area north of row 0 minus Mx My h_c^2) unless given; collar targets scaled to fill that area."""
    hc = basin_hc(s, Mx, My)
    h1 = np.arccos(np.clip((row0 * np.roll(row0, -1, 0)).sum(-1), -1, 1))
    lo, la = lonlat(row0)
    lam = np.unwrap(np.radians(lo))
    dl = 0.5 * (np.roll(lam, -1) - np.roll(lam, 1))
    dl[0] += np.pi
    dl[-1] += np.pi
    A0 = float(((1.0 - np.sin(np.radians(la))) * dl).sum())
    A_col = A0 - Mx * My * hc ** 2
    m2 = np.where(np.abs(h1 - hc) > 1e-12, (h1 ** 2 - hc ** 2) / (2 * np.log(h1 / hc)), hc ** 2)
    if K is None:
        K = max(2, int(round(s.k_scale * A_col / m2.sum())))
    t = (np.arange(K) + 0.5) / K
    h = h1[None, :] * (hc / h1[None, :]) ** t[:, None]
    Ak = h ** 2 * A_col / (h ** 2).sum()
    return dict(h_b=float(np.median(h1)), h_c=hc, K=int(K), A_rows=Ak, A_cap=float(hc ** 2), A_col=float(A_col),
                budget_scale=float(A_col / (h ** 2).sum()))


def collar_start_row0(s: CapSpec, row0, outline, K, beta=1.0):
    """(K + 1, N, 3) curved spokes from a given row 0 to the cap outline (as collar_start), rows graded per column
    from row 0's local cell to the cap's cell (the shape of basin_targets)."""
    pl = Plane(s.centre_lon, s.centre_lat, 0.0, "stereo")
    N = len(row0)
    arc = lambda a, b: np.arccos(np.clip((a * b).sum(-1), -1, 1))   # noqa: E731
    h1 = 0.5 * (arc(row0, np.roll(row0, -1, 0)) + arc(row0, np.roll(row0, 1, 0)))
    hc = arc(outline, np.roll(outline, -1, 0)).mean()
    ci, sq = pl.fwd(row0), pl.fwd(outline)
    tng = np.roll(sq, -1, 0) - np.roll(sq, 1, 0)
    nrm = np.c_[tng[:, 1], -tng[:, 0]]
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    lo, la = lonlat(row0)
    rad = pl.fwd(xyz(lo, la - 0.01)) - ci
    rad /= np.linalg.norm(rad, axis=1, keepdims=True)
    L = np.linalg.norm(ci - sq, axis=1)[:, None] * beta
    tt = np.linspace(0, 1, 801)[:, None, None]
    h00, h10, h01, h11 = 2 * tt ** 3 - 3 * tt ** 2 + 1, tt ** 3 - 2 * tt ** 2 + tt, -2 * tt ** 3 + 3 * tt ** 2, tt ** 3 - tt ** 2
    cur = h00 * sq[None] + h10 * (L * nrm)[None] + h01 * ci[None] + h11 * (L * rad)[None]   # cap (t = 0) -> row 0
    Pc = pl.inv(cur)
    seg = np.arccos(np.clip((Pc[1:] * Pc[:-1]).sum(-1), -1, 1))
    al = np.r_[np.zeros((1, N)), np.cumsum(seg, 0)]
    spoke = al[-1].copy()
    al /= al[-1]
    t = (np.arange(K) + 0.5) / K
    tr = np.zeros((K + 1, N, 2))
    for i in range(N):
        wk = h1[i] * (hc / h1[i]) ** t
        sk = np.r_[0.0, np.cumsum(wk) / wk.sum()]
        for d in range(2):
            tr[:, i, d] = np.interp(1 - sk, al[:, i], cur[:, i, d])
    tr[0], tr[-1] = ci, sq
    out = pl.inv(tr)
    out[0], out[-1] = row0, outline
    return out, {"h1_km_min_max": [float(h1.min() * R_KM), float(h1.max() * R_KM)], "hc_km": float(hc * R_KM),
                 "spoke_km": [float(spoke.min() * R_KM), float(spoke.mean() * R_KM), float(spoke.max() * R_KM)],
                 "beta": float(beta)}


REFRESH_ITER = 500        # the weight-refresh (second) pass of a warm-started joint grid: iterations at most


def joint_weights(s: CapSpec, centres, wet):
    """Land-cushion weights of the joint block's cells, centres (n, 3), wet (n,): on the sphere across collar and
    cap, w = 1 + (wet_weight - 1) max(wet, Phi((2 sig - d) / sig)), d = great-circle distance (km) to the nearest wet
    cell centre, sig = wet_blur km, Phi the normal CDF: the profile of a straight coast dilated by 2 sig and blurred
    by sig."""
    sig = float(s.wet_blur)
    if sig <= 0 or not wet.any():
        return np.where(wet, s.wet_weight, 1.0)
    from scipy.spatial import cKDTree
    from scipy.special import ndtr
    U = unit(np.asarray(centres, float))
    dmax = 6.0 * sig / R_KM
    ch, _ = cKDTree(U[wet]).query(U, k=1, distance_upper_bound=2 * np.sin(dmax / 2))
    with np.errstate(invalid="ignore"):
        d = 2 * np.arcsin(np.clip(ch / 2, 0, 1)) * R_KM
    gw = np.where(np.isfinite(ch), ndtr((2 * sig - d) / sig), 0.0)
    return 1.0 + (s.wet_weight - 1.0) * np.maximum(gw, wet)


def smooth_joint(s: CapSpec, col, cap, wet_fn=None, log=None, start_col=None, start_cap=None, chunks=1):
    """The collar (rows 1..K, row K = the cap outline) and the cap's nodes as one block in the stereographic plane of
    the cap centre; fixed: the band's top row (row 0). Shape (scale-free Winslow) + size (sphere areas of
    joint_targets or basin_targets) terms, both weighted by the land cushion; two passes, the weights refreshed for
    the second (a warm start's second pass at most REFRESH_ITER iterations). chunks: 1 = the serial kernel, > 1 = the
    corners in that many chunks in parallel (the sum order, and so the last bits, depend on it)."""
    pl = Plane(s.centre_lon, s.centre_lat, 0.0, "stereo")
    K1, N, _ = col.shape
    K = K1 - 1
    My1, Mx1, _ = cap.shape
    Mx, My = Mx1 - 1, My1 - 1
    oi = outline_index(Mx, My)
    nco = K * N
    cap_id = nco + np.arange(My1 * Mx1).reshape(My1, Mx1)
    rid = np.empty((K1, N), np.int64)
    rid[:K] = np.arange(nco).reshape(K, N)
    rid[K] = cap_id[oi[:, 0], oi[:, 1]]
    r, i = np.meshgrid(np.arange(K), np.arange(N), indexing="ij")
    i1 = (i + 1) % N
    qc = np.stack([rid[r, i], rid[r, i1], rid[r + 1, i1], rid[r + 1, i]], -1).reshape(-1, 4)
    jy, ix = np.meshgrid(np.arange(My), np.arange(Mx), indexing="ij")
    qa = np.stack([cap_id[jy, ix], cap_id[jy, ix + 1], cap_id[jy + 1, ix + 1], cap_id[jy + 1, ix]], -1).reshape(-1, 4)
    quads = np.concatenate([qc, qa])
    C0 = col if start_col is None else start_col
    A0 = cap if start_cap is None else start_cap
    X = np.concatenate([pl.fwd(C0[:K]).reshape(-1, 2), pl.fwd(A0).reshape(-1, 2)])
    X[:N] = pl.fwd(col[0])
    fixed = np.zeros(len(X), bool)
    fixed[:N] = True
    corners = cap_id[[0, 0, -1, -1], [0, -1, -1, 0]]
    if s.join == "basin":
        tg = basin_targets(s, col[0], Mx, My, K)
        At_cell = np.r_[tg["A_rows"].ravel(), np.full(Mx * My, tg["A_cap"])]
    else:
        tg = joint_targets(s, N, Mx, My, K)
        At_cell = np.r_[np.repeat(tg["A_rows"], N), np.full(Mx * My, tg["A_cap"])]
    refresh = start_col is not None
    passes = 2
    P_, Q_, R_ = quads.ravel(), np.roll(quads, -1, 1).ravel(), np.roll(quads, 1, 1).ravel()
    live = ~(fixed[P_] & fixed[Q_] & fixed[R_])
    P_, Q_, R_ = P_[live], Q_[live], R_[live]
    Atc = np.repeat(At_cell, 4)[live]
    free = np.flatnonzero(~fixed)
    guard = s.corner_guard_km > 0
    if guard:                                                    # corner guard: a penalty inside d_g of the coast
        from scipy.spatial import cKDTree
        coast = land_raster("i")[1].astype(float)
        if "i" not in _TREE:
            _TREE["i"] = cKDTree(land_raster("i")[1])
        gtree = _TREE["i"]
        pos = np.full(len(X), -1, np.int64)
        pos[free] = np.arange(len(free))
        cpos = pos[corners]
        dg = float(s.corner_guard_km)
        gstat = {"active_evals": 0, "min_km": np.inf}

    def guard_term(Y):
        """(penalty, (4, 2) gradient in the plane) of the corner guard at the corners' positions Y[corners]."""
        Xc = Y[corners]
        Pc = pl.inv(Xc)
        ch, j = gtree.query(Pc)
        d = 2 * np.arcsin(np.clip(ch / 2, 0, 1)) * R_KM
        gstat["min_km"] = min(gstat["min_km"], float(d.min()))
        sh = d < dg
        g = np.zeros((4, 2))
        if not sh.any():
            return 0.0, g
        gstat["active_evals"] += 1
        Xv = pl.fwd(coast[j])
        dirn = Xc - Xv
        dirn /= np.maximum(np.linalg.norm(dirn, axis=1, keepdims=True), 1e-30)   # a corner on a coast vertex: no NaN
        k = 1.0 + 0.25 * (Xc ** 2).sum(1)                       # plane length per unit sphere length
        dd = dirn * (R_KM / k)[:, None]                          # d (km) / d X
        e = np.where(sh, (dg - d) / dg, 0.0)
        g = (-2.0 * GUARD_WEIGHT * e / dg)[:, None] * dd
        return float(GUARD_WEIGHT * (e ** 2).sum()), g

    info = []
    for ps in range(passes):
        if guard:                                                # the guard's record is per pass
            gstat["active_evals"], gstat["min_km"] = 0, np.inf
        if wet_fn is not None and s.wet_weight != 1.0:
            Cc = cell_centres(pl.inv(X)[quads])
            w = joint_weights(s, Cc, wet_fn(Cc))
        else:
            w = np.ones(len(quads))
        wsc = np.repeat(w, 4)[live]
        wzc = s.size_weight * wsc
        wsum = wsc.sum()
        Y = X.copy()
        nt = max(1, int(chunks))
        if nt > 1:
            from numba import config, set_num_threads
            set_num_threads(min(nt, config.NUMBA_NUM_THREADS))   # the result depends on the chunks, not the threads
            Gs, Es, bad, Gb = np.zeros((nt, len(X), 2)), np.zeros(nt), np.zeros(nt, np.bool_), np.zeros((len(X), 2))

        def fg(xf):
            Y[free] = xf.reshape(-1, 2)
            if nt > 1:
                _joint_fg_chunks(Y, P_, Q_, R_, wsc, wzc, Atc, Gs, Es, bad)
                if bad.any():
                    return np.inf, None
                _sum_chunks(Gs, Gb)
                return Es.sum() / wsum, (Gb[free] / wsum).ravel()
            E, G, ok = _joint_fg(Y, P_, Q_, R_, wsc, wzc, Atc)
            if not ok:
                return np.inf, None
            return E / wsum, (G[free] / wsum).ravel()

        fgx = fg
        if guard:
            def fgx(xf):
                E, g = fg(xf)
                if not np.isfinite(E):
                    return E, g
                pen, gp = guard_term(Y)
                if pen > 0:
                    g = g.reshape(-1, 2).copy()
                    g[cpos] += gp
                    E, g = E + pen, g.ravel()
                return E, g

        mi = min(s.max_iter, REFRESH_ITER) if (refresh and ps > 0) else s.max_iter
        st = {}
        x, E0, E, it = _lbfgs(fgx, X[free].ravel().copy(), mi, 1e-10, log, "joint", st)
        X[free] = x.reshape(-1, 2)
        info.append(dict({"iters": it, "E0": float(E0), "E": float(E), "nodes_free": int(len(free)),
                          "weight_mean": float(w.mean()), "refresh": bool(refresh and ps > 0)}, **st))
        if guard:
            info[-1]["corner_guard"] = dict(km=dg, evals_active=int(gstat["active_evals"]),
                                            min_km_seen=round(float(gstat["min_km"]), 1))
    Pn = pl.inv(X)
    cap_out = Pn[nco:].reshape(My1, Mx1, 3)
    col_out = np.empty_like(col)
    col_out[:K] = Pn[:nco].reshape(K, N, 3)
    col_out[0] = col[0]
    col_out[K] = cap_out[oi[:, 0], oi[:, 1]]
    meta = {k: v for k, v in tg.items() if k != "A_rows"}
    meta.update(h_b_km=tg["h_b"] * R_KM, h_c_km=tg["h_c"] * R_KM)
    if guard:
        gstat["active_evals"], gstat["min_km"] = 0, np.inf
        guard_term(X)
        meta["corner_guard_end_km"] = round(float(gstat["min_km"]), 1)
    return col_out, cap_out, info, meta


@dataclass
class Grid:
    spec: CapSpec
    lons: np.ndarray            # (N,) band columns
    band_lat: np.ndarray        # (J + 1,) south to north; band_lat[-1] = band top
    collar: np.ndarray          # (K + 1, N, 3); row 0 = band top, row K = cap outline
    cap: np.ndarray             # (My + 1, Mx + 1, 3)
    info: dict = field(default_factory=dict)

    @property
    def N(self):
        return len(self.lons)

    @property
    def J(self):
        return len(self.band_lat) - 1

    @property
    def K(self):
        return len(self.collar) - 1

    @property
    def band(self):
        return xyz(self.lons[None, :], self.band_lat[:, None])

    @property
    def dlam(self):
        return 360.0 / self.N


def fit_lon0(cap_outline, N):
    lo, _ = lonlat(cap_outline)
    lo = np.degrees(np.unwrap(np.radians(lo)))
    off = lo - np.arange(N) * 360.0 / N
    return float(((off.mean() + 180.0) % 360.0) - 180.0)


def build_nodes(s: CapSpec, wet_fn=None, log=None, collar_start_from=None, chunks=1) -> Grid:
    """The grid's nodes. wet_fn(P) -> bool (default: GSHHS raster). collar_start_from: a coarser Grid of the same
    map whose collar and cap (interpolated) warm-start the smoothing."""
    if wet_fn is None:
        wet_fn = lambda P: ~is_land(P)                           # noqa: E731
    if s.join == "basin":
        return build_nodes_basin(s, wet_fn, log, collar_start_from, chunks)
    Mx, My = s.counts()
    N = s.n_cols
    assert 2 * (Mx + My) == N
    cap, cinfo = cap_cartesian(s, Mx, My), {}
    oi = outline_index(Mx, My)
    outline = cap[oi[:, 0], oi[:, 1]]
    lon0 = s.lon0 if s.lon0 is not None else fit_lon0(outline, N)
    lons = lon0 + np.arange(N) * 360.0 / N
    band_lat = merc_rows(s.south_lat, s.band_top_lat, 360.0 / N)
    K0 = None
    if collar_start_from is not None:
        g0 = collar_start_from
        K0 = int(round(g0.K * N / g0.N))
    if K0 is None:
        K0 = joint_targets(s, N, Mx, My)["K"]
    col, K, sinfo = collar_start(s, lons, outline, K0)
    info = {"Mx": Mx, "My": My, "N": N, "J": len(band_lat) - 1, "K": K, "lon0": lon0, "cap": cinfo, "spokes": sinfo}
    pl = Plane(s.centre_lon, s.centre_lat, 0.0, "stereo")
    start_col = start_cap = None
    if collar_start_from is not None:
        f = N / g0.N
        g0Mx, g0My = g0.cap.shape[1] - 1, g0.cap.shape[0] - 1
        start_cap = pl.inv(bilinear_block(pl.fwd(g0.cap), (np.arange(Mx + 1) * g0Mx / Mx)[None, :],
                                          (np.arange(My + 1) * g0My / My)[:, None], periodic=False))
        start_col = pl.inv(bilinear_block(pl.fwd(g0.collar), (np.arange(N) / f)[None, :],
                                          (np.arange(K + 1) * g0.K / K)[:, None], periodic=True))
        start_col[0] = col[0]
        start_col[K] = start_cap[oi[:, 0], oi[:, 1]]
    try:
        col, cap, sm, meta = smooth_joint(s, col, cap, wet_fn, log, start_col, start_cap, chunks)
    except ValueError:
        if start_col is None:
            raise
        if log:
            log("    warm start inverted: cold start")
        col, cap, sm, meta = smooth_joint(s, col, cap, wet_fn, log, chunks=chunks)
        sm.append({"warm_start": "failed, cold start"})
    info["smooth"] = sm
    info["joint"] = meta
    return Grid(s, lons, band_lat, col, cap, info)


def build_nodes_basin(s: CapSpec, wet_fn, log=None, collar_start_from=None, chunks=1) -> Grid:
    """build_nodes for join="basin": row 0 from basin_row0, curved spokes (collar_start_row0), collar and cap smoothed
    jointly (smooth_joint). Grid.lons = row 0's longitudes (not uniform on the gaps), Grid.band_lat = the band
    lattice (merc_rows from south_lat to lattice_top_lat); info["row0"]["arcs"] the arcs."""
    Mx, My = s.counts()
    N = s.n_cols
    cap, cinfo = cap_cartesian(s, Mx, My), {}
    oi = outline_index(Mx, My)
    outline = cap[oi[:, 0], oi[:, 1]]
    lon, lat, arcs = basin_row0(s, N)
    row0 = xyz(lon, lat)
    band_lat = merc_rows(s.south_lat, s.lattice_top_lat, 360.0 / N)
    g0 = collar_start_from
    K0 = int(round(g0.K * N / g0.N)) if g0 is not None else None
    K = basin_targets(s, row0, Mx, My, K0)["K"]
    info = {"join": "basin", "Mx": Mx, "My": My, "N": N, "J": len(band_lat) - 1, "K": K, "cap": cinfo,
            "row0": {"arcs": arcs}}
    start_col = start_cap = None
    if g0 is not None:
        pl = Plane(s.centre_lon, s.centre_lat, 0.0, "stereo")
        g0Mx, g0My = g0.cap.shape[1] - 1, g0.cap.shape[0] - 1
        start_cap = pl.inv(bilinear_block(pl.fwd(g0.cap), (np.arange(Mx + 1) * g0Mx / Mx)[None, :],
                                          (np.arange(My + 1) * g0My / My)[:, None], periodic=False))
        start_col = pl.inv(bilinear_block(pl.fwd(g0.collar), (np.arange(N) * g0.N / N)[None, :],
                                          (np.arange(K + 1) * g0.K / K)[:, None], periodic=True))
        start_col[0] = row0
        start_col[K] = start_cap[oi[:, 0], oi[:, 1]]
    res = None
    if start_col is not None:
        col, sinfo = collar_start_row0(s, row0, outline, K)
        try:
            res = smooth_joint(s, col, cap, wet_fn, log, start_col, start_cap, chunks)
        except ValueError:
            if log:
                log("    warm start inverted: cold start")
            info["warm_start"] = "failed, cold start"
    if res is None:
        for beta in (1.0, 0.6, 0.3, 0.0):                        # shorter Hermite tangents until the start is valid
            col, sinfo = collar_start_row0(s, row0, outline, K, beta)
            try:
                res = smooth_joint(s, col, cap, wet_fn, log, chunks=chunks)
                break
            except ValueError:
                if log:
                    log(f"    start inverted with beta {beta}")
        if res is None:
            raise ValueError("basin join: no valid start")
    col, cap, sm, meta = res
    info.update(spokes=sinfo, smooth=sm, joint=meta)
    return Grid(s, lon, band_lat, col, cap, info)


def save_grid(g: Grid, path):
    import json
    from dataclasses import asdict
    np.savez(path, lons=g.lons, band_lat=g.band_lat, collar=g.collar, cap=g.cap,
             spec=json.dumps(asdict(g.spec)), info=json.dumps(g.info, default=float))


def load_grid(path) -> Grid:
    import json
    d = np.load(path)
    sp = json.loads(str(d["spec"]))
    sp["half_sides_deg"] = tuple(sp["half_sides_deg"])
    for k in ("arcs", "row0_knots"):                            # JSON gives lists: back to the spec's nested tuples
        if k in sp:
            sp[k] = _as_tuple(sp[k])
    return Grid(CapSpec(**sp), d["lons"], d["band_lat"], d["collar"], d["cap"], json.loads(str(d["info"])))


def _as_tuple(v):
    """lists (from JSON) to nested tuples, as the CapSpec fields hold them; other values unchanged."""
    return tuple(_as_tuple(x) for x in v) if isinstance(v, (list, tuple)) else v


def spec_key(s: CapSpec):
    import hashlib
    import json
    from dataclasses import asdict
    return hashlib.md5(json.dumps(asdict(s), sort_keys=True).encode()).hexdigest()[:10]


def grid_key(s: CapSpec, chunks, blas, prev: str) -> str:
    """The cache key of a grid: its spec (spec_key, its iterations included), the joint kernel's chunks, the OpenBLAS
    threads and the key of the grid it was warm-started from ("cold" for none), so that a change at any earlier stage
    changes the key of every later one."""
    import hashlib
    import json
    return hashlib.md5(json.dumps([spec_key(s), int(chunks), blas, prev]).encode()).hexdigest()[:10]


def cached_grid(s: CapSpec, folder, log=None, collar_start_from=None, chunks=1, blas=None):
    """build_nodes with a cache in folder/grid_<n_cols>_<grid_key>.npz; the key is kept in the grid's info["key"] (the
    next stage's prev), with start = "cold" or "w<N0>-<key0>" (the grid it was warm-started from), chunks and
    blas_threads."""
    os.makedirs(folder, exist_ok=True)
    g0 = collar_start_from
    prev = "cold" if g0 is None else g0.info["key"]
    key = grid_key(s, chunks, blas, prev)
    path = os.path.join(folder, f"grid_{s.n_cols}_{key}.npz")
    if os.path.exists(path):
        return load_grid(path)
    g = build_nodes(s, log=log, collar_start_from=collar_start_from, chunks=chunks)
    g.info["start"] = "cold" if g0 is None else f"w{g0.N}-{prev}"
    g.info["chunks"] = int(chunks)
    g.info["blas_threads"] = blas
    g.info["key"] = key
    save_grid(g, path)
    return g


# ---- sampling the map at fractional indices ---------------------------------------------------------------------

def _cr_weights(t):
    t2, t3 = t * t, t * t * t
    return np.stack([-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1, -1.5 * t3 + 2 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2], -1)


def sample_block(B, x, y, periodic=True):
    """Catmull-Rom (cubic, interpolating) in index space of a (rows, N, 3) block periodic in x (or linearly
    extended, periodic=False), linearly extended in y; x, y broadcastable arrays; returns unit vectors."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    if not periodic:
        return _sample_np(B, x, y)
    ny, nx, _ = B.shape
    i0 = np.floor(x).astype(np.int64)
    j0 = np.floor(y).astype(np.int64)
    j0 = np.clip(j0, 0, ny - 2)
    tx = x - i0
    ty = y - j0
    wx = _cr_weights(tx)
    wy = _cr_weights(ty)
    out = np.zeros(x.shape + (3,))
    for a in range(4):
        jj = j0 - 1 + a
        # clamped ends: reflect linearly (2 B[0] - B[1]) so the cubic stays accurate at the block's edges
        for b in range(4):
            ii = (i0 - 1 + b) % nx
            jc = np.clip(jj, 0, ny - 1)
            v = B[jc, ii]
            lo, hi = jj < 0, jj > ny - 1
            if lo.any():
                v = np.where(lo[..., None], 2 * B[0, ii] - B[np.minimum(1, ny - 1), ii], v)
            if hi.any():
                v = np.where(hi[..., None], 2 * B[-1, ii] - B[max(ny - 2, 0), ii], v)
            out += (wy[..., a] * wx[..., b])[..., None] * v
    return unit(out)


def bilinear_block(Xb, x, y, periodic):
    """Bilinear interpolation of a (ny, nx, d) block at fractional (x, y) (x periodic or clamped): the warm start
    of a finer grid; a strictly convex coarse cell stays a valid fine patch (no overshoot, unlike the cubic)."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    ny, nx = Xb.shape[:2]
    j0 = np.clip(np.floor(y).astype(np.int64), 0, ny - 2)
    ty = (y - j0)[..., None]
    if periodic:
        i0 = np.floor(x).astype(np.int64)
        tx = (x - i0)[..., None]
        i0 %= nx
        i1 = (i0 + 1) % nx
    else:
        i0 = np.clip(np.floor(x).astype(np.int64), 0, nx - 2)
        tx = (x - i0)[..., None]
        i1 = i0 + 1
    return ((1 - ty) * ((1 - tx) * Xb[j0, i0] + tx * Xb[j0, i1]) + ty * ((1 - tx) * Xb[j0 + 1, i0] + tx * Xb[j0 + 1, i1]))


def _sample_np(B, x, y):
    """Catmull-Rom on a block not periodic in x: two linear ghost columns each side, then the periodic routine (the
    wrap is never reached for 0 <= x <= nx - 1)."""
    ny, nx, _ = B.shape
    g = 2
    left = [2 * B[:, :1] - B[:, 1:2]]
    left = [3 * B[:, :1] - 2 * B[:, 1:2]] + left
    right = [2 * B[:, -1:] - B[:, -2:-1], 3 * B[:, -1:] - 2 * B[:, -2:-1]]
    Bp = np.concatenate(left + [B] + right, 1)
    return sample_block(Bp, x + g, y, periodic=True)


def sample(g: Grid, x, y, method="cubic"):
    """The map at fractional column x and row y of the band-and-collar block (Y = 0 the band's south row, J the band
    top, J + K the cap outline): analytic Mercator in the band; above it Catmull-Rom over the collar's nodes
    (method "cubic") or bilinear in the stereographic plane of the cap centre ("linear": no overshoot where the land
    cushion squeezes cells)."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    out = np.empty(x.shape + (3,))
    J = g.J
    inb = y <= J
    if inb.any():
        ytop = merc_y(g.spec.band_top_lat)
        lat = merc_lat(ytop - (J - y[inb]) * np.radians(g.dlam))
        out[inb] = xyz(g.lons[0] + x[inb] * g.dlam, lat)
    if (~inb).any():
        if method == "cubic":
            out[~inb] = sample_block(g.collar, x[~inb], y[~inb] - J)
        else:
            pl = Plane(g.spec.centre_lon, g.spec.centre_lat, 0.0, "stereo")
            out[~inb] = pl.inv(bilinear_block(pl.fwd(g.collar), x[~inb], y[~inb] - J, periodic=True))
    return out


def _tangent_angle(p, q, r):
    """Angle (deg) at p between the arcs p->q and p->r, and the sign of (q-p) x (r-p) . p."""
    u = q - p - ((q - p) * p).sum(-1, keepdims=True) * p
    v = r - p - ((r - p) * p).sum(-1, keepdims=True) * p
    cr = (np.cross(u, v) * p).sum(-1)
    dt = (u * v).sum(-1)
    return np.degrees(np.arctan2(cr, dt))                        # (-180, 180]; > 0 for a CCW convex corner


def quad_measures(P, quads):
    """Per quad: size (km) = sqrt(area), area = half the norm of the diagonals' cross product, size_midline (sqrt
    of the product of the mid-line lengths), aspect, skew (max |angle - 90|), max angle, parallelogram defect
    |a - b + c - d| / mean side, convex (all corners in (0, 180)), mean edge (km)."""
    a, b, c, d = (P[quads[:, k]] for k in range(4))
    arc = lambda x, y: np.arccos(np.clip((x * y).sum(-1), -1, 1)) * R_KM   # noqa: E731
    s = np.stack([arc(a, b), arc(b, c), arc(c, d), arc(d, a)])
    lx, ly = 0.5 * (s[0] + s[2]), 0.5 * (s[1] + s[3])
    A = np.stack([_tangent_angle(a, b, d), _tangent_angle(b, c, a), _tangent_angle(c, d, b), _tangent_angle(d, a, c)])
    pd = np.linalg.norm(a - b + c - d, axis=-1) * R_KM / s.mean(0)
    area = 0.5 * np.linalg.norm(np.cross(c - a, d - b), axis=-1) * R_KM ** 2
    return dict(size=np.sqrt(area), area=area, size_midline=np.sqrt(lx * ly), aspect=np.maximum(lx, ly) / np.minimum(lx, ly),
                skew=np.abs(A - 90).max(0), max_angle=A.max(0), pgram=pd, convex=(A > 0).all(0) & (A < 180).all(0),
                edge=s.mean(0), emin=s.min(0))


def tri_measures(P, tris):
    a, b, c = (P[tris[:, k]] for k in range(3))
    arc = lambda x, y: np.arccos(np.clip((x * y).sum(-1), -1, 1)) * R_KM   # noqa: E731
    s = np.stack([arc(a, b), arc(b, c), arc(c, a)])
    A = np.stack([_tangent_angle(a, b, c), _tangent_angle(b, c, a), _tangent_angle(c, a, b)])
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=-1) * R_KM ** 2
    return dict(min_angle=A.min(0), max_angle=A.max(0), edge=s.mean(0), convex=(A > 0).all(0), area=area,
                size=np.sqrt(4.0 * area / np.sqrt(3.0)))
