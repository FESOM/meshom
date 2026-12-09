"""The band of a cap-and-petals lattice and its two densities: a coarse band (every third column and row of the fine
lattice) in the south, the fine band, collar and cap in the north, joined by the ladder of meshom.orca.ladder (rows,
topology, relax: map-independent, used as they are) in fine index space.

two_density: a ring-join grid (pole-centred cap), the ladder a full periodic strip between the coarse row R_c (fine
row Y0 = 3 R_c + b_j, rows counted from the band top down, b_j = J_f - 3 J_c) and the fine row R_f = Y1, mapped by
cap.sample. basin_mesh: a basin-join grid (shifted cap), one ladder strip per conforming arc, cut out of the periodic
strip; between the arcs (land) the coarse band reaches up to just below row 0 and row 0 has no band under it: those
gaps stay holes on land.
"""
import numpy as np

from meshom.cappetal import cap as cp


THETA_DEG = 18.0            # as meshom.orca.ladder.THETA_DEG: an arm's tilt on its first row


def block_nodes(g, Y, X):
    """Nodes (len(Y), len(X), 3) of the band-and-collar block at integer rows Y and columns X (mod N)."""
    Y = np.asarray(Y, np.int64)
    X = np.asarray(X, np.int64) % g.N
    out = np.empty((len(Y), len(X), 3))
    J = g.J
    b = Y <= J
    if b.any():
        out[b] = cp.xyz(g.lons[X][None, :], g.band_lat[Y[b]][:, None])
    if (~b).any():
        out[~b] = g.collar[Y[~b] - J][:, X]
    return out


def b_j(gf, k=3):
    J_c = int(np.floor((cp.merc_y(gf.spec.band_top_lat) - cp.merc_y(gf.spec.south_lat))
                       / np.radians(360.0 / (gf.N // k)) + 1e-9))
    return gf.J - k * J_c, J_c


def row_lat(gf, Y):
    """Latitude range (min, max) of fine block row Y."""
    _, la = cp.lonlat(block_nodes(gf, [Y], np.arange(gf.N))[0])
    return float(la.min()), float(la.max())


def rows_for_lats(gf, lat_lo, lat_hi, k=3):
    """(R_c, R_f, Y0, Y1): Y0 the last coarse-aligned row wholly south of lat_lo, Y1 the first fine row wholly north
    of lat_hi (the band's rows are latitude circles)."""
    bj, _ = b_j(gf, k)
    lat = gf.band_lat
    Y0 = int(np.flatnonzero(lat <= lat_lo)[-1])
    Y0 -= (Y0 - bj) % k
    Y1 = int(np.flatnonzero(lat >= lat_hi)[0]) if lat[-1] >= lat_hi else gf.J
    return (Y0 - bj) // k, Y1, Y0, Y1


def ladder_strip(gf, nc, Y0, Y1, k=3, theta_deg=THETA_DEG, relax_w=None, method="cubic"):
    """The ladder between fine rows Y0 (coarse-aligned) and Y1: LadderTopo (relaxed) and its nodes on the sphere."""
    from meshom.orca import ladder as L
    from dataclasses import replace as dreplace
    nf = gf.N
    yr = L.rows(float(Y0), float(Y1), k)
    tan_t = np.tan(np.radians(theta_deg))

    def metric(xv, kk):
        """sy / sx at fine column xv between rows kk and kk + 1 (lengths per fine row and per fine column)."""
        p = cp.sample(gf, np.array([xv, xv + 1.0, xv]) % nf, np.array([yr[kk], yr[kk], yr[kk + 1]]), method)
        sx = np.linalg.norm(p[1] - p[0])
        sy = np.linalg.norm(p[2] - p[0]) / (yr[kk + 1] - yr[kk])
        return sy / sx

    def opening(cc, ev, h):
        xv = k * cc + (0.0 if ev == 1 else 0.5)
        kk = int(np.argmin(np.abs(np.diff(yr) - h)))
        return h * metric(xv, kk) * tan_t

    t = L.topology(nc, yr, 0, opening, k)
    q_nom = L.index_quality(t)
    rw = L.RELAX if relax_w is None else relax_w
    if rw:
        t = dreplace(t, x=L.relax(t, *rw))
    pts = cp.sample(gf, t.x % nf, t.y, method)
    return t, pts, q_nom


def _quads_rows(ids):
    """Quads between consecutive rows of an id block (rows, n) periodic in x, CCW (x east, y north)."""
    a = ids[:-1]
    b = np.roll(ids[:-1], -1, 1)
    c = np.roll(ids[1:], -1, 1)
    d = ids[1:]
    return np.stack([a, b, c, d], -1).reshape(-1, 4)


def two_density(gf, ladder_rows, k=3, theta_deg=THETA_DEG, method="cubic"):
    """(Mesh, zones per element (triangles first), info) of a ring-join grid gf: the coarse band (every k-th column
    and row) below the ladder, the ladder, the fine band, collar and cap above it. ladder_rows = (R_c, R_f): the
    coarse row (coarse block index) and the fine row (fine block index)."""
    from meshom.mesh import Mesh

    nf = gf.N
    nc = nf // k
    bj, _ = b_j(gf, k)
    R_c, R_f = ladder_rows
    Y0 = k * R_c + bj
    Y1 = R_f
    J, K = gf.J, gf.K
    Ytop = J + K
    # coarse block: fine rows bj, bj + k, ..., Y0; columns 0, k, ...
    Yc = np.arange(bj, Y0 + 1, k)
    Pc = block_nodes(gf, Yc, k * np.arange(nc))
    idc = np.arange(Pc.shape[0] * nc).reshape(-1, nc)
    pts = [Pc.reshape(-1, 3)]
    nid = idc.size
    # fine block: rows Y1 .. Ytop (Ytop = the cap outline), then the cap's inner nodes
    Yf = np.arange(Y1, Ytop + 1)
    Pf = block_nodes(gf, Yf, np.arange(nf))
    idf = nid + np.arange(Pf.shape[0] * nf).reshape(-1, nf)
    pts.append(Pf.reshape(-1, 3))
    nid += idf.size
    Mx, My = gf.cap.shape[1] - 1, gf.cap.shape[0] - 1
    cap_ids = np.full((My + 1, Mx + 1), -1, np.int64)
    oi = cp.outline_index(Mx, My)
    cap_ids[oi[:, 0], oi[:, 1]] = idf[-1]
    inner = cap_ids < 0
    cap_ids[inner] = nid + np.arange(inner.sum())
    pts.append(gf.cap[inner])
    nid += int(inner.sum())
    quads = [_quads_rows(idc), _quads_rows(idf)]
    zq = [np.where(Yc[1:] <= J, 0, 2).repeat(nc), np.where(Yf[1:] <= J, 0, 2).repeat(nf)]
    jy, ix = np.meshgrid(np.arange(My), np.arange(Mx), indexing="ij")
    quads.append(np.stack([cap_ids[jy, ix], cap_ids[jy, ix + 1], cap_ids[jy + 1, ix + 1], cap_ids[jy + 1, ix]], -1).reshape(-1, 4))
    zq.append(np.full(Mx * My, 3))
    info = dict(k=k, nc=nc, nf=nf, b_j=int(bj), R_c=int(R_c), R_f=int(Y1), Y0=int(Y0), Y1=int(Y1), seam="ladder", sample=method,
                lat_Y0=row_lat(gf, Y0), lat_Y1=row_lat(gf, Y1))
    t, Pl, q_nom = ladder_strip(gf, nc, Y0, Y1, k, theta_deg, method=method)
    n = len(t.y_rows) - 1
    lid = np.empty(len(t.x), np.int64)
    r0 = t.row == 0
    rn = t.row == n
    mid = ~(r0 | rn)
    lid[r0] = idc[-1][np.round(t.x[r0] / k).astype(np.int64) % nc]
    lid[rn] = idf[0][np.round(t.x[rn]).astype(np.int64) % nf]
    lid[mid] = nid + np.arange(mid.sum())
    pts.append(Pl[mid])
    nid += int(mid.sum())
    quads.append(lid[t.quads])
    zq.append(np.full(len(t.quads), 1))
    tris = lid[t.tris]
    split = lid[t.split_nodes]
    from meshom.orca import ladder as L
    qi = L.index_quality(t)
    info.update(rows=int(n), ladder=t.info, index_quality={a: round(v, 3) for a, v in qi.items() if isinstance(v, float)},
                index_quality_nominal={a: round(v, 3) for a, v in q_nom.items() if isinstance(v, float)})
    P = np.concatenate(pts)
    Q = np.concatenate(quads).astype(np.int64)
    zones = np.r_[np.full(len(tris), 1), np.concatenate(zq)].astype(np.int8)
    mesh = Mesh(P, np.asarray(tris, np.int64), Q, np.zeros(len(P), np.int8))
    info["split_nodes"] = split
    return mesh, zones, info


GAP_MARGIN_DEG = 0.15       # a gap's coarse band ends this far (at least) below row 0


def band_xyz(g, x, y):
    """The band's map of a basin grid at fractional fine column x and lattice row y (0 = the south row, g.J = the
    lattice top): lon = lon0 + x 360 / N, Mercator rows counted from the lattice top."""
    d = np.radians(360.0 / g.N)
    lat = cp.merc_lat(cp.merc_y(g.spec.lattice_top_lat) - (g.J - np.asarray(y, float)) * d)
    return cp.xyz(g.spec.lon0 + np.asarray(x, float) * 360.0 / g.N, lat)


def ladder_clip(nc, Y0, Y1, c_a, c_b, k=3):
    """The ladder (meshom.orca.ladder: rows, topology, relax; first-row opening h tan THETA_DEG, the band being
    conformal) between the coarse-aligned fine row Y0 and the fine row Y1 over the coarse columns c_a .. c_b
    (unwrapped, c_b > c_a): the periodic strip, relaxed, cut along the middle path of line c_a (L, A+, B-: fine column
    3 c_a at both edge rows) and of line c_b; kept: everything between. Line c_a keeps its event-2 triangle, line c_b
    its event-1 triangle. Returns dict(x, y, row, quads, tris, n, info): local node ids, x unwrapped fine columns."""
    from dataclasses import replace as dreplace
    from meshom.orca import ladder as L
    yr = L.rows(float(Y0), float(Y1), k)
    t = L.topology(nc, yr, 0, None, k)
    q_nom = L.index_quality(t)
    t = dreplace(t, x=L.relax(t, *L.RELAX))
    n = len(t.y_rows) - 1
    line = np.full(len(t.x), -1, np.int64)
    r0 = t.row_lists[0]
    line[r0] = np.round(t.x[r0] / k).astype(np.int64) % nc
    for kk in range(1, n + 1):
        ids = t.row_lists[kk]
        line[ids] = line[t.parent[ids]]
    arm = np.zeros(len(t.x), np.int64)
    cnt = np.zeros(len(t.x), np.int64)
    for kk in range(n + 1):
        ids = t.row_lists[kk]
        ln = line[ids]
        st = np.r_[0, np.flatnonzero(np.diff(ln) != 0) + 1]
        sz = np.diff(np.r_[st, len(ids)])
        grp = np.repeat(np.arange(len(st)), sz)
        arm[ids] = np.arange(len(ids)) - st[grp]
        cnt[ids] = sz[grp]
    span = c_b - c_a
    cu = (line - c_a) % nc
    key = cu * 4 + arm

    def mid_arm(c):                                              # per row: the middle arm of line c
        out = np.zeros(n + 1, np.int64)
        sel = np.flatnonzero(line == c % nc)
        np.maximum.at(out, t.row[sel], np.minimum(1, cnt[sel] - 1))
        return out

    ma, mb = mid_arm(c_a), mid_arm(c_b)
    qa, qb = t.quads[:, 0], t.quads[:, 1]
    rq = t.row[qa]
    keep_q = (key[qa] >= ma[rq]) & (key[qb] <= span * 4 + mb[rq]) & (key[qb] > key[qa])
    ap = t.tris[:, 0]
    ev1 = cnt[ap] == 1
    keep_t = np.where(ev1, (cu[ap] > 0) & (cu[ap] <= span), cu[ap] < span)
    Q, T = t.quads[keep_q], t.tris[keep_t]
    used = np.unique(np.r_[Q.ravel(), T.ravel()])
    loc = np.full(len(t.x), -1, np.int64)
    loc[used] = np.arange(len(used))
    x = t.x[used].copy()
    xr = x - k * c_a
    x = k * c_a + xr - k * nc * np.floor((xr + k) / (k * nc))     # unwrapped from 3 c_a (arms reach 3 c - 1)
    row = t.row[used]
    nb0, nbn = int((row == 0).sum()), int((row == n).sum())
    if nb0 != span + 1 or nbn != k * span + 1:
        raise ValueError(f"ladder_clip: edge rows {nb0} / {nbn}, expected {span + 1} / {k * span + 1}")
    info = dict(t.info, rows=int(n), quads=int(len(Q)), tris=int(len(T)), c_a=int(c_a), c_b=int(c_b),
                index_quality_nominal={a: round(v, 3) for a, v in q_nom.items() if isinstance(v, float)})
    return dict(x=x, y=t.y[used], row=row, quads=loc[Q], tris=loc[T], n=int(n), info=info)


def basin_ctop(gf, k, nc, bj, lat_c):
    """(nc,) the coarse band's top row (coarse index) per coarse cell column on the gaps: the highest coarse row at
    least GAP_MARGIN_DEG below row 0's curve over the column."""
    s = gf.spec
    f = cp.row0_lat_fn(s.row0_knots)
    lon = s.lon0 + (np.arange(nc)[:, None] + np.linspace(0, 1, 7)[None, :]) * 360.0 / nc
    lim = f(lon).min(1) - GAP_MARGIN_DEG
    return np.searchsorted(lat_c, lim, side="right") - 1


def basin_mesh(gf, k=3, ladder_lats=None, log=None):
    """(Mesh, zones per element (triangles first), info; info["_lines"]: per node the logical grid lines for drawing
    (fine row, fine column (the collar continues the fine rows, its columns = row-0 nodes), cap jy, cap ix, coarse row,
    coarse column, -1 where none)) of a basin grid gf (join="basin"). k = 3: the coarse
    band (gf.N / 3 columns, every third lattice row) up to each arc's ladder, the ladder (ladder_lats: {arc's lon_a:
    (lat_lo, lat_hi)}: its coarse-aligned bottom row last below lat_lo, its top row first above lat_hi), the fine band up to
    row 0, collar and cap. k = 1: one density, the band up to row 0 on the arcs (no ladder). On the gaps the band ends
    GAP_MARGIN_DEG below row 0 (holes on land); the coarse columns next to a ladder's end end at the ladder's bottom
    row (after the relaxation the cut path bulges up to about 1.1 fine columns into their 3-column notch)."""
    from meshom.mesh import Mesh
    s = gf.spec
    if gf.info.get("join") != "basin":
        raise ValueError("basin_mesh: not a basin grid")
    nf, J, K = gf.N, gf.J, gf.K
    nc = nf // k
    J_c = int(np.floor((cp.merc_y(s.lattice_top_lat) - cp.merc_y(s.south_lat)) / np.radians(360.0 / nc) + 1e-9))
    bj = J - k * J_c
    lat_c = gf.band_lat[bj::k]
    assert len(lat_c) == J_c + 1
    arcs = gf.info["row0"]["arcs"]
    pts, labs, nid = [], [], 0

    def add(P, **lab):                       # lab: logical lines for drawing (6 columns, see the docstring)
        nonlocal nid
        P = np.asarray(P, float).reshape(-1, 3)
        pts.append(P)
        L = np.full((len(P), 6), -1, np.int64)
        for c, v in lab.items():
            L[:, "fy fx cy cx ky kx".split().index(c)] = np.broadcast_to(np.ravel(v), len(P))
        labs.append(L)
        ids = nid + np.arange(len(P))
        nid += len(P)
        return ids

    ring = add(gf.collar[0], fy=J + 1, fx=np.arange(nf))
    ctop = basin_ctop(gf, k, nc, bj, lat_c)
    A = []
    for ia, a in enumerate(arcs):
        j0, n, R0 = int(a["col"]), int(a["n"]), J - int(a["m_top"])
        if j0 % k or (n - 1) % k:
            raise ValueError(f"basin_mesh: arc {ia} is not coarse-aligned")
        if abs(gf.band_lat[R0] - a["lat"]) > 1e-7:
            raise ValueError(f"basin_mesh: arc {ia} row {R0} at {gf.band_lat[R0]} != {a['lat']}")
        c_a = j0 // k
        c_b = c_a + (n - 1) // k
        rec = dict(arc=ia, j0=j0, n=n, R0=int(R0), c_a=int(c_a), c_b=int(c_b), lat=a["lat"], idx=int(a["idx"]))
        if k > 1:
            lo, hi = ladder_lats[a["lon_a"]]
            Y0 = int(np.flatnonzero(gf.band_lat <= lo)[-1])
            Y0 -= (Y0 - bj) % k
            Y1 = int(np.flatnonzero(gf.band_lat >= hi)[0])
            if not Y0 < Y1 <= R0:
                raise ValueError(f"basin_mesh: arc {ia}: ladder rows {Y0} {Y1} vs row 0 {R0}")
            rec.update(Y0=Y0, Y1=Y1, r0c=(Y0 - bj) // k, lat_Y0=float(gf.band_lat[Y0]), lat_Y1=float(gf.band_lat[Y1]))
            ctop[np.arange(c_a, c_b) % nc] = rec["r0c"]
            ctop[(c_a - 1) % nc] = ctop[c_b % nc] = rec["r0c"]
        else:
            ctop[np.arange(c_a, c_b) % nc] = R0
        A.append(rec)
    # coarse band
    rmax = np.maximum(ctop, np.roll(ctop, 1))                   # line c serves cells c - 1 and c
    cid = np.full((J_c + 1, nc), -1, np.int64)
    if k == 1:
        for r in A:
            cc = np.arange(r["c_a"], r["c_b"] + 1) % nc
            cid[r["R0"], cc] = ring[(r["idx"] + np.arange(len(cc))) % nf]
    lonc = s.lon0 + np.arange(nc) * 360.0 / nc
    for c in range(nc):
        rr = np.flatnonzero(cid[:rmax[c] + 1, c] < 0)
        if len(rr):
            cid[rr, c] = add(cp.xyz(np.full(len(rr), lonc[c]), lat_c[rr]), ky=rr, kx=c)
    quads, zq = [], []
    for c in range(nc):
        r = np.arange(ctop[c])
        c1 = (c + 1) % nc
        quads.append(np.stack([cid[r, c], cid[r, c1], cid[r + 1, c1], cid[r + 1, c]], -1))
    qb = np.concatenate(quads)
    assert (qb >= 0).all()
    quads, zq = [qb], [np.zeros(len(qb), np.int8)]
    tris, zt = [], []
    # fine band and ladder per arc
    if k > 1:
        for r in A:
            j0, n, R0, Y1 = r["j0"], r["n"], r["R0"], r["Y1"]
            jj = j0 + np.arange(n)
            fid = np.empty((R0 - Y1 + 1, n), np.int64)
            fid[-1] = ring[(r["idx"] + np.arange(n)) % nf]
            if R0 > Y1:
                Yr = np.arange(Y1, R0)
                YY, JJ = np.meshgrid(Yr, jj % nf, indexing="ij")
                fid[:-1] = add(band_xyz(gf, JJ, YY), fy=YY - R0 + J + 1, fx=JJ).reshape(len(Yr), n)
                a_, b_ = fid[:-1, :-1], fid[:-1, 1:]
                c_, d_ = fid[1:, 1:], fid[1:, :-1]
                qf = np.stack([a_, b_, c_, d_], -1).reshape(-1, 4)
                quads.append(qf)
                zq.append(np.zeros(len(qf), np.int8))
            st = ladder_clip(nc, r["Y0"], Y1, r["c_a"], r["c_b"], k)
            lid = np.empty(len(st["x"]), np.int64)
            b0, bn = st["row"] == 0, st["row"] == st["n"]
            mid = ~(b0 | bn)
            lid[b0] = cid[r["r0c"], np.round(st["x"][b0] / k).astype(np.int64) % nc]
            lid[bn] = fid[0, np.round(st["x"][bn]).astype(np.int64) - j0]
            lid[mid] = add(band_xyz(gf, st["x"][mid] % nf, st["y"][mid]))
            assert (lid >= 0).all()
            quads.append(lid[st["quads"]])
            zq.append(np.ones(len(st["quads"]), np.int8))
            tris.append(lid[st["tris"]])
            zt.append(np.ones(len(st["tris"]), np.int8))
            r["ladder"] = st["info"]
    # collar and cap
    Mx, My = gf.cap.shape[1] - 1, gf.cap.shape[0] - 1
    rid = np.empty((K + 1, nf), np.int64)
    rid[0] = ring
    rr_, ii_ = np.meshgrid(np.arange(1, K + 1), np.arange(nf), indexing="ij")
    rid[1:] = add(gf.collar[1:], fy=J + 1 + rr_, fx=ii_).reshape(K, nf)
    cap_ids = np.full((My + 1, Mx + 1), -1, np.int64)
    oi = cp.outline_index(Mx, My)
    cap_ids[oi[:, 0], oi[:, 1]] = rid[K]
    inner = cap_ids < 0
    jy_, ix_ = np.meshgrid(np.arange(My + 1), np.arange(Mx + 1), indexing="ij")
    cap_ids[inner] = add(gf.cap[inner], cy=jy_[inner], cx=ix_[inner])
    rr, ii = np.meshgrid(np.arange(K), np.arange(nf), indexing="ij")
    i1 = (ii + 1) % nf
    qc = np.stack([rid[rr, ii], rid[rr, i1], rid[rr + 1, i1], rid[rr + 1, ii]], -1).reshape(-1, 4)
    jy, ix = np.meshgrid(np.arange(My), np.arange(Mx), indexing="ij")
    qa = np.stack([cap_ids[jy, ix], cap_ids[jy, ix + 1], cap_ids[jy + 1, ix + 1], cap_ids[jy + 1, ix]], -1).reshape(-1, 4)
    quads += [qc, qa]
    zq += [np.full(len(qc), 2, np.int8), np.full(len(qa), 3, np.int8)]
    P = np.concatenate(pts)
    lines = np.concatenate(labs)
    lines[cap_ids[oi[:, 0], oi[:, 1]], 2] = oi[:, 0]           # the cap's outline = the collar's last row
    lines[cap_ids[oi[:, 0], oi[:, 1]], 3] = oi[:, 1]
    Q = np.concatenate(quads).astype(np.int64)
    Tt = np.concatenate(tris).astype(np.int64) if tris else np.zeros((0, 3), np.int64)
    zones = np.r_[np.concatenate(zt) if zt else np.zeros(0, np.int8), np.concatenate(zq)].astype(np.int8)
    mesh = Mesh(P, Tt, Q, np.zeros(len(P), np.int8))
    info = dict(k=k, nf=nf, nc=nc, b_j=int(bj), J=int(J), K=int(K), arcs=A, gap_margin_deg=GAP_MARGIN_DEG,
                ctop_lat_min_max=[float(lat_c[ctop].min()), float(lat_c[ctop].max())], _lines=lines)
    return mesh, zones, info
