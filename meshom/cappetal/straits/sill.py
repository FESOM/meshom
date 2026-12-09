"""The strait-sill depth rule: a strait whose width the mesh resolves but whose sill it gets wrong gets GEBCO's sill on
FESOM3's levels, shallower or deeper, without isolated deep or shallow nodes.

Per strait (WINDOWS: a window holding the strait and no other way between two basins, a source and a sink box in the
two basins), on the kept mesh after the depth smoothing (a depth hook of the pipeline's channel option):
- S: GEBCO's sill between the source and the sink (15" pixels, every k-th pixel in big windows: at most MAX_PIXELS
  per window; the deepest d with a 4-connected path of pixels >= d), and where it sits (the pixels where the source
  side, grown through the pixels >= S, first meets the sink side's pixels >= S + 1 m).
- Deepen: the cheapest path of edge-connected wet elements in the window from the (padded) source box to the sink
  box, an element costing max(0, S - its shallowest node) plus a little per element; every node of the path's
  elements shallower than S goes to S (a continuous strip, only where the mesh is shallower than the sill). Each end of
  the path is closed by a 2 x 2 block of elements (the end element, its path neighbour and the deepest pair beside
  them): FESOM3 drops an element with fewer than two edge neighbours at its level to the level above, again and again,
  so a one-element strip ending in shallower water would be peeled away from its ends.
- Crest: the wet nodes within 1.5 cells of the sill point along the strait's axis (east-west: the longitude distance;
  north-south: the latitude distance; on the band's lattice three or four node lines across the strait), at most the
  strait's width (literature) plus four cells across, joined to the node nearest the sill point through such nodes
  (coast to coast, no other water), are capped at S. The elements between them then lie at or above S's level surface
  in FESOM3's rule (an element's level from its nodes' mean, a node's the deepest of its elements', an element's bottom
  the shallowest of its nodes'), so no path passes deeper; the deepened path passes at S: the mesh's sill is GEBCO's
  on the levels. Geometric, so it works in every zone of the mesh and on moved nodes.
"""
import numpy as np

from meshom.cappetal.straits import gebco as G

R_KM = 6371.0
PAD = 0.13                       # the mesh's source / sink boxes: GEBCO's grown by about half a band cell (deg)
MAX_PIXELS = 4e5                 # GEBCO pixels per window at most (every k-th pixel beyond: wide straits)


def _w(box, src, snk, axis, width_km, ref):
    return dict(box=box, src=src, snk=snk, dir=axis, width_km=width_km, ref=ref)


# per strait: window (west, east, south, north), source and sink boxes, the across lines ("ew": the strait's axis near
# east-west, lines = meridians; "ns": near north-south, lines = parallels), the narrowest width (km, literature)
WINDOWS = {
    "Lombok": _w((115.0, 116.6, -9.3, -8.0), (115.4, 116.0, -8.15, -8.03), (115.5, 116.0, -9.2, -9.05), "ns", 20,
                 "Sprintall et al. 2009"),
    "Mona": _w((-69.0, -66.8, 17.3, 19.3), (-68.5, -67.5, 17.35, 17.7), (-68.5, -67.5, 18.9, 19.25), "ns", 120,
               "Johns et al. 2002"),
    "Windward": _w((-75.5, -72.5, 19.0, 21.0), (-75.0, -74.0, 19.1, 19.5), (-74.3, -73.6, 20.6, 20.9), "ns", 85,
                   "Johns et al. 2002"),
    "Florida": _w((-84.0, -78.5, 22.5, 27.8), (-83.8, -83.0, 23.5, 24.3), (-80.0, -79.3, 27.4, 27.7), "ns", 80,
                  "Meinen et al. 2010"),
    "Otranto": _w((17.5, 20.5, 39.0, 41.5), (18.0, 18.8, 41.0, 41.4), (18.0, 19.0, 39.1, 39.5), "ns", 72,
                  "estimate"),
    # the sink in the deep Flores Sea: the Dewakang sill
    "Makassar (Labani)": _w((116.5, 121.0, -7.6, 1.5), (118.5, 119.5, 1.0, 1.4), (119.5, 120.5, -7.5, -7.0), "ns", 45,
                            "Gordon et al. 2008"),
    "Mindoro": _w((119.3, 121.6, 11.0, 13.8), (119.5, 120.2, 13.2, 13.7), (120.5, 121.4, 11.1, 11.5), "ns", 75,
                  "Gordon et al. 2011"),
    "Bonifacio": _w((8.6, 9.9, 40.9, 41.7), (8.6, 8.9, 41.1, 41.4), (9.55, 9.85, 41.15, 41.4), "ew", 11, "estimate"),
    "Belle Isle": _w((-58.0, -55.0, 50.8, 52.3), (-57.9, -57.4, 50.85, 51.1), (-55.3, -55.05, 51.6, 51.9), "ns", 15,
                     "Petrie et al. 1988"),
    # the source in the deep Red Sea: the sill at Hanish
    "Bab el Mandeb": _w((42.0, 44.2, 11.8, 14.8), (42.1, 42.5, 14.5, 14.75), (43.6, 44.1, 11.9, 12.2), "ns", 18,
                        "Sofianos et al. 2002"),
    "Hormuz": _w((55.0, 57.5, 25.3, 27.3), (55.1, 55.5, 25.9, 26.3), (57.0, 57.4, 25.4, 25.8), "ew", 39,
                 "Johns et al. 2003"),
}


def gebco_sill_at(g, src, snk):
    """(S m, (lon, lat) of the sill) on GEBCO pixels g (gebco.Gebco) between the boxes src and snk."""
    from scipy import ndimage
    LO, LA = np.meshgrid(g.lon, g.lat)
    inb = lambda b: (LO >= b[0]) & (LO <= b[1]) & (LA >= b[2]) & (LA <= b[3]) & (g.D > 0)  # noqa: E731
    a, b = inb(src), inb(snk)
    S = float(G.gebco_sill(g.D, a, b))
    lab, _ = ndimage.label(g.D >= S)
    keep = np.intersect1d(np.unique(lab[a & (lab > 0)]), np.unique(lab[b & (lab > 0)]))
    comp = np.isin(lab, keep)
    hi, _ = ndimage.label(g.D >= S + 1.0)
    side = lambda m: np.isin(hi, np.unique(hi[m & (hi > 0)])) & (hi > 0)  # noqa: E731
    src_hi, snk_hi = side(a), side(b)
    front = src_hi | (a & comp)
    st = ndimage.generate_binary_structure(2, 1)
    for _ in range(20000):
        touch = ndimage.binary_dilation(snk_hi, st) & front
        if touch.any():
            break
        new = ndimage.binary_dilation(front, st) & comp
        if (new == front).all():
            break
        front = new
    k = touch if touch.any() else front
    return S, (float(LO[k].mean()), float(LA[k].mean()))


def prepare(names, gebco_path, log=print):
    """Per strait (WINDOWS keys): S and the sill point on GEBCO, the window, boxes and the width."""
    out = []
    for n in names:
        s = WINDOWS[n]
        g = G.Gebco(s["box"], gebco_path, max_pixels=MAX_PIXELS)
        S, at = gebco_sill_at(g, s["src"], s["snk"])
        out.append(dict(name=n, dir=s["dir"], box=s["box"], src=s["src"], snk=s["snk"], S=S, at=at,
                        width_km=float(s["width_km"])))
        log(f"sill {n}: GEBCO {S:.0f} m at ({at[0]:.3f}, {at[1]:.3f})")
    return out


def _cheapest(E, bot_min, S, src_e, snk_e):
    """Elements of the cheapest edge-connected path from src_e to snk_e (cost max(0, S - bot_min) + 1e-3 each)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    n = len(E)
    pr = G.element_pairs(E)
    w = np.maximum(0.0, S - bot_min) + 1e-3
    # node-weighted graph -> edge weights: entering an element costs its weight; a super source joins src_e
    a = np.r_[pr[:, 0], pr[:, 1], np.full(len(src_e), n)]
    b = np.r_[pr[:, 1], pr[:, 0], src_e]
    Gr = coo_matrix((w[b], (a, b)), shape=(n + 1, n + 1)).tocsr()
    dist, pred = dijkstra(Gr, indices=n, return_predecessors=True)
    t = snk_e[np.argmin(dist[snk_e])]
    if not np.isfinite(dist[t]):
        return np.zeros(0, np.int64)
    path = []
    while t != n and t >= 0:
        path.append(t)
        t = pred[t]
    return np.array(path[::-1], np.int64)


def _end_blocks(Ew, path, depth_min):
    """Two elements beside each end of the path that close it into a 2 x 2 block (local element ids)."""
    if len(path) < 2:
        return np.zeros(0, np.int64)
    pr = G.element_pairs(Ew)
    nb = {}
    for a, b in pr:
        nb.setdefault(int(a), set()).add(int(b))
        nb.setdefault(int(b), set()).add(int(a))
    on = set(path.tolist())
    add = []
    for A, B in ((int(path[-1]), int(path[-2])), (int(path[0]), int(path[1]))):
        best, bv = None, -np.inf
        for C in nb.get(A, ()):
            if C == B or C in on or not (set(Ew[C]) & set(Ew[B])):
                continue
            for D in nb.get(B, set()) & nb.get(C, set()):
                if D == A or D in on:
                    continue
                v = min(depth_min[C], depth_min[D])
                if v > bv:
                    best, bv = (C, D), v
        if best is not None:
            add += list(best)
    return np.array(add, np.int64)


def hook(preps):
    """The depth hook callable(mesh, depth, src_node, floor) -> (depth, record) of the module docstring."""
    def h(mesh, depth, src_node, floor):
        d = depth.copy()
        T = mesh.n_tris
        E = np.r_[np.c_[mesh.tris, mesh.tris[:, :1]] if T else np.zeros((0, 4), np.int64), mesh.quads]
        P = mesh.points / np.linalg.norm(mesh.points, axis=1, keepdims=True)
        lon = np.degrees(np.arctan2(P[:, 1], P[:, 0]))
        lat = np.degrees(np.arcsin(np.clip(P[:, 2], -1, 1)))
        clo, cla = lon[E].mean(1), lat[E].mean(1)
        inb = lambda x, y, b: (x >= b[0]) & (x <= b[1]) & (y >= b[2]) & (y <= b[3])  # noqa: E731
        rec = {}
        for p in preps:
            S = max(p["S"], floor)
            win = np.flatnonzero(inb(clo, cla, p["box"]))
            Ew = E[win]
            pad = lambda b: (b[0] - PAD, b[1] + PAD, b[2] - PAD, b[3] + PAD)  # noqa: E731
            se = np.flatnonzero(inb(clo[win], cla[win], pad(p["src"])))
            ke = np.flatnonzero(inb(clo[win], cla[win], pad(p["snk"])))
            path = _cheapest(Ew, d[Ew].min(1), S, se, ke) if len(se) and len(ke) else np.zeros(0, np.int64)
            blk = _end_blocks(Ew, path, d[Ew].min(1))
            pn = np.unique(Ew[np.r_[path, blk]])
            low = pn[d[pn] < S]
            d[low] = S
            # the crest: the wet nodes within 1.5 cells of the sill point along the axis, joined to it
            wn = np.unique(Ew)
            ky = np.radians(1.0) * R_KM
            dx = (lon[wn] - p["at"][0]) * ky * np.cos(np.radians(p["at"][1]))
            dy = (lat[wn] - p["at"][1]) * ky
            ed = np.r_[Ew[:, [0, 1]], Ew[:, [1, 2]], Ew[:, [2, 3]], Ew[:, [3, 0]]]
            ed = ed[ed[:, 0] != ed[:, 1]]
            cell = float(np.median(np.linalg.norm(P[ed[:, 0]] - P[ed[:, 1]], axis=1))) * R_KM
            xa, xc = (dx, dy) if p["dir"] == "ew" else (dy, dx)
            inc = (np.abs(xa) <= 1.5 * cell) & (np.abs(xc) <= p["width_km"] + 4 * cell)
            cn = wn[inc]
            capped = []
            lines = 0
            if len(cn):
                from scipy.sparse import coo_matrix
                from scipy.sparse.csgraph import connected_components
                loc = np.full(mesh.n_nodes, -1, np.int64)
                loc[cn] = np.arange(len(cn))
                ee = ed[(loc[ed[:, 0]] >= 0) & (loc[ed[:, 1]] >= 0)]
                g = coo_matrix((np.ones(len(ee)), (loc[ee[:, 0]], loc[ee[:, 1]])), shape=(len(cn), len(cn)))
                _, lab = connected_components(g, directed=False)
                o = int(np.argmin(dx[inc] ** 2 + dy[inc] ** 2))
                kk = cn[lab == lab[o]]
                capped = kk[d[kk] > S].tolist()
                d[kk] = np.minimum(d[kk], S)
                lines = int(len(kk))
            rec[p["name"]] = dict(S=round(S, 1), at=[round(x, 3) for x in p["at"]], path_elements=int(len(path)),
                                  end_block_elements=int(len(blk)),
                                  deepened_nodes=int(len(low)), crest_nodes=lines,
                                  cell_km=round(cell, 2), capped_nodes=len(capped),
                                  path_shallowest_before=float(depth[pn].min()) if len(pn) else None)
        return np.maximum(d, floor), rec
    return h


def readme_text(preps):
    names = ", ".join(f"{p['name']} {p['S']:.0f} m" for p in preps)
    return (f"- Strait sills: GEBCO's sill on FESOM3's levels in {names}: the cheapest path of wet elements between "
            f"the strait's two basins deepened to the sill where the mesh is shallower (each end closed by a 2 x 2 "
            f"block), and the wet nodes within 1.5 cells of the sill along the strait's axis, coast to coast, capped "
            f"at it; applied after the depth smoothing.\n")
