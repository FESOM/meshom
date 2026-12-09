"""Cleaning rules of the cap-and-petals wet mask: named openings and closures, the two-cell passage rule, the tail
trim, the fjord rule with its neck guard, and the one-cell strip rule. Each works on the all-cell mesh (triangles,
then quads) and a wet mask per element."""
import json
from pathlib import Path

import numpy as np

from meshom.cappetal.cells import elem_km2, node_elems, seed_elements
from meshom.cappetal.depth import cell_depth
from meshom.geo import R_EARTH_M, lonlat_to_xyz, xyz_to_lonlat
from meshom.mesh import Mesh, build_topology


def load_openings(openings) -> list:
    """Named openings: None, a list of opening dicts, {"openings": [...]}, or the path of a JSON file holding that dict
    (meshom/data/cappetal/openings_*.json)."""
    if openings is None:
        return []
    if isinstance(openings, (str, Path)):
        openings = json.loads(Path(openings).read_text())
    if isinstance(openings, dict):
        openings = openings["openings"]
    return list(openings)


def opening_spine(mesh: Mesh, path, wet: np.ndarray) -> np.ndarray:
    """The chain of mesh nodes (joined by mesh edges) that follows `path` [[lon, lat], ...], trimmed at both ends to
    the part that is not already open water: the nearest node of every point of the path densified to 500 m,
    consecutive repeats dropped, two nodes that share no edge joined by the shortest edge path through the nodes near
    them (edge weight = length + 2 x the edge midpoint's distance to the path), loops cut; then the leading and
    trailing nodes whose elements are all wet are dropped."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree

    from meshom.straits import densify

    pl = np.asarray(path, dtype=np.float64)
    dense = densify(lonlat_to_xyz(pl[:, 0], pl[:, 1]), 500.0)
    ptree, ntree = cKDTree(dense), cKDTree(mesh.points)
    nn = ntree.query(dense)[1]
    seq = [int(nn[0])]
    for v in nn[1:]:
        if v != seq[-1]:
            seq.append(int(v))
    E = build_topology(mesh).edges
    N = mesh.n_nodes
    A = coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(N, N)).tocsr()
    A = A + A.T
    chain = [seq[0]]
    for b in seq[1:]:
        a = chain[-1]
        if A[a, b]:
            chain.append(b)
            continue
        r = np.linalg.norm(mesh.points[a] - mesh.points[b])
        for f in (2.0, 4.0, 8.0, 16.0):               # nodes near a and b, more until an edge path joins them
            sub = np.array(ntree.query_ball_point(0.5 * (mesh.points[a] + mesh.points[b]), f * r))
            es = E[np.isin(E[:, 0], sub) & np.isin(E[:, 1], sub)]
            loc = {int(v): i for i, v in enumerate(sub)}
            ia, ib = np.vectorize(loc.get)(es[:, 0]), np.vectorize(loc.get)(es[:, 1])
            mid = 0.5 * (mesh.points[es[:, 0]] + mesh.points[es[:, 1]])
            w = np.linalg.norm(mesh.points[es[:, 0]] - mesh.points[es[:, 1]], axis=1) + 2.0 * ptree.query(mid)[0]
            G = coo_matrix((w, (ia, ib)), shape=(len(sub), len(sub))).tocsr()
            dist, pred = dijkstra(G, directed=False, indices=loc[a], return_predecessors=True)
            if np.isfinite(dist[loc[b]]):
                break
        step, j = [], loc[b]
        while j != loc[a]:
            step.append(int(sub[j]))
            j = pred[j]
        chain.extend(step[::-1])
    out, pos = [], {}
    for v in chain:                                    # cut loops: back to the first visit
        if v in pos:
            for u in out[pos[v] + 1:]:
                pos.pop(u)
            out = out[:pos[v] + 1]
        else:
            pos[v] = len(out)
            out.append(v)
    ne = node_elems(mesh)
    inc = np.asarray(ne.sum(axis=1)).ravel()
    winc = ne @ wet.astype(np.int64)
    open_water = (winc == inc)[np.array(out)]
    if open_water.all():
        return np.zeros(0, np.int64)
    i0 = int(np.argmin(open_water))
    i1 = len(out) - int(np.argmin(open_water[::-1]))
    return np.array(out[i0:i1], np.int64)


def opening_cells(mesh: Mesh, op: dict, wet: np.ndarray) -> tuple[np.ndarray, str]:
    """(element mask of the opening's channel on `mesh`, how it was made). With "cell_centres" [[lon, lat], ...]:
    exactly the elements holding those points (seed_elements). Otherwise from "path": the elements within
    cells // 2 element rings of opening_spine's node chain (cells = 2: the elements around the chain's nodes, so
    across the land the channel is 2 cells: a node row of coast, the chain, a node row of coast)."""
    ch = np.zeros(mesh.n_elems, bool)
    if op.get("cell_centres"):
        el = seed_elements(mesh, op["cell_centres"])
        assert (el >= 0).all(), f"opening {op['name']}: cell_centres off the mesh: {np.flatnonzero(el < 0)}"
        ch[el] = True
        return ch, "cell_centres"
    nodes = opening_spine(mesh, op["path"], wet)
    if not len(nodes):
        return ch, "path (already open)"
    ne = node_elems(mesh)
    for _ in range(max(int(op.get("cells", 2)) // 2, 1)):
        ch[np.unique(ne[nodes].indices)] = True
        Tm = mesh.n_tris
        el = np.flatnonzero(ch)
        nodes = np.unique(np.r_[mesh.tris[el[el < Tm]].ravel(), mesh.quads[el[el >= Tm] - Tm].ravel()])
    return ch, "path"


# regions of the one-cell passage report: (name, boxes (lon0, lon1, lat0, lat1)); the first region holding a passage's
# point names it (lon in [-180, 180))
PASSAGE_REGIONS = [
    ("Black Sea and Azov", [(27.0, 42.0, 40.5, 47.5)]),
    ("Mediterranean", [(-6.0, 37.0, 30.0, 46.5)]),
    ("Baltic and Kattegat", [(9.5, 31.0, 53.0, 57.8), (12.5, 31.0, 57.8, 66.5)]),
    ("North Sea, British Isles, Norway", [(-11.0, 12.5, 48.0, 72.0), (12.5, 32.0, 66.5, 72.0)]),
    ("Red Sea and Persian Gulf", [(32.0, 60.0, 12.0, 31.0)]),
    ("Caribbean and Gulf of Mexico", [(-98.0, -60.0, 8.0, 31.0)]),
    ("Hudson Bay and Strait", [(-96.0, -64.0, 50.0, 66.0)]),
    ("Canadian Arctic and Greenland", [(-125.0, -10.0, 60.0, 85.0)]),
    ("Arctic, other (north of 66 N)", [(-180.0, 180.0, 66.0, 90.0)]),
    ("Maritime Continent", [(95.0, 141.0, -11.0, 20.0)]),
    ("Southern Ocean (south of 60 S)", [(-180.0, 180.0, -90.0, -60.0)]),
    ("Atlantic, other", [(-70.0, 20.0, -60.0, 66.0), (-100.0, -70.0, 8.0, 66.0)]),
    ("Indian, other", [(20.0, 147.0, -60.0, 30.0)]),
    ("Pacific, other", [(-180.0, 180.0, -90.0, 90.0)]),
]


SMALL_ISLAND_CELLS = 4    # passage rule: an island of at most this many cells at a neck is small (_shore_bodies)
ISLAND_REACH = 400        # land cells flood-filled from the neck to tell the island (the smaller land body) apart
SHORE_MAX_ROUNDS = 10     # passage rule: rounds until no passage is left
SHORE_FALLBACK_ROUND = 6  # passage rule: from this round on a neck still round a protected small island drowns the
                          # island: no one-cell passage may be left


def _region(lon: float, lat: float) -> str:
    lo = (lon + 180.0) % 360.0 - 180.0
    return next(n for n, boxes in PASSAGE_REGIONS if any(a <= lo <= b and c <= lat <= d for a, b, c, d in boxes))


def _shore_bodies(bodies: list, land_km2: np.ndarray, fallback: bool = False,
                  island_km2: np.ndarray | None = None) -> tuple[str, set, set]:
    """The passage rule's choice for the land bodies at a neck. Returns (action, cells to make water, cells to
    protect):
    - a small island (<= SMALL_ISLAND_CELLS cells) at a neck whose other shore is a larger body: the island stays
      (protected), the passage is widened on the other shore ("protect");
    - both shores small islands: the smaller one becomes water ("both_small"; with island_km2, per cell the area of
      the GSHHS polygon that covers most of it, a body's size is its largest island's real area, not the land inside
      its cells: a large island cut to one cell by the half rule is not drowned for a smaller one; without it, the GSHHS
      land inside the body's cells); one small island and no other body found at the neck: it becomes water ("alone";
      nothing else to widen);
    - bodies larger than SMALL_ISLAND_CELLS only: the smallest (up to ISLAND_REACH) is kept as the island and the
      other shore opened ("big"); with small islands next to them those are protected too;
    - fallback (rounds from SHORE_FALLBACK_ROUND on, where opening the other shore did not close the passage): the
      small islands at the neck become water ("fallback")."""
    small = [b for b in bodies if len(b) <= SMALL_ISLAND_CELLS]
    big = [b for b in bodies if len(b) > SMALL_ISLAND_CELLS]
    if small and not big:
        if len(small) == 1:
            return "alone", set(small[0]), set()
        if island_km2 is not None:
            return "both_small", set(min(small, key=lambda b: (float(island_km2[list(b)].max()),
                                                             float(land_km2[list(b)].sum())))), set()
        return "both_small", set(min(small, key=lambda b: float(land_km2[list(b)].sum()))), set()
    if small and fallback:
        return "fallback", set().union(*small), set()
    keep = set().union(*small) if small else set()
    if len(big) > 1 and min(len(b) for b in big) <= ISLAND_REACH:
        keep |= min(big, key=len)
    return ("protect" if small else "big"), set(), keep


def widen_passages(mesh_all: Mesh, wet: np.ndarray, pinned: np.ndarray | None, cells: int, gebco, shore: dict,
                   frozen: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """The passage rule: every through-passage of the kept sea below `cells` cells across (meshom.passages.
    narrow_passages on the mesh fesom_cleanup keeps, largest sea only; dead ends, one-cell fjords and staircase corners
    with one end are no through-passages and stay) widened by opening land cells, in rounds (detect -> widen -> again,
    until no passage is left, at most SHORE_MAX_ROUNDS):
    - the neck = the cells on the passage's path with all their nodes on the coast, and the edges between two path
      cells with both ends on the coast; neither -> a diagonal pinch: the path cells with >= 2 coast nodes;
    - the candidates: per neck cell its dry edge neighbours (else node neighbours); per neck edge, or per coast-node
      set of a pinch cell, the dry cells at those nodes;
    - the land bodies at the neck are flood-filled (up to ISLAND_REACH cells) and _shore_bodies decides: a small island
      is protected and the passage widened on the other shore, or an island becomes water whole and nothing else is
      opened there;
    - per candidate set the dry cell with the least GSHHS land fraction is opened (ties: the deeper GEBCO cell depth,
      depth.cell_depth), cells of a protected island left out; a neck whose candidates all lie on a protected island
      takes the dry cells round the passage's path cells off the island;
    - an opened cell left with < 2 water edge neighbours (a spur: fesom_ini stops on it) also gets the dry edge
      neighbour that touches other water chosen the same way (up to 4 passes), else it is not opened.
    Opened cells are pinned (no spur or pinch removal). shore: {"land_frac": GSHHS land fraction per element,
    "cell_km2": its area, optional "island_km2": the area of the GSHHS polygon covering most of each element}.
    frozen (default None): land cells never opened (a strait channel's core land, a named closure): left out of every
    candidate set, an island holding one is not drowned (kept as a protected body). Returns (wet, pinned, round of
    opening per element (int8, 0 = not opened), record)."""
    from meshom.orca.mesh import fesom_cleanup
    from meshom.passages import narrow_passages

    lfrac = np.asarray(shore["land_frac"], np.float64)
    lkm2 = lfrac * np.asarray(shore["cell_km2"], np.float64)
    ikm2 = None if shore.get("island_km2") is None else np.asarray(shore["island_km2"], np.float64)
    max_rounds = SHORE_MAX_ROUNDS
    n = mesh_all.n_elems
    T = mesh_all.n_tris
    wet = np.asarray(wet, bool).copy()
    pinned = np.zeros(n, bool) if pinned is None else pinned.copy()
    fz = np.zeros(n, bool) if frozen is None else np.asarray(frozen, bool)
    fz_set = set(np.flatnonzero(fz).tolist())
    pmark = np.zeros(n, np.int8)
    ne = node_elems(mesh_all)
    ip, ix = ne.indptr, ne.indices

    def nodes_of(e):
        return mesh_all.tris[e] if e < T else mesh_all.quads[e - T]

    def around(nodes):
        return np.concatenate([ix[ip[a]:ip[a + 1]] for a in nodes])

    def edge_nbrs(e):
        u, c = np.unique(around(nodes_of(e)), return_counts=True)
        return u[(c >= 2) & (u != e)]

    def flood(seeds, bodies):
        """bodies + the land bodies (edge-connected cells off the kept sea, flood-filled up to ISLAND_REACH cells)
        of the seed cells not in one yet."""
        for c0 in seeds:
            if any(int(c0) in b for b in bodies):
                continue
            body, front = {int(c0)}, [int(c0)]
            while front and len(body) <= ISLAND_REACH:
                nxt = []
                for e in front:
                    for f in edge_nbrs(e):
                        if not kept[f] and int(f) not in body:
                            body.add(int(f))
                            nxt.append(int(f))
                front = nxt
            bodies.append(body)
        return bodies

    dep = np.full(n, np.nan)

    def rule_depth(cells_):
        c = np.unique(np.asarray(cells_, np.int64))
        c = c[np.isnan(dep[c])]
        ct, cq = c[c < T], c[c >= T]
        if len(ct):
            dep[ct] = cell_depth(mesh_all.points, mesh_all.tris[ct], gebco)
        if len(cq):
            dep[cq] = cell_depth(mesh_all.points, mesh_all.quads[cq - T], gebco)

    rounds, opened_info, islands = [], [], []
    left = []
    protected = set()                                  # small islands kept at a neck (all rounds)
    for rnd in range(1, max_rounds + 2):
        mk, kept, _ = fesom_cleanup(mesh_all, wet, keep_seas=False, pinned=pinned)
        src_e = np.flatnonzero(kept)
        src_n = np.unique(np.r_[mesh_all.tris[kept[:T]].ravel(), mesh_all.quads[kept[T:]].ravel()])
        coast = np.zeros(mesh_all.n_nodes, bool)
        coast[src_n[build_topology(mk).boundary_node]] = True
        found = narrow_passages(mk, cells)["passages"]
        if not found or rnd == max_rounds + 1:
            left = [{"region": _region(*p["at"]), "at": p["at"], "kind": p["kind"], "basin_km2": p["basin_km2"]}
                    for p in found]
            break
        units, n_isl = [], 0
        acts, wides, n_stuck = {}, {}, 0                # actions per neck, wider candidates
        cut = np.cumsum([0] + [len(p["path"]) for p in found])
        alo, ala = xyz_to_lonlat(np.concatenate([p["path"] for p in found]))
        ape = seed_elements(mk, np.c_[alo, ala])                     # one lookup for all paths
        for i, p in enumerate(found):
            pe = ape[cut[i]:cut[i + 1]]
            pe = src_e[np.unique(pe[pe >= 0])]
            tight = [int(e) for e in pe if coast[nodes_of(e)].all()]
            cnt = {}
            for e in pe:
                nd = nodes_of(e)
                for a, b in zip(nd, np.roll(nd, -1)):
                    if coast[a] and coast[b]:
                        cnt[(min(a, b), max(a, b))] = cnt.get((min(a, b), max(a, b)), 0) + 1
            tedges = [k for k, c in cnt.items() if c >= 2]
            diag = []
            if not tight and not tedges:                # a diagonal pinch: the dry cells at a path cell's coast nodes
                diag = [nodes_of(e)[coast[nodes_of(e)]] for e in pe if coast[nodes_of(e)].sum() >= 2]
            cand = []
            for e in tight:
                c = edge_nbrs(e)
                c = c[~kept[c] & ~fz[c]]
                if not len(c):
                    c = np.unique(around(nodes_of(e)))
                    c = c[~kept[c] & ~fz[c]]
                cand.append(c)
            for nds in [list(k) for k in tedges] + diag:
                c = np.unique(around(nds))
                cand.append(c[~kept[c] & ~fz[c]])
            cand = [c for c in cand if len(c)]
            excl = set()
            if cand:                                    # land bodies at the neck: _shore_bodies decides
                bodies = flood(np.unique(np.concatenate(cand)), [])
                nds = np.unique(np.concatenate([nodes_of(e) for e in pe])) if len(pe) else np.zeros(0, np.int64)
                wide = np.unique(around(nds)) if len(nds) else np.zeros(0, np.int64)
                wide = wide[~kept[wide] & ~fz[wide]]
                fb = rnd >= SHORE_FALLBACK_ROUND
                action, drown, keep = _shore_bodies(bodies, lkm2, fb, ikm2)
                if action == "alone":                   # the other shore meets the neck at nodes only: look round the path
                    action, drown, keep = _shore_bodies(flood(wide, list(bodies)), lkm2, fb, ikm2)
                if drown and fz_set and drown & fz_set:  # frozen land is never drowned: keep it as protected
                    action, keep, drown = "frozen", set(keep) | set(drown), set()
                acts[action] = acts.get(action, 0) + 1
                if drown:
                    isl = np.array(sorted(drown))
                    wet[isl] = True
                    pinned[isl] = True
                    pmark[isl] = rnd
                    n_isl += 1
                    islands.append({"round": rnd, "at": p["at"], "cells": int(len(isl)), "rule": action,
                                    "gshhs_km2": round(float(lkm2[isl].sum()), 2)})
                    continue
                excl = keep
                protected |= keep
                wides[i] = wide
            units.append((p, cand, excl, wides.get(i, np.zeros(0, np.int64))))
        rule_depth(np.concatenate([c for u in units for c in u[1]] + [u[3] for u in units]
                                  or [np.zeros(0, np.int64)]))

        def best(c):                                    # the cell to open among candidates c
            return int(c[np.lexsort((-dep[c], lfrac[c]))[0]])
        new = set()
        for u in units:
            p, cs, excl = u[:3]
            for c in cs:
                c2 = np.array([x for x in c if int(x) not in excl]) if excl else c
                if not len(c2):                         # the neck's candidates all on a protected island
                    c2 = np.array([x for x in u[3] if int(x) not in protected], np.int64)
                    if not len(c2):
                        n_stuck += 1
                        continue
                new.add(best(c2))
        # a new cell with < 2 water edge neighbours would be a spur (fesom_ini stops; pinned, the clean-up keeps it):
        # also open a dry edge neighbour that touches other water, else leave it closed
        n_join, n_drop = 0, 0
        for _ in range(4):
            spurs = [e for e in new if sum(bool(kept[f]) or int(f) in new for f in edge_nbrs(e)) < 2]
            if not spurs:
                break
            for e in spurs:
                ds = np.array([int(f) for f in edge_nbrs(e) if not kept[f] and int(f) not in new and not fz[f]
                               and any((bool(kept[g]) or int(g) in new) and g != e for g in edge_nbrs(f))
                               and int(f) not in protected], np.int64)
                if len(ds):
                    rule_depth(ds)
                    new.add(best(ds))
                    n_join += 1
        spurs = [e for e in new if sum(bool(kept[f]) or int(f) in new for f in edge_nbrs(e)) < 2]
        while spurs:
            new -= set(spurs)
            n_drop += len(spurs)
            spurs = [e for e in new if sum(bool(kept[f]) or int(f) in new for f in edge_nbrs(e)) < 2]
        new = np.array(sorted(new), dtype=np.int64)
        wet[new] = True
        pinned[new] = True
        pmark[new] = rnd
        opened_info += [(int(e), rnd, float(dep[e])) for e in new]
        rounds.append({"round": rnd, "passages": len(found), "pools": sum(p["kind"] == "pools" for p in found),
                       "island": sum(p["kind"] == "island" for p in found), "cells_opened": int(len(new)),
                       "small_islands_removed": n_isl, "spur_joins": n_join, "spurs_left_closed": n_drop,
                       "by_region": {r: sum(_region(*p["at"]) == r for p in found)
                                     for r in dict.fromkeys(_region(*p["at"]) for p in found)},
                       "shore_actions": acts, "necks_without_candidate": n_stuck})
    op = np.flatnonzero(pmark)
    cent = np.r_[mesh_all.points[mesh_all.tris].mean(1), mesh_all.points[mesh_all.quads].mean(1)][op] if len(op) \
        else np.zeros((0, 3))
    lo, la = xyz_to_lonlat(cent) if len(op) else (np.zeros(0), np.zeros(0))
    km2 = elem_km2(mesh_all, op)
    reg = [_region(float(a), float(b)) for a, b in zip(lo, la)]
    dmap = {e: d for e, _, d in opened_info}
    by_region = []
    for r, _ in PASSAGE_REGIONS:
        m = np.array([x == r for x in reg], bool)
        w1 = rounds[0]["by_region"].get(r, 0) if rounds else 0
        if m.any() or w1 or any(x["region"] == r for x in left):
            by_region.append({"region": r, "passages_round1": w1, "cells_opened": int(m.sum()),
                              "km2": round(float(km2[m].sum()), 1),
                              "left": sum(x["region"] == r for x in left)})
    rec = {"cells": int(cells), "max_rounds": max_rounds, "small_island_cells": SMALL_ISLAND_CELLS,
           "rounds": rounds, "opened_cells": int(len(op)), "opened_km2": round(float(km2.sum()), 1),
           "small_islands": islands, "by_region": by_region, "left": left,
           "opened": [[round(float(a), 4), round(float(b), 4), int(pmark[e]), round(dmap.get(int(e), -1.0), 1)]
                      for a, b, e in zip(lo, la, op)]}
    return wet, pinned, pmark, rec


TRIM_POCKET_CELLS = 6     # tail trim: a thick body of at most this many cells hanging on one-cell necks is a pocket
                          # (the 2 x 2 or 2 x 3 end of a fjord), removed with the neck; larger bodies stay as basins
TRIM_REGIONS = (          # the trim's and fjord rule's report: the first region whose box holds the cell's centre (lon, lat)
    ("Canadian Archipelago", ((-125.0, -60.0, 60.0, 84.0), (-70.0, -60.0, 76.0, 84.0))),
    ("Greenland", ((-75.0, -10.0, 59.0, 84.0),)),
    ("Norway", ((4.0, 32.0, 57.0, 72.0),)),
    ("Arctic / Siberia", ((32.0, 180.0, 60.0, 90.0), (-180.0, -168.0, 60.0, 90.0), (-180.0, 180.0, 84.0, 90.0),
                          (-10.0, 32.0, 72.0, 90.0))),            # the last: Svalbard and the Barents Sea's west
    ("Chile", ((-78.0, -64.0, -57.0, -40.0),)),
    ("elsewhere", ((-180.0, 180.0, -90.0, 90.0),)))


def trim_region(lon: float, lat: float) -> str:
    lo = (lon + 180.0) % 360.0 - 180.0
    return next(n for n, boxes in TRIM_REGIONS if any(a <= lo <= b and c <= lat <= d for a, b, c, d in boxes))


def trim_dead_ends(mesh_all: Mesh, wet: np.ndarray, pinned: np.ndarray | None,
               pocket_cells: int = TRIM_POCKET_CELLS) -> tuple[np.ndarray, np.ndarray]:
    """The wet mask's one-cell dead-end tails removed (fjord and estuary ends and one-cell spurs). A wet cell is
    thick if one of its nodes has only wet cells round it (it lies in a 2 x 2 block of water), thin otherwise (a
    one-cell neck, straight or a staircase). Units: every thin cell, and every thick body (thick cells joined by
    edges); a unit is removable if it holds no pinned cell and is a thin cell or a thick body of at most
    pocket_cells cells. Removable units touching (by an edge) at most one other unit are removed, again and again
    until none is left: a tail is eaten from its end back to the body it hangs on, a pocket at its end with it. A
    cell on a path between two units (a passage, a channel round an island, a neck to a large basin) always touches
    two and stays, so no connection is cut and no basin larger than a pocket is lost. Returns (the new wet mask, the
    removed cells' mask)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    wet = np.asarray(wet, bool)
    n = mesh_all.n_elems
    T = mesh_all.n_tris
    E = np.r_[np.c_[mesh_all.tris, mesh_all.tris[:, :1]] if T else np.zeros((0, 4), np.int64), mesh_all.quads]
    el = np.repeat(np.arange(n), 4)
    nd = E.reshape(-1)
    real = np.ones(E.shape, bool)
    if T:
        real[:T, 3] = False                                     # the padding corner of a triangle
    deg_wet = np.bincount(nd[real.reshape(-1) & wet[el]], minlength=mesh_all.n_nodes)
    deg_all = np.bincount(nd[real.reshape(-1)], minlength=mesh_all.n_nodes)
    interior = deg_wet == deg_all
    thick = wet & np.zeros(n, bool)
    np.logical_or.at(thick, el[real.reshape(-1)], interior[nd[real.reshape(-1)]])
    thick &= wet
    # edges between wet cells
    a = E.reshape(-1)
    b = np.roll(E, -1, axis=1).reshape(-1)
    ok = (a != b) & wet[el]
    key = np.minimum(a[ok], b[ok]).astype(np.int64) * (1 << 32) + np.maximum(a[ok], b[ok])
    e_ok = el[ok]
    o = np.argsort(key, kind="stable")
    k_s, e_s = key[o], e_ok[o]
    same = np.flatnonzero(k_s[1:] == k_s[:-1])
    p, q = e_s[same], e_s[same + 1]
    # units: thick bodies (components of thick cells by edges) and single thin cells
    tt = thick[p] & thick[q]
    g = coo_matrix((np.ones(int(tt.sum())), (p[tt], q[tt])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    unit = np.full(n, -1, np.int64)
    tl = np.unique(lab[thick])
    remap = np.full(int(lab.max()) + 1, -1, np.int64)
    remap[tl] = np.arange(len(tl))
    unit[thick] = remap[lab[thick]]
    thin = np.flatnonzero(wet & ~thick)
    unit[thin] = len(tl) + np.arange(len(thin))
    U = len(tl) + len(thin)
    size = np.bincount(unit[wet], minlength=U)
    pin = np.zeros(U, bool)
    if pinned is not None:
        pin[unit[wet & np.asarray(pinned, bool)]] = True
    removable = ~pin & ((np.arange(U) >= len(tl)) | (size <= pocket_cells))
    up, uq = unit[p], unit[q]
    dif = up != uq
    pairs = np.unique(np.c_[np.minimum(up[dif], uq[dif]), np.maximum(up[dif], uq[dif])], axis=0)
    nbr = [[] for _ in range(U)]
    for x, y in pairs:
        nbr[x].append(y)
        nbr[y].append(x)
    alive = np.ones(U, bool)
    deg = np.array([len(v) for v in nbr])
    stack = [u for u in range(U) if removable[u] and deg[u] <= 1]
    while stack:
        u = stack.pop()
        if not alive[u] or not removable[u] or deg[u] > 1:
            continue
        alive[u] = False
        for v in nbr[u]:
            if alive[v]:
                deg[v] -= 1
                if removable[v] and deg[v] <= 1:
                    stack.append(v)
    gone = wet & ~alive[np.maximum(unit, 0)]
    return wet & ~gone, gone


FJORD_POCKET_CELLS = 30   # fjord rule: a wide body of at most this many cells at a narrow system's end is a pocket (removed
                          # with it); larger wide bodies are gulfs and stay
FJORD_MAX_KM2 = 2000.0    # fjord rule: a removed piece (edge-connected) above this area is put back whole (in the coarse
                          # band 2 cells across is about 50 km: a gulf, an inner sea or an estuary, not a fjord)
NECK_OLD_KM = 20.0          # fjord neck guard: a one-cell neck within this of an older neck's points is not new
NECK_GUARD_ROUNDS = 5       # fjord neck guard: restore-and-rerun rounds at most
NECK_REACH = (1.5, 3.0, 5.0)  # fjord neck guard: the removed cells put back per new neck: those within the first of
                              # these many cell sizes (sqrt km2) of its path that holds any
STRIP_ROUNDS = 10           # strip rule: rounds of the fjord loop at most (the loop's default 6 may be too few:
                            # a closed strip can leave the next one)


def fjord_graph(mesh_all: Mesh) -> dict:
    """The element graph the fjord rule works on: corners (padded triangles), every pair of elements sharing an edge,
    each node's number of elements."""
    T = mesh_all.n_tris
    E = np.r_[np.c_[mesh_all.tris, mesh_all.tris[:, :1]] if T else np.zeros((0, 4), np.int64), mesh_all.quads]
    n = len(E)
    el = np.repeat(np.arange(n), 4)
    real = np.ones(E.shape, bool)
    if T:
        real[:T, 3] = False
    real = real.reshape(-1)
    nd = E.reshape(-1)
    a = E.reshape(-1)
    b = np.roll(E, -1, axis=1).reshape(-1)
    ok = a != b
    key = np.minimum(a[ok], b[ok]).astype(np.int64) * (1 << 32) + np.maximum(a[ok], b[ok])
    e_ok = el[ok]
    o = np.argsort(key, kind="stable")
    k_s, e_s = key[o], e_ok[o]
    same = np.flatnonzero(k_s[1:] == k_s[:-1])
    deg_all = np.bincount(nd[real], minlength=mesh_all.n_nodes)
    return dict(E=E, n=n, el=el, real=real, nd=nd, p=e_s[same], q=e_s[same + 1], deg_all=deg_all,
                n_nodes=mesh_all.n_nodes)


def fjord_width(G: dict, wet: np.ndarray) -> dict:
    """Width classes of the wet cells: core = every node of the cell has only wet cells round it (water at least 3
    cells across); wide = core cells and the wet cells sharing a node with one; narrow = the other wet cells (water at
    most 2 cells across)."""
    el, real, nd = G["el"], G["real"], G["nd"]
    deg_wet = np.bincount(nd[real & wet[el]], minlength=G["n_nodes"])
    interior = deg_wet == G["deg_all"]
    bad = np.zeros(G["n"], bool)
    np.logical_or.at(bad, el[real], ~interior[nd[real]])
    core = wet & ~bad
    cnode = np.zeros(G["n_nodes"], bool)
    cnode[nd[real & core[el]]] = True
    near = np.zeros(G["n"], bool)
    np.logical_or.at(near, el[real], cnode[nd[real]])
    wide = wet & (core | near)
    return dict(core=core, wide=wide, narrow=wet & ~wide)


def _edge_components(n, p, q, mask):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    k = mask[p] & mask[q]
    g = coo_matrix((np.ones(int(k.sum())), (p[k], q[k])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    comp = np.full(n, -1, np.int64)
    u = np.unique(lab[mask])
    rm = np.full(int(lab.max()) + 1, -1, np.int64)
    rm[u] = np.arange(len(u))
    comp[mask] = rm[lab[mask]]
    return comp, len(u)


def fjord_systems(G: dict, wet: np.ndarray, pinned: np.ndarray | None, pocket_cells: int = FJORD_POCKET_CELLS,
                  km2: np.ndarray | None = None, max_km2: float | None = FJORD_MAX_KM2):
    """One pass of the fjord rule: narrow dead-end systems removed. Units: the narrow systems (narrow cells joined
    by edges, loops round islands included) and the wide bodies (wide cells joined by edges; fjord_width). A narrow
    system touches a wide body along one or more mouths, counted twice and the larger count held: its cells next to
    that body grouped by shared nodes, and the wide cells beside it grouped by shared nodes (the two ends of a
    strait one or two cells long touch the same narrow cells, so only the second count sees two). Removable: a
    narrow system with no pinned cell, and a wide body of at most pocket_cells cells with no pinned cell (a basin at
    a fjord's end); removable units with at most one mouth in all are removed, again and again. A narrow system with
    two mouths or more (a passage between two seas, a channel round an island) stays, and so does every wide body
    above the pocket size: no connection is cut, no gulf is lost. Area cap (km2 per cell): a removed piece (removed
    cells joined by edges) of more than max_km2 is put back whole. Returns (the new wet mask, the removed cells, a
    record)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    wet = np.asarray(wet, bool)
    pinned = np.zeros(G["n"], bool) if pinned is None else np.asarray(pinned, bool)
    W = fjord_width(G, wet)
    wide, narrow = W["wide"], W["narrow"]
    p, q = G["p"], G["q"]
    cw, nw = _edge_components(G["n"], p, q, wide)
    cn, nn = _edge_components(G["n"], p, q, narrow)
    unit = np.full(G["n"], -1, np.int64)                  # 0 .. nn-1 narrow systems, nn .. nn+nw-1 wide bodies
    unit[narrow] = cn[narrow]
    unit[wide] = nn + cw[wide]
    U = nn + nw
    size = np.bincount(unit[wet], minlength=U)
    pin = np.zeros(U, bool)
    pin[unit[wet & pinned]] = True
    removable = ~pin & ((np.arange(U) < nn) | (size <= pocket_cells))
    both = wet[p] & wet[q]
    a, b = p[both], q[both]
    m1 = narrow[a] & wide[b]
    m2 = narrow[b] & wide[a]
    na = np.r_[a[m1], b[m2]]                              # the narrow cell
    wc = np.r_[b[m1], a[m2]]                              # the wide cell beside it
    E, real = G["E"], G["real"].reshape(-1, 4)

    def mouth_count(sysid, body, cell):
        """per (system, body): the groups of `cell` (one cell per contact) joined by shared nodes."""
        pairs = np.unique(np.c_[sysid, body, cell], axis=0)
        rows = np.repeat(np.arange(len(pairs)), 4)
        nodes = E[pairs[:, 2]].reshape(-1)
        okn = real[pairs[:, 2]].reshape(-1)
        rows, nodes = rows[okn], nodes[okn]
        key = np.c_[nodes, pairs[rows, 0], pairs[rows, 1]]
        o = np.lexsort((key[:, 2], key[:, 1], key[:, 0]))
        ks, rs = key[o], rows[o]
        same = np.flatnonzero((ks[1:] == ks[:-1]).all(1))
        g = coo_matrix((np.ones(len(same)), (rs[same], rs[same + 1])), shape=(len(pairs), len(pairs)))
        _, mlab = connected_components(g, directed=False)
        cl = np.unique(np.c_[pairs[:, 0], pairs[:, 1], mlab], axis=0)   # one row per mouth
        return np.unique(cl[:, :2], axis=0, return_counts=True)
    mouths = np.zeros((0, 2), np.int64)
    mult = np.zeros(0, np.int64)
    if len(na):                                           # mouths counted twice: the narrow cells at the body grouped
        m_n, k_n = mouth_count(cn[na], cw[wc], na)        # by shared nodes, and the wide cells beside the system
        m_w, k_w = mouth_count(cn[na], cw[wc], wc)        # grouped so (the two ends of a strait one or two cells
        assert np.array_equal(m_n, m_w)                   # long touch the same narrow cells, but different wide
        mouths, mult = m_n, np.maximum(k_n, k_w)          # cells); the larger count holds
    nbr = [dict() for _ in range(U)]
    for (s, w), k in zip(mouths, mult):
        nbr[s][nn + w] = int(k)
        nbr[nn + w][s] = int(k)
    deg = np.array([sum(v.values()) for v in nbr], np.int64)
    alive = np.ones(U, bool)
    stack = [u for u in range(U) if removable[u] and deg[u] <= 1]
    while stack:
        u = stack.pop()
        if not alive[u] or deg[u] > 1:
            continue
        alive[u] = False
        for v, k in nbr[u].items():
            if alive[v]:
                deg[v] -= k
                if removable[v] and deg[v] <= 1:
                    stack.append(v)
    gone = wet & ~alive[np.maximum(unit, 0)]
    kept_big = dict(pieces=0, cells=0, km2=0.0)
    if max_km2 is not None and gone.any():
        cg, ng = _edge_components(G["n"], p, q, gone)
        area = np.bincount(cg[gone], weights=np.asarray(km2)[gone], minlength=ng)
        back = gone & (area[np.maximum(cg, 0)] > max_km2)
        kept_big = dict(pieces=int((area > max_km2).sum()), cells=int(back.sum()),
                        km2=round(float(area[area > max_km2].sum()), 0))
        gone &= ~back
    rec = dict(narrow_cells=int(narrow.sum()), wide_cells=int(wide.sum()), systems=int(nn), bodies=int(nw),
               removed_systems=int((~alive[:nn]).sum()), removed_pockets=int((~alive[nn:]).sum()),
               kept_by_area_cap=kept_big)
    return wet & ~gone, gone, rec


def one_cell_strips(lon: np.ndarray, lat: np.ndarray, E: np.ndarray) -> list:
    """The one-cell strips of the mesh of elements E (n, 4; a triangle pads its last corner; node lon / lat in deg). A
    quad is thin when it has at most two edge neighbours and these sit on opposite edges, or on two edges that meet at
    a node no fourth quad touches (a bend of a one-cell channel); a chain = thin cells joined by edges; the other cells
    are wide, the wide cells joined by edges make wide pieces, the largest being the open sea. Per chain: "dead end"
    (cutting the chain cuts a pocket of pieces and chains off the open sea: pocket = their elements; or a chain of two
    or more ending in nothing), "loop" (two or more cells, both ends in one wide piece: a ring round an island),
    "passage" (cutting it leaves every piece joined to the open sea), "isolated" (no wide piece), "corner" (one cell
    whose two neighbours lie in one wide piece: a step of the coast, no strip). Returns [{kind, elems, pocket, at,
    cells}] (element ids into E)."""
    from collections import deque

    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    E = np.asarray(E, np.int64)
    n, nn = len(E), len(lon)
    quad = ((E[:, 0] != E[:, 1]) & (E[:, 1] != E[:, 2]) & (E[:, 2] != E[:, 3]) & (E[:, 3] != E[:, 0])
            & (E[:, 0] != E[:, 2]) & (E[:, 1] != E[:, 3]))
    a = E.ravel()
    b = np.roll(E, -1, axis=1).ravel()
    el = np.repeat(np.arange(n), 4)
    kk = np.tile(np.arange(4), n)
    ok = a != b
    key = np.minimum(a, b)[ok] * nn + np.maximum(a, b)[ok]
    el, kk = el[ok], kk[ok]
    o = np.argsort(key, kind="stable")
    key, el, kk = key[o], el[o], kk[o]
    same = np.flatnonzero(key[1:] == key[:-1])
    p1, p2 = el[same], el[same + 1]
    nb = np.bincount(np.r_[p1, p2], minlength=n)
    shared = np.zeros((n, 4), bool)                       # the element's local edges shared with another element
    shared[p1, kk[same]] = True
    shared[p2, kk[same + 1]] = True
    valence = np.bincount(E[quad].ravel(), minlength=nn)
    thin = quad & (nb <= 1)
    c2 = np.flatnonzero(quad & (nb == 2))
    ks = np.sort(np.nonzero(shared[c2])[1].reshape(-1, 2), axis=1)
    ka, kb = ks[:, 0], ks[:, 1]
    opp = (kb - ka) == 2
    v = np.where(kb == ka + 1, E[c2, kb], E[c2, 0])       # the node the two edges share (ka, kb) = (0, 3): node 0
    thin[c2] = opp | (valence[v] <= 3)
    tt = thin[p1] & thin[p2]
    _, lab_t = connected_components(coo_matrix((np.ones(int(tt.sum())), (p1[tt], p2[tt])), shape=(n, n)),
                                    directed=False)
    ww = ~thin[p1] & ~thin[p2]
    _, lab_w = connected_components(coo_matrix((np.ones(int(ww.sum())), (p1[ww], p2[ww])), shape=(n, n)),
                                    directed=False)
    chains = {}
    for c in np.flatnonzero(thin):
        chains.setdefault(int(lab_t[c]), []).append(int(c))
    wsize = np.bincount(lab_w[~thin], minlength=lab_w.max() + 1)
    main_w = int(np.argmax(wsize))
    tw = thin[p1] ^ thin[p2]
    tc = np.where(thin[p1[tw]], p1[tw], p2[tw])
    wc = np.where(thin[p1[tw]], p2[tw], p1[tw])
    att = {}
    for t_, w_ in zip(tc.tolist(), wc.tolist()):
        att.setdefault(int(lab_t[t_]), {}).setdefault(int(lab_w[w_]), set()).add(t_)
    adj_w = {}
    for j, d in att.items():
        for k in d:
            adj_w.setdefault(k, set()).add(j)
    wide_of = {}

    def wide_cells(k):
        if not wide_of:
            o_ = np.argsort(lab_w, kind="stable")
            cut = np.flatnonzero(np.diff(lab_w[o_])) + 1
            for grp in np.split(o_, cut):
                g = grp[~thin[grp]]
                if len(g):
                    wide_of[int(lab_w[g[0]])] = g
        return wide_of.get(k, np.zeros(0, np.int64))

    def reach_main(start_ws, cut_j):
        seen_w, seen_c = set(start_ws), set()
        dq = deque(start_ws)
        while dq:
            k = dq.popleft()
            if k == main_w:
                return True, set(), set()
            for j in adj_w.get(k, ()):
                if j == cut_j or j in seen_c:
                    continue
                seen_c.add(j)
                for k2 in att.get(j, {}):
                    if k2 not in seen_w:
                        seen_w.add(k2)
                        dq.append(k2)
        return False, seen_w, seen_c

    P = np.c_[np.cos(np.radians(lat)) * np.cos(np.radians(lon)), np.cos(np.radians(lat)) * np.sin(np.radians(lon)),
              np.sin(np.radians(lat))]
    rows = []
    for j, cs in chains.items():
        d = att.get(j, {})
        cm = P[E[cs]].mean((0, 1))
        at = [round(float(np.degrees(np.arctan2(cm[1], cm[0]))), 3),
              round(float(np.degrees(np.arcsin(cm[2] / np.linalg.norm(cm)))), 3)]
        pocket = np.zeros(0, np.int64)
        if len(d) == 0:
            kind = "isolated"
        elif len(d) == 1:
            k = next(iter(d))
            kind = "loop" if len(d[k]) >= 2 else ("corner" if len(cs) == 1 else "dead end")
        else:
            kind = "passage"
            parts = []
            for k in d:
                reached, sw, sc = reach_main([k], j)
                if not reached:
                    parts += [wide_cells(w) for w in sw] + [np.asarray(chains[c], np.int64) for c in sc]
            if parts:
                kind, pocket = "dead end", np.unique(np.concatenate(parts))
        rows.append(dict(kind=kind, elems=np.asarray(sorted(cs), np.int64), pocket=pocket, at=at, cells=len(cs)))
    return rows


def strip_rule(mesh_all: Mesh, wet: np.ndarray, pinned: np.ndarray | None, max_km2: float | None,
               G: dict | None = None) -> tuple:
    """One pass of the one-cell strip rule (no channel and no dead end one cell wide) on the mesh of the wet cells
    (one_cell_strips): a dead end goes with its pocket when the pocket is at most max_km2 (above it the strip stays,
    recorded: a strait to widen by a named opening); a loop (a ring round an island), a passage (another way round
    exists) and an isolated strip are closed (their cells made land). A strip or pocket holding a pinned cell stays
    (recorded). Each strip is judged on the mask as given, so the closures are then checked together
    (_reopen_lost): a piece of the main sea that they cut off and that is above max_km2 or holds a pinned cell gets
    its first adjacent closure back. G: fjord_graph(mesh_all), made when needed if None. Returns (the new wet mask,
    the removed cells, one record per strip)."""
    wet = np.asarray(wet, bool)
    idx = np.flatnonzero(wet)
    T = mesh_all.n_tris
    E = np.r_[np.c_[mesh_all.tris, mesh_all.tris[:, :1]] if T else np.zeros((0, 4), np.int64), mesh_all.quads]
    lon, lat = xyz_to_lonlat(mesh_all.points / np.linalg.norm(mesh_all.points, axis=1, keepdims=True))
    pin = np.zeros(len(wet), bool) if pinned is None else np.asarray(pinned, bool)
    gone = np.zeros(len(wet), bool)
    rec, closed = [], []
    for r in one_cell_strips(lon, lat, E[idx]):
        if r["kind"] == "corner":
            continue
        cs, pk = idx[r["elems"]], idx[r["pocket"]]
        pkm2 = float(elem_km2(mesh_all, pk).sum()) if len(pk) else 0.0
        if pin[cs].any() or pin[pk].any():
            act = "kept (named cells)"
        elif r["kind"] == "dead end" and max_km2 is not None and pkm2 > max_km2:
            act = "kept (pocket above the cap: a strait)"
        else:
            act = "removed with its pocket" if r["kind"] == "dead end" else "closed"
            gone[cs] = True
            gone[pk] = True
            if act == "closed":
                closed.append((len(rec), cs))
        rec.append(dict(kind=r["kind"], at=r["at"], cells=int(r["cells"]), km2=round(float(elem_km2(mesh_all, cs).sum()), 1),
                        pocket_cells=int(len(pk)), pocket_km2=round(pkm2, 1), action=act))
    if closed:
        _reopen_lost(mesh_all, wet, pin, max_km2, fjord_graph(mesh_all) if G is None else G, gone, rec, closed)
    return wet & ~gone, gone, rec


REOPENED = "kept (the closures together cut off a piece above the cap or with named cells)"


def _reopen_lost(mesh_all: Mesh, wet: np.ndarray, pin: np.ndarray, max_km2: float | None, G: dict,
                 gone: np.ndarray, rec: list, closed: list) -> None:
    """The strip rule's closures checked together (in place on gone and rec): a piece of the wet cells left by gone
    that belonged to the main sea of wet (the largest edge-connected body, the one fesom_cleanup keeps), is no longer
    in the largest body and is above max_km2 or holds a pinned cell is lost; per lost piece the first closure (in
    record order) whose cells touch it is reopened, then the check runs again, until no piece is lost or no closure
    touches one. Nothing changes when no piece is lost."""
    n, p, q = G["n"], G["p"], G["q"]
    c0, _ = _edge_components(n, p, q, wet)
    main0 = c0 == int(np.argmax(np.bincount(c0[wet])))
    todo = list(range(len(closed)))                             # indices into closed, in record order
    while todo:
        new = wet & ~gone
        c, nc = _edge_components(n, p, q, new)
        if nc < 2:
            return
        main = int(np.argmax(np.bincount(c[new], minlength=nc)))
        back = []
        for k in np.unique(c[new & main0]):
            if k == main:
                continue
            ck = c == k
            if not (pin[ck].any() or (max_km2 is not None and float(elem_km2(mesh_all, np.flatnonzero(ck)).sum())
                                      > max_km2)):
                continue
            nbr = np.zeros(n, bool)
            nbr[q[ck[p]]] = True
            nbr[p[ck[q]]] = True
            for t in todo:
                if t not in back and nbr[closed[t][1]].any():
                    back.append(t)
                    break
        if not back:
            return
        for t in back:
            gone[closed[t][1]] = False
            rec[closed[t][0]]["action"] = REOPENED
            todo.remove(t)


def fjord_rule(mesh_all: Mesh, kept_t: np.ndarray, pin_f: np.ndarray, fkm2: np.ndarray, mesh_t: Mesh,
               fjords: dict) -> tuple:
    """The fjord rule on the trimmed mask kept_t (mesh_t: its kept mesh): the one-cell trim, the fjord rule
    (fjord_systems), with fjords["strips"] the one-cell strip rule (strip_rule), and the clean-up repeated until nothing
    changes, pin_f protected; then the neck guard (no channel one cell wide): a through-passage one cell across
    (meshom.passages.narrow_passages(mesh, 2)) that the loop made (none of its neck points within NECK_OLD_KM of a neck
    mesh_t already had) gets back the removed cells within 1.5 cell sizes (sqrt of the cell's km2) of its path (3 or 5
    if none is that near: NECK_REACH), pinned, and the loop reruns from kept_t, until no new neck is left or
    NECK_GUARD_ROUNDS. fjords: {"pocket_cells", "max_km2", "strips"}; fkm2: km2 per cell of mesh_all. Returns (kept
    mask, its mesh, the last loop's rounds and passes, the pins used, the guard's rounds)."""
    from meshom.orca.mesh import fesom_cleanup
    from meshom.passages import narrow_passages
    from scipy.spatial import cKDTree

    G = fjord_graph(mesh_all)
    pocket = int(fjords.get("pocket_cells", FJORD_POCKET_CELLS))
    max_km2 = fjords.get("max_km2", FJORD_MAX_KM2)

    strips = bool(fjords.get("strips", False))

    def fjord_loop(pin):
        cur, fpass, frounds = kept_t.copy(), [], 0
        for frounds in range(1, (STRIP_ROUNDS if strips else 6) + 1):
            cur, g1 = trim_dead_ends(mesh_all, cur, pin)
            cur, g2, frec1 = fjord_systems(G, cur, pin, pocket_cells=pocket, km2=fkm2, max_km2=max_km2)
            g3, srec = np.zeros_like(g2), None
            if strips:                                  # the one-cell strip rule
                cur, g3, srec = strip_rule(mesh_all, cur, pin, max_km2, G)
            msh, k2, _ = fesom_cleanup(mesh_all, cur, keep_seas=False, pinned=pin)
            fpass.append(dict(one_cell_trim=int(g1.sum()), fjord_rule=int(g2.sum()),
                              **({"strip_rule": int(g3.sum()), "strips": srec} if strips else {}),
                              cleanup=int((cur & ~k2).sum()), **{k: v for k, v in frec1.items()}))
            stable = not g1.any() and not g2.any() and not g3.any() and np.array_equal(k2, cur)
            cur = k2
            if stable:
                break
        return cur, msh, frounds, fpass
    rkm = R_EARTH_M / 1e3
    old_pts = [np.asarray(q["path"], float) for q in narrow_passages(mesh_t, 2)["passages"]]
    old_tree = cKDTree(np.concatenate(old_pts)) if old_pts else None
    call = np.r_[mesh_all.points[mesh_all.tris].mean(1), mesh_all.points[mesh_all.quads].mean(1)]
    cu_all = call / np.linalg.norm(call, axis=1, keepdims=True)
    pin_g, grec = pin_f.copy(), []
    for ground in range(1, NECK_GUARD_ROUNDS + 1):
        cur, mesh, frounds, fpass = fjord_loop(pin_g)
        new = []
        for q in narrow_passages(mesh, 2)["passages"]:
            qp = np.asarray(q["path"], float)
            if old_tree is None or old_tree.query(qp)[0].min() * rkm > NECK_OLD_KM:
                new.append((q, qp))
        if not new:
            grec.append(dict(round=ground, new_necks=0, restored=0))
            break
        cand = np.flatnonzero(kept_t & ~cur)
        csz = np.sqrt(fkm2[cand])
        back, reach = [], []
        for _, qp in new:                              # per neck: the nearest ring of removed cells that holds any
            d = cKDTree(qp).query(cu_all[cand])[0] * rkm
            for r in NECK_REACH:
                b1 = cand[d <= r * csz]
                if len(b1):
                    break
            back.append(b1)
            reach.append(r if len(b1) else None)
        back = np.unique(np.concatenate(back)) if back else np.zeros(0, np.int64)
        grec.append(dict(round=ground, new_necks=len(new), restored=int(len(back)),
                         necks=[[q["kind"], [round(float(x), 3) for x in q["at"]], rr] for (q, _), rr in zip(new, reach)]))
        if not len(back):
            break
        pin_g[back] = True
    return cur, mesh, frounds, fpass, pin_g, grec
