"""Cell geometry of the cap-and-petals meshes: sample points of a cell's bilinear map on the sphere, cell areas, the
element holding a point, the node-element incidence."""
import numpy as np

from meshom.geo import R_EARTH_M, lonlat_to_xyz
from meshom.mesh import Mesh

R_KM = 6371.0


def sample_points(points: np.ndarray, elems: np.ndarray, samples: int) -> tuple[np.ndarray, np.ndarray]:
    """(xyz (n, s*s, 3) unit vectors, weights (n, s*s)) of the elements (n, 4) or (n, 3): the bilinear map of each
    element at the sub-cell centres u, v = (i + 1/2) / s, normalised to the sphere; weight = |P_u x P_v| (the map's
    area density, so a mean with these weights is an area mean; a triangle is a quad with its last corner doubled)."""
    P = points[elems]
    if P.shape[1] == 3:
        P = np.concatenate([P, P[:, 2:3]], axis=1)
    a, b, c, d = (P[:, k][:, None, :] for k in range(4))
    t = (np.arange(samples) + 0.5) / samples
    u, v = (x.ravel()[None, :, None] for x in np.meshgrid(t, t, indexing="xy"))
    X = (1 - u) * (1 - v) * a + u * (1 - v) * b + u * v * c + (1 - u) * v * d
    X /= np.linalg.norm(X, axis=-1, keepdims=True)
    Pu = (1 - v) * (b - a) + v * (c - d)
    Pv = (1 - u) * (d - a) + u * (c - b)
    w = np.linalg.norm(np.cross(Pu, Pv), axis=-1)
    return X, w


def cell_km2(points: np.ndarray, elems: np.ndarray) -> np.ndarray:
    """Spherical area (km2) of elements (n, 3) or (n, 4) (a quad as the triangles abc, acd), vectorised."""
    def tri(a, b, c):
        num = np.abs(np.einsum("ij,ij->i", a, np.cross(b, c)))
        den = 1.0 + np.einsum("ij,ij->i", a, b) + np.einsum("ij,ij->i", b, c) + np.einsum("ij,ij->i", c, a)
        return 2.0 * np.arctan2(num, den)
    P = points[elems]
    s = tri(P[:, 0], P[:, 1], P[:, 2])
    if P.shape[1] == 4:
        s += tri(P[:, 0], P[:, 2], P[:, 3])
    return s * R_KM ** 2


def elem_km2(mesh: Mesh, elems: np.ndarray) -> np.ndarray:
    """Spherical area (km2) of the elements `elems` (a quad as two triangles)."""
    T = mesh.n_tris
    out = np.zeros(len(elems))
    for i, e in enumerate(elems):
        v = mesh.points[mesh.tris[e]] if e < T else mesh.points[mesh.quads[e - T]]
        for a, b, c in ((v[0], v[1], v[2]),) if len(v) == 3 else ((v[0], v[1], v[2]), (v[0], v[2], v[3])):
            out[i] += 2.0 * np.arctan2(abs(np.dot(a, np.cross(b, c))), 1.0 + a @ b + b @ c + c @ a)
    return out * (R_EARTH_M / 1e3) ** 2


def seed_elements(mesh: Mesh, seeds) -> np.ndarray:
    """The element (index in the mesh's order: triangles, then quads) that holds each seed point (lon, lat in
    degrees) of a mesh oriented counter-clockwise (orient_ccw); -1 where none does. Exact on the sphere: the point lies
    on the inner side of the great circle of every edge (cells are convex on the sphere); the candidates are the 16
    elements with the nearest centroids."""
    from scipy.spatial import cKDTree

    sd = np.atleast_2d(np.asarray(seeds, dtype=np.float64))
    x = lonlat_to_xyz(sd[:, 0], sd[:, 1])
    T = mesh.n_tris
    cent = np.r_[mesh.points[mesh.tris].mean(1), mesh.points[mesh.quads].mean(1)]
    _, cand = cKDTree(cent).query(x, k=min(16, len(cent)))
    out = np.full(len(x), -1, np.int64)
    for i, cs in enumerate(np.asarray(cand).reshape(len(x), -1)):
        for c in cs:
            v = mesh.points[mesh.tris[c]] if c < T else mesh.points[mesh.quads[c - T]]
            if np.all(np.cross(v, np.roll(v, -1, axis=0)) @ x[i] >= 0.0):
                out[i] = c
                break
    return out


def node_elems(mesh: Mesh):
    """(N, M) CSR incidence: row = node, columns = its elements (triangles, then quads)."""
    from scipy.sparse import csr_matrix

    T = mesh.n_tris
    e = np.r_[np.repeat(np.arange(T), 3), np.repeat(np.arange(T, mesh.n_elems), 4)]
    n = np.r_[mesh.tris.ravel(), mesh.quads.ravel()]
    return csr_matrix((np.ones(len(n), np.int8), (n, e)), shape=(mesh.n_nodes, mesh.n_elems))
