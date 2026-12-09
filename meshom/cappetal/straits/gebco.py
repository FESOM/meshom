"""GEBCO in a window, and the sill (the deepest bottleneck between two basins) on GEBCO pixels and on mesh elements.

Sill: the largest depth d such that a path from the source to the sink keeps a depth >= d everywhere (GEBCO: 4-connected
pixels; mesh: elements joined by an edge).
"""
import numpy as np
from scipy import ndimage


class Gebco:
    """GEBCO elevation (a GEBCO 2024 netCDF file: variables lat, lon, elevation) in a window box = (west, east, south,
    north): D (m, > 0 on the largest 8-connected wet body of the window; land and lakes 0), lon, lat. Every k-th
    longitude pixel is kept (k = stride; default round(1 / cos(lat)): at high latitudes GEBCO's 15" pixels are much
    narrower in longitude than in latitude, so k keeps them about square). max_pixels: a large window is read at every
    f-th pixel both ways so that it holds at most about that many pixels."""

    def __init__(self, box, path, stride=None, max_pixels=None):
        import netCDF4

        w, e, s, n = box
        k = stride or max(1, int(round(1.0 / np.cos(np.radians(0.5 * (s + n))))))
        with netCDF4.Dataset(path) as ds:
            glat = ds.variables["lat"][:].data
            glon = ds.variables["lon"][:].data
            i0, i1 = np.searchsorted(glat, s), np.searchsorted(glat, n)
            j0, j1 = np.searchsorted(glon, w), np.searchsorted(glon, e)
            f = 1
            if max_pixels:
                f = max(1, int(np.ceil(np.sqrt((i1 - i0) * (j1 - j0) / k / max_pixels))))
            z = np.asarray(ds.variables["elevation"][i0:i1:f, j0:j1:k * f], dtype=np.float64)
            self.lat, self.lon = glat[i0:i1:f].astype(np.float64), glon[j0:j1:k * f].astype(np.float64)
        self.subsample = f
        lab, _ = ndimage.label(z < 0, structure=np.ones((3, 3)))
        big = np.bincount(lab.ravel())
        big[0] = 0
        self.wet = lab == big.argmax()
        self.D = np.where(self.wet, -z, 0.0)
        self.stride = k


def _deepest(cands, joined):
    """The largest candidate c (sorted ascending) with joined(c), by bisection (joined is monotone: true below a
    threshold); 0.0 when none."""
    lo, hi = -1, len(cands) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if joined(cands[mid]):
            lo = mid
        else:
            hi = mid - 1
    return float(cands[lo]) if lo >= 0 else 0.0


def gebco_sill(D, src, snk, levels=None):
    """D (ny, nx) depth m (> 0 wet), src / snk pixel masks. The deepest d with a 4-connected path of pixels D >= d from
    a source to a sink pixel. levels: candidate depths (default every whole metre of D)."""
    if levels is None:
        cands = np.unique(np.floor(D[D > 0]))
    else:
        cands = np.asarray(sorted(x for x in levels if x > 0), float)

    def joined(d):
        w = D >= d
        lab, _ = ndimage.label(w)
        a = np.unique(lab[src & w])
        b = np.unique(lab[snk & w])
        return np.intersect1d(a[a > 0], b[b > 0]).size > 0
    return _deepest(cands, joined)


def element_pairs(E):
    """E (n, 4) elements (a triangle repeats its first node). The pairs of elements that share an edge (k, 2)."""
    a = np.concatenate([E[:, k] for k in range(4)])
    b = np.concatenate([E[:, (k + 1) % 4] for k in range(4)])
    e = np.tile(np.arange(len(E)), 4)
    ok = a != b
    a, b, e = a[ok], b[ok], e[ok]
    key = np.minimum(a, b).astype(np.int64) * (int(E.max()) + 1) + np.maximum(a, b)
    o = np.argsort(key, kind="stable")
    key, e = key[o], e[o]
    same = key[1:] == key[:-1]
    return np.c_[e[:-1][same], e[1:][same]]
