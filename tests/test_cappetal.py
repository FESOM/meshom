"""meshom.cappetal: the rules of the cap-and-petals build on toy patches, the six example configs, and (with the data)
the six meshes against their md5s."""
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from helpers import structured_patch
from meshom.cappetal import clean, config, lattice, wetmask
from meshom.cappetal.depth import coast_smooth_depth
from meshom.cappetal.straits import sill
from meshom.geo import xyz_to_lonlat

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((ROOT / "docs" / "examples").glob("cap_petals_*.toml"))


def _mask(nx, ny, cells):
    m = np.zeros(nx * ny, bool)
    for j, i in cells:
        m[j * nx + i] = True
    return m


def test_half_rule_and_island_criterion():
    # cells: 0.6 land (half rule), 0.4 water, 0.5 water (strictly above half), 0.3 under an island of 0.3 x the cell
    # (>= 0.25: forced land), 0.1 under an island of 0.1 x the cell (below the criterion: water)
    cover = dict(frac=np.array([0.6, 0.4, 0.5, 0.3, 0.1]), cell_km2=np.full(5, 100.0),
                 cov_cell=np.array([3, 4]), cov_group=np.array([0, 1]), cov_frac=np.array([0.3, 0.1]),
                 group_area_km2=np.array([30.0, 10.0]), group_gid=np.array(["a", "b"]))
    wet, rec = wetmask.gshhs_wet(cover)
    assert wet.tolist() == [False, True, True, False, True]
    assert rec["forced"].tolist() == [False, False, False, True, False]
    assert rec["islands_meeting_criterion"] == 1 and rec["islands_below_criterion"] == 1


def test_strip_rule_dead_end_removed_pinned_kept():
    nx, ny = 12, 8
    m = structured_patch(nx, ny, 10e3, lon0=10.0)
    sea = [(j, i) for j in range(ny) for i in range(6)]
    strip = [(4, i) for i in range(6, 10)]                 # a one-cell dead end east of the sea
    wet = _mask(nx, ny, sea + strip)
    out, gone, rec = clean.strip_rule(m, wet, None, 2000.0)
    assert gone.tolist() == _mask(nx, ny, strip).tolist()
    assert [r["kind"] for r in rec] == ["dead end"]
    pin = _mask(nx, ny, [(4, 8)])
    out, gone, rec = clean.strip_rule(m, wet, pin, 2000.0)
    assert not gone.any() and rec[0]["action"] == "kept (named cells)"


@pytest.mark.parametrize("pinned", [True, False])
def test_strip_rule_keeps_a_route_to_a_basin_reached_by_two_links(pinned):
    # a sea and a basin of 90 cells (about 9 000 km2, above the 2 000 km2 cap; one cell pinned or none) joined by two
    # parallel one-cell links: each link alone is a passage, both closed together would cut the basin off and the
    # clean-up would delete it; one link stays open and the basin stays wet
    from meshom.cappetal.cells import elem_km2
    from meshom.orca.mesh import fesom_cleanup
    nx, ny = 24, 12
    m = structured_patch(nx, ny, 10e3, lon0=10.0)
    sea = [(j, i) for j in range(ny) for i in range(9)]
    basin = [(j, i) for j in range(1, 11) for i in range(15, 24)]
    link3, link8 = [(3, i) for i in range(9, 15)], [(8, i) for i in range(9, 15)]
    wet = _mask(nx, ny, sea + basin + link3 + link8)
    pin = _mask(nx, ny, [basin[5]] if pinned else [])
    mesh_t = fesom_cleanup(m, wet, keep_seas=False, pinned=pin)[0]
    cur = clean.fjord_rule(m, wet, pin, elem_km2(m, np.arange(m.n_elems)), mesh_t, {"strips": True})[0]
    assert cur[_mask(nx, ny, basin)].all()
    assert cur[_mask(nx, ny, link3)].all() or cur[_mask(nx, ny, link8)].all()


def test_stage_cache_keys_follow_earlier_stages_and_blas(monkeypatch, tmp_path):
    # the grid file of every stage changes when an earlier stage's chunks or the BLAS count change (no smoothing run:
    # build_nodes stubbed, the file names cached_grid picks recorded)
    from types import SimpleNamespace

    from meshom.cappetal import cap
    names = []
    monkeypatch.setattr(cap, "build_nodes", lambda s, **kw: SimpleNamespace(N=s.n_cols, spec=s, info={}, K=0))
    monkeypatch.setattr(cap, "save_grid", lambda g, path: names.append(os.path.basename(path)))
    lat = config.load(ROOT / "docs" / "examples" / "cap_petals_shift_bd.toml")["lattice"]

    def files(**change):
        names.clear()
        lattice.grids(dict(lat, **change), tmp_path, log=lambda *a: None)
        return list(names)
    base = files()
    assert len(base) == 3 and files() == base
    assert all(a != b for a, b in zip(base, files(chunks=[2] + list(lat["chunks"][1:]))))
    assert all(a != b for a, b in zip(base, files(blas_threads=lat["blas_threads"] + 1)))


def test_closure_polygon_across_the_antimeridian(monkeypatch, tmp_path):
    # one cell at Greenwich, one at 179.9 E; a closure polygon from 179 E to 179 W closes the second only (the masks
    # read where mesh_folder hands them to the passage rule)
    from meshom.cappetal import pipeline
    from meshom.mesh import Mesh
    a, b = structured_patch(1, 1, 5e3, lon0=0.0), structured_patch(1, 1, 5e3, lon0=179.9)
    m = Mesh(np.r_[a.points, b.points], np.zeros((0, 3), np.int64), np.r_[a.quads, b.quads + a.n_nodes],
             np.zeros(a.n_nodes + b.n_nodes, np.int8))
    seen = {}

    class Seen(Exception):
        pass

    def stop(mesh_all, wet, pinned, cells, gebco, shore, frozen=None):
        seen.update(wet=wet.tolist(), frozen=frozen.tolist())
        raise Seen
    monkeypatch.setattr(pipeline, "widen_passages", stop)
    closure = {"name": "x", "polygon": [[179.0, -1.0], [-179.0, -1.0], [-179.0, 1.0], [179.0, 1.0]]}
    with pytest.raises(Seen):
        pipeline.mesh_folder(m, np.ones(2, bool), tmp_path / "out", gebco=None, shore={}, fjords={},
                             closures=[closure])
    assert seen == {"wet": [True, False], "frozen": [False, True]}


def test_neck_guard_restores_a_new_one_cell_channel(monkeypatch):
    # two basins joined by a channel two cells wide; a stand-in fjord rule takes one row of the channel unless pinned;
    # the neck guard gives it back (pinned) since the channel became one cell wide
    from meshom.orca.mesh import fesom_cleanup
    nx, ny = 20, 10
    m = structured_patch(nx, ny, 10e3, lon0=10.0)
    basins = [(j, i) for j in range(ny) for i in list(range(7)) + list(range(13, 20))]
    row5 = [(5, i) for i in range(7, 13)]
    kept_t = _mask(nx, ny, basins + [(4, i) for i in range(7, 13)] + row5)
    take = _mask(nx, ny, row5)

    def fake_fjords(G, wet, pinned, pocket_cells=30, km2=None, max_km2=None):
        g = wet & take & ~pinned
        return wet & ~g, g, {}
    monkeypatch.setattr(clean, "fjord_systems", fake_fjords)
    pin = np.zeros(nx * ny, bool)
    mesh_t = fesom_cleanup(m, kept_t, keep_seas=False, pinned=pin)[0]
    fkm2 = np.full(nx * ny, 100.0)
    cur, _, _, _, pin_g, grec = clean.fjord_rule(m, kept_t, pin, fkm2, mesh_t, dict(pocket_cells=30, max_km2=2000.0))
    assert grec[0]["new_necks"] >= 1 and grec[-1]["new_necks"] == 0
    assert pin_g[take].all() and cur[take].all()


def _mesh_sill(mesh, depth, src, snk):
    """The deepest d with an edge-connected path of elements whose shallowest node is >= d from src to snk."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    from meshom.cappetal.straits.gebco import element_pairs
    E = mesh.quads
    bot = depth[E].min(1)
    pr = element_pairs(E)
    for d in np.sort(np.unique(bot))[::-1]:
        ok = bot >= d
        p = pr[ok[pr[:, 0]] & ok[pr[:, 1]]]
        _, lab = connected_components(coo_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), shape=(len(E), len(E))))
        if np.intersect1d(lab[src & ok], lab[snk & ok]).size:
            return float(d)
    return None


@pytest.mark.parametrize("ridge", [30.0, None])
def test_sill_rule_puts_the_sill_on_the_mesh(ridge):
    # a channel 6 cells wide running north; a ridge at 1 N either too shallow (30 m) or missing (500 m everywhere):
    # the hook makes the mesh's sill the given S either way
    m = structured_patch(6, 20, 10e3, lon0=10.0, lat0=0.9)
    lon, lat = xyz_to_lonlat(m.points)
    depth = np.full(m.n_nodes, 500.0)
    if ridge is not None:
        depth[np.abs(lat - 0.9) < 0.05] = ridge
    box = (float(lon.min()) - 0.01, float(lon.max()) + 0.01, float(lat.min()) - 0.01, float(lat.max()) + 0.01)
    S = 100.0
    prep = dict(name="toy", dir="ns", box=box, src=(box[0], box[1], box[2], box[2] + 0.1),
                snk=(box[0], box[1], box[3] - 0.1, box[3]), S=S, at=(10.0, 0.9), width_km=30.0)
    d, rec = sill.hook([prep])(m, depth, np.arange(m.n_nodes), 10.0)
    clat = lat[m.quads].mean(1)
    assert _mesh_sill(m, d, clat < lat.min() + 0.1, clat > lat.max() - 0.1) == S
    assert rec["toy"]["crest_nodes"] > 0


def test_coast_smoothing_keeps_volume_and_keep_boxes():
    from meshom.bathymetry import node_area_m2
    m = structured_patch(16, 16, 10e3, lon0=10.0)
    rng = np.random.default_rng(1)
    depth = rng.uniform(20.0, 900.0, m.n_nodes)
    lon, lat = xyz_to_lonlat(m.points)
    box = [float(lon.min()) - 0.01, float(lon.min()) + 0.2, float(lat.min()) - 0.01, float(lat.max()) + 0.01]
    d, rec = coast_smooth_depth(m, depth, keep=[{"name": "west", "box": box}])
    area = node_area_m2(m)
    assert abs(area @ d / (area @ depth) - 1.0) < 1e-12
    inb = (lon <= box[1])
    assert inb.any() and np.array_equal(d[inb], depth[inb])
    assert np.array_equal(d[depth >= 500.0], depth[depth >= 500.0])
    assert not np.array_equal(d, depth)


def test_example_configs_give_the_stage_specs():
    assert len(EXAMPLES) == 6
    for p in EXAMPLES:
        cfg = config.load(p)
        specs = lattice.stage_specs(cfg["lattice"], log=lambda s: None)
        assert [s.n_cols for s in specs] == [720, 1440, 4320]
        assert len(cfg["lattice"]["chunks"]) == 3
        assert config.openings_path(cfg).is_file()
        assert cfg["straits"]["insert"] in ("boa", "basin")


# --- the six meshes from the shipped lattices (about 12 minutes and 6 GB each) -------------------------------------
MD5 = {   # nod2d.out, elem2d.out, aux3d.out
    "shift_bd": ("16ed42d1e2531ca6140256051d5ccd90", "929e2e8994f845d7a879ac107c177a69",
                 "32f9beacdde426405a979923781394ec"),
    "shift_bs": ("16ed42d1e2531ca6140256051d5ccd90", "929e2e8994f845d7a879ac107c177a69",
                 "d566ea7b6799cac51cc4740de0a838d8"),
    "shift_mb": ("5ea1da150a321ae572a3d606949a56ca", "e010e53f73ea7dad0595fd0a7471b011",
                 "35764191e8e6e2c15e1552809c58c66e"),
    "centre_bd": ("9c6ea8eab3a86e7327c7362bc5fab4bf", "74f164874e9612ba658daa0d1caae68d",
                  "714e795c0c228cfc6f3de08aded15801"),
    "centre_bs": ("9c6ea8eab3a86e7327c7362bc5fab4bf", "74f164874e9612ba658daa0d1caae68d",
                  "cd6b0ae5ea7a90d8fddbe7c189d78178"),
    "centre_mb": ("78a41f29503deb2b0173f4f4eb4359c7", "bcabd3502c598f6c82ab235a0dbc73f2",
                  "83bb4a8bf358db62f345c2ed5f74ae15"),
}
ENV = {"gebco": "MESHOM_CAPPETAL_GEBCO", "gshhs_dir": "MESHOM_CAPPETAL_GSHHS_DIR",
       "shift": "MESHOM_CAPPETAL_SHIFT_LATTICE", "centre": "MESHOM_CAPPETAL_CENTRE_LATTICE"}


@pytest.mark.data
@pytest.mark.parametrize("name", sorted(MD5))
def test_mesh_md5_from_shipped_lattice(name, tmp_path):
    """Bit identity holds with the shipped lattice and the OpenBLAS build of the environment the meshes were made in."""
    missing = [v for v in ENV.values() if not Path(os.environ.get(v, "/nonexistent")).exists()]
    if missing:
        pytest.skip(f"cap-petals data not set: {', '.join(missing)}")
    layout = name.split("_")[0]
    s = (ROOT / "docs" / "examples" / f"cap_petals_{name}.toml").read_text()
    data = dict(gebco=os.environ[ENV["gebco"]], gshhs_dir=os.environ[ENV["gshhs_dir"]],
                cache_dir=str(tmp_path / "cache"), lattice_file=os.environ[ENV[layout]])
    head, rest = s.split("[data]", 1)
    rest = rest.split("\n[", 1)[1]
    cfg = tmp_path / f"cap_petals_{name}.toml"
    cfg.write_text(head + "[data]\n" + "".join(f'{k} = "{v}"\n' for k, v in data.items()) + "\n[" + rest)
    out = tmp_path / "out"
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    subprocess.run([sys.executable, "-m", "meshom.cappetal", "build", str(cfg), str(out)], check=True, env=env)
    got = tuple(hashlib.md5((out / "fesom" / f).read_bytes()).hexdigest()
                for f in ("nod2d.out", "elem2d.out", "aux3d.out"))
    assert got == MD5[name]
