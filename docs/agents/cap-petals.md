---
name: meshom-cap-petals
description: How to rebuild the six cap-and-petals FESOM3 meshes (layouts Shift and Centre, variants MB, BD, BS) with python -m meshom.cappetal - the data to download, the lattice step or the shipped lattice files, the build, the md5 check, run times and memory, and when the result is bit-identical or only equivalent. Read it when a request names cap-and-petals, CPS025, CPC025 or a mesh with a quad cap over the Arctic.
---

# Cap-and-petals meshes: rebuild from the configs

## What it builds

A cap-and-petals mesh has three parts, all FESOM3 quads except one ladder of triangles per join:

- a global Mercator band of quads, 1/4 deg south of the ladder and 1/12 deg north of it;
- a square cap of quads over the Arctic;
- a smoothed collar between the band and the cap.

It also has a GSHHS wet mask, cleaning rules, strait channels, an insert block for the Black Sea straits, strait
sills, GEBCO depth and CORE2 levels. Method and rules: [`docs/methods/cap_and_petals.md`](../methods/cap_and_petals.md).

| config | layout | variant | nodes | elements |
|---|---|---|---|---|
| `cap_petals_shift_mb.toml` | Shift (CPS025): cap centred at 83.2 N 2 W | MB: Marmara as a basin | 1,806,960 | 1,781,821 |
| `cap_petals_shift_bd.toml` | Shift | BD: the boa block, deep | 1,806,864 | 1,781,736 |
| `cap_petals_shift_bs.toml` | Shift | BS: the boa block, shallow (30 m) | 1,806,864 | 1,781,736 |
| `cap_petals_centre_mb.toml` | Centre (CPC025): cap on the pole | MB | 2,061,627 | 2,033,826 |
| `cap_petals_centre_bd.toml` | Centre | BD | 2,061,532 | 2,033,742 |
| `cap_petals_centre_bs.toml` | Centre | BS | 2,061,532 | 2,033,742 |

The configs are in `docs/examples/`. This is its own command, not `meshom run`, and its config is not a `meshom run`
config.

## Data, once

| data | where | expected files |
|---|---|---|
| GEBCO 2024 grid, ice-surface elevation, netCDF | https://www.gebco.net/data-products/gridded-bathymetry-data (GEBCO_2024 Grid) | `GEBCO_2024.nc` (variable `elevation`, 15 arc-second) |
| GSHHG 2.3.7 shapefiles | NOAA: https://www.ngdc.noaa.gov/mgg/shorelines/ (also https://www.soest.hawaii.edu/pwessel/gshhg/) | `gshhg-shp-2.3.7.zip` unpacked: `GSHHS_shp/f/GSHHS_f_L1.shp`, `GSHHS_shp/f/GSHHS_f_L5.shp`, `GSHHS_shp/i/GSHHS_i_L1.shp`, `GSHHS_shp/i/GSHHS_i_L5.shp`, `GSHHS_shp/i/GSHHS_i_L6.shp` (each with its `.shx` and `.dbf`) |

Steps:

1. Copy the configs you need.
2. Set their `[data]` paths:
   - `gebco`: the netCDF file;
   - `gshhs_dir`: the `GSHHS_shp` folder;
   - `cache_dir`: a folder for the lattice and caches, one per layout (a few GB);
   - `lattice_file`: empty, or a shipped lattice file (below).

The named openings are shipped in `meshom/data/cappetal/`.

## Environment

The `meshom` environment of `environment.yml` (numba, scipy, pyshp, netCDF4, Pillow). Check that
`python -c "import meshom; print(meshom.__file__)"` points into your checkout.

## Two ways to the lattice

The all-cell lattice is the band, the collar and the cap with every cell, land and water, before any wet mask. It is
the only slow step, and the only one whose last bits depend on the machine.

- **Exact rebuild: use the shipped lattice.** These are the lattices the delivered meshes were built from. On
  Levante (DKRZ), readable for the project group:
  - `/work/ab0995/a270126/meshes/fesom3/cps025/setup/lattice/cap_petals_shift_lattice.npz` (md5
    `9f5f0ba12f1730c3e4abadb2aa998cfd`)
  - `/work/ab0995/a270126/meshes/fesom3/cpc025/setup/lattice/cap_petals_centre_lattice.npz` (md5
    `ab003ec01e0a88b7c11511c7658cdd22`)

  Set `lattice_file` to the file of the layout. The build then gives the six meshes bit for bit (md5 table below).
- **From zero: the lattice step.** `python -m meshom.cappetal lattice CONFIG` smooths the cap and collar at 720,
  1440 and 4320 columns into `cache_dir` and writes `cache_dir/lattice_<layout>_<key>.npz` (key: the md5 of the
  `[lattice]` table). The result is equivalent to the shipped lattice, not bit-identical: the same counts and
  topology, the nodes within a fraction of a cell; the meshes built from it differ in up to 0.06 % of the cells and
  in node depths. For an exact rebuild use the shipped lattice. Measured on Levante:
  - **Centre:** nodes moved by 10 m median, 143 m at most (0.04 of the shortest edge at the node). The BD mesh built
    from it: 2,061,464 nodes and 2,033,702 elements (from the shipped lattice: 2,061,532 and 2,033,742); 264 cells
    only in it, 304 only in the other; node depths equal at the median, within 1.4 m at p99, 138 m at most; FESOM3
    checks pass (stop list empty, one water component).
  - **Shift**, with `chunks = [1, 1, 16]`: nodes moved by 89 m median, 2.5 km at most (0.54 of the shortest edge at
    the node). The BD mesh built from it: 982 cells only in it, 915 only in the other; FESOM3 checks pass. The
    configs give `[1, 4, 16]`, the chunk counts with which each stage's first energy evaluation equals the shipped
    lattice's; a whole lattice with them has not been compared.

Either way the GSHHS cover of the lattice (about 30 s) is made into `cache_dir` by the first command that needs it.

## Build

```
python -m meshom.cappetal lattice docs/examples/cap_petals_shift_mb.toml        # skip with a shipped lattice
python -m meshom.cappetal build docs/examples/cap_petals_shift_mb.toml OUT_DIR
```

Run both on a compute node with at least `blas_threads` (4) CPUs. The lattice step's last stage runs its 16 chunks
in parallel: with 16 CPUs it takes the times below; fewer CPUs give the same lattice, more slowly. For example:

```
sbatch -A <project> -p shared -c 16 --mem=16G -t 02:00:00 --wrap "python -m meshom.cappetal lattice CONFIG"
sbatch -A <project> -p shared -c 4 --mem=24G -t 01:30:00 --wrap "python -m meshom.cappetal build CONFIG OUT_DIR"
```

The three configs of a layout share one lattice and one cover (the same `cache_dir`). Build them one after another
in one job, or start them after the lattice step is done.

| step | time | peak memory |
|---|---|---|
| lattice, Shift (720 → 1440 → 4320 columns; 16 CPUs; with the cover) | 41 min | 5.0 GB |
| lattice, Centre (16 CPUs; with the cover) | 45 min | 4.9 GB |
| build, one mesh (4 CPUs; the first of a layout also makes the cover, about 30 s) | 10–16 min | 6.2–6.6 GB |

Ask about 3 times the peak memory in a batch job.

## Check the result

- `OUT_DIR/READY.txt`: the md5s of `fesom/nod2d.out`, `elem2d.out` and `aux3d.out`. With the shipped lattice they
  must equal:

| config | nod2d.out | elem2d.out | aux3d.out |
|---|---|---|---|
| shift_mb | 5ea1da150a321ae572a3d606949a56ca | e010e53f73ea7dad0595fd0a7471b011 | 35764191e8e6e2c15e1552809c58c66e |
| shift_bd | 16ed42d1e2531ca6140256051d5ccd90 | 929e2e8994f845d7a879ac107c177a69 | 32f9beacdde426405a979923781394ec |
| shift_bs | 16ed42d1e2531ca6140256051d5ccd90 | 929e2e8994f845d7a879ac107c177a69 | d566ea7b6799cac51cc4740de0a838d8 |
| centre_mb | 78a41f29503deb2b0173f4f4eb4359c7 | bcabd3502c598f6c82ab235a0dbc73f2 | 83bb4a8bf358db62f345c2ed5f74ae15 |
| centre_bd | 9c6ea8eab3a86e7327c7362bc5fab4bf | 74f164874e9612ba658daa0d1caae68d | 714e795c0c228cfc6f3de08aded15801 |
| centre_bs | 9c6ea8eab3a86e7327c7362bc5fab4bf | 74f164874e9612ba658daa0d1caae68d | cd6b0ae5ea7a90d8fddbe7c189d78178 |

- `OUT_DIR/write_checks.json`: the FESOM3 checks; `checks.fesom3_checks.stop` must be empty and
  `checks.fesom3_checks.water_components` 1.
- `OUT_DIR/README.txt`: every rule applied with its counts (openings, widened passages, trimmed cells, fjords,
  channels, the block, sills, coastal smoothing).
- The test `tests/test_cappetal.py::test_mesh_md5_from_shipped_lattice` builds all six and compares the md5s. It
  needs these environment variables and is skipped without them:
  - `MESHOM_CAPPETAL_GEBCO`, `MESHOM_CAPPETAL_GSHHS_DIR`;
  - `MESHOM_CAPPETAL_SHIFT_LATTICE`, `MESHOM_CAPPETAL_CENTRE_LATTICE`.

## Changing a mesh

- Per-mesh choices are config keys (below); shared rules are constants with a row in the decisions register (K1 and
  on).
- A changed `[lattice]` key makes a new lattice file and new grids (both named by a key of the settings), so old
  caches stay valid.
- The openings are points (the cells holding them) and paths in lon-lat. They suit any lattice close to the shipped
  one. After a larger change to the lattice, check each opening's cells in `README.txt`.

## Config keys used

- `[data]`: `gebco`, `gshhs_dir`, `cache_dir`, `lattice_file`
- `[lattice]`: `layout`, `n_cols`, `max_iter`, `chunks`, `blas_threads`, `size_weight`, `wet_weight`, `wet_blur_km`, `south_lat`, `corner_lat`, `corner_lon`, `band_top_lat`, `ladder_lats`, `lon0`, `centre`, `half_sides_deg`, `corners`, `lattice_top_lat`, `arcs`, `row0_knots`, `corner_guard_km`, `ladders`
- `[clean]`: `openings`, `closures`, `fjord_keep`
- `[straits]`: `channels`, `insert`, `block_depth`, `sills`
- `[depth]`: `levels`, `coast_smooth_keep`

## Sources

The layout of a polar cap joined to a latitude-longitude band follows the LLC grids of MITgcm (Forget et al., 2015,
doi:10.5194/gmd-8-3071-2015). The data are GEBCO 2024 (GEBCO Compilation Group) and GSHHG 2.3.7 (Wessel and Smith).
