# Cap and petals — a quad cap over the Arctic joined to a global Mercator band (`meshom.cappetal`)

Code: `meshom/cappetal/` (`cap.py`, `band.py`, `lattice.py`, `wetmask.py`, `clean.py`, `depth.py`, `pipeline.py`,
`build.py`, `straits/`); configs `docs/examples/cap_petals_{shift,centre}_{mb,bd,bs}.toml`; small inputs
`meshom/data/cappetal/`; tests `tests/test_cappetal.py`. How to rebuild the meshes: the cap-petals topic of [`AGENTS.md`](../../AGENTS.md).
Decisions K1–K32 in [`docs/decisions.md`](../decisions.md#14-cap-and-petals-meshes-meshomcappetal).

A cap-and-petals mesh is a FESOM3 mesh of quads almost everywhere:

- a **band** of Mercator quads round the globe from 79 S, 1440 columns (1/4 deg) in the south and 4320 columns
  (1/12 deg) in the north;
- one **ladder** of triangles per join between the two band densities (k = 3: three fine columns per coarse column);
- a **cap**: one square block of quads over the Arctic, uniform in the Lambert azimuthal plane of its centre;
- a **collar** of quads between the band's top row and the cap's outline, its rows graded from the band's cell to the
  cap's.

The cap's four corners are the only irregular nodes of the quad part (three quads meet there). A cube-sphere-like
polar face joined to a latitude-longitude band is the layout of the LLC grids of MITgcm (Forget et al., 2015,
doi:10.5194/gmd-8-3071-2015). Here there is one polar face, the band is the global Mercator band, and the collar
between them is smoothed.

## Two layouts

| | Centre (CPC025) | Shift (CPS025) |
|---|---|---|
| cap | centred on the pole; corners at 65 N on 128 W + 90 k | centred at 83.2 N 2 W, half-side 24.5 deg, turned so that its corners lie nearest to (158 W, 61 N), (63 W, 52 N), (15 E, 49 N), (98 E, 57 N) |
| join of band and collar | ring: the band's top row (60 N) is the collar's row 0 | basin: row 0 lies on two arcs of band rows over water (Atlantic 72 W – 1 E on the row nearest 46 N; Pacific 133.5 E – 123 W on the row nearest 56 N); between the arcs, over land, row 0 follows a smoothstep through given points and the band ends below it |
| ladder | one periodic strip from the coarse row below 56 N to the fine row above 59.9 N | one strip per arc, cut from the periodic strip; between the arcs the coarse band reaches up to just below row 0 (0.15 deg at least) and the gaps stay holes on land |
| `[lattice] layout` | `"centre"` | `"shift"` |

Each layout has three variants. They differ only in how the Black Sea straits are built (see [Straits](#straits)):

- **MB**: the Sea of Marmara as a structured basin with two 2-lane transitions (`straits/basin.py`);
- **BD**: the Dardanelles, Marmara and the Bosphorus as one 2-lane block, the boa (`straits/boa.py`), deep target;
- **BS**: the boa of BD with its channel at the shallow target. Same `nod2d.out` and `elem2d.out` as BD.

## The lattice: band, collar and cap

The all-cell lattice holds every cell, land and water, before any wet mask (`lattice.build`, saved by
`lattice.save` as an npz file).

**Index space.** The band and the collar form one block of N columns, periodic in longitude: column i is the meridian
lon0 + i 360 / N. Rows go from the band top down to the south row:

- the band's rows are Mercator rows (d phi = d lambda cos phi);
- the collar's rows run from row 0 (the band top) up to row K (the cap's outline).

The cap is a block of (My + 1) x (Mx + 1) nodes. Its outline, walked counter-clockwise from corner 0, is the collar's
top row node for node, so N = 2 (Mx + My).

**Cap.** A Cartesian grid in the Lambert azimuthal plane of the cap's centre (`cap.cap_cartesian`).

**Collar start.** Curved spokes from the outline to row 0: cubic Hermite curves in the stereographic plane of the cap's
centre, normal to the outline at the cap and along the meridian at the band.

**Smoothing** (`cap.smooth_joint`). Collar and cap are smoothed jointly by L-BFGS in the stereographic plane, which is
conformal, so the shape measure is the sphere's. The energy has two terms, and only row 0 is fixed:

- the Winslow functional: the sum over cell corners of w (|e1|² + |e2|²) / (2 det(e1, e2));
- plus `size_weight` times a size term toward sphere-area targets.

The weight w makes a "land cushion":

- w = `wet_weight` (10) on wet cells and 1 on land, so the land absorbs the distortion;
- the wet set is a 0.05-deg raster of GSHHS `i` land (levels 1, 5 and 6), dilated by 2 x `wet_blur_km` and then
  blurred by `wet_blur_km` (50 km);
- the Shift layout also keeps the free cap corners 165 km from the coast with a guard term (`corner_guard_km`).

Each stage runs two passes, the second with the weights refreshed on the moved cells (at most 500 iterations when
the stage is warm-started).

**Stages.** The smoothing runs at N = 720, 1440 and 4320 band columns (`[lattice] n_cols`), each stage warm-started
from the one before. The last stage is the fine lattice; the coarse band is every third column and row of it.

**Ladder** (`band.two_density`, `band.basin_mesh`). The coarse band joins the fine band through the ladder of
`meshom.orca.ladder` (rows, topology and relaxation used as they are), in fine index space, sampled by a cubic map. If
a ladder element comes out non-convex where land squeezes the cells, the Centre layout resamples the ladder bilinearly
instead.

| all-cell lattice | nodes | triangles (ladder) | quads |
|---|---|---|---|
| Centre | 3,614,401 | 2,880 | 3,612,240 |
| Shift | 3,289,321 | 1,412 | 3,286,223 |

## Wet mask (`wetmask.py`)

1. A cell is land if GSHHS `f` land covers more than half of its area. Land here is level 1 (continents and islands;
   lakes count as land) plus level 5 (Antarctica to the ice front, as GEBCO's ice-surface grid).
2. A GSHHS polygon (an island) whose area is at least 0.25 of the area of the cell it covers most keeps that cell as
   land, even below half land. Smaller islands go under water.

The land fraction is an area fraction on the sphere, and pole-safe:

- 16 x 16 points of the cell's bilinear map, weighted by the map's area density;
- each point labelled by an exact point-in-polygon test, with a 0.05-deg tile index;
- a cell with no GSHHS edge near it gets one test at its centre.

The cover of every cell of the lattice (fractions and the polygons covering each cell) is cached in `cache_dir` under
the lattice file's md5. Cells moved by a strait channel and cells of an insert block are measured again on the moved
mesh (`wetmask.patch_cover`).

## Cleaning (`pipeline.mesh_folder`, `clean.py`)

In this order:

1. **Named closures and openings.**
   - Closures (`[[clean.closures]]`, polygons) make their cells land and frozen: the Oresund at the Drogden sill, the
     Strait of Magellan at its First Narrows, and in Shift the St. Lawrence estuary's head below Quebec.
   - The channels' and blocks' cells are wet and pinned; their core land is frozen.
   - The named openings (`meshom/data/cappetal/openings_*.json`: a lost water body joined by its cheapest chain of
     cells, or a strait widened to two cells) are made wet and pinned, with a depth cap where given.
2. **Passage rule** (`clean.widen_passages`). Every through-passage narrower than two cells is widened by the cell
   with the least land beside it (then the deepest). A small island (at most 4 cells) at a neck may go under water:
   - when both banks are small, the one with the smaller GSHHS polygon area goes;
   - after 6 rounds, a neck still round a protected small island drowns it.
3. **Tail trim and clean-up**, repeated until neither changes the mask, 6 rounds at most:
   - the trim removes one-cell dead-end tails and pockets of at most 6 cells hanging on one-cell necks;
   - the clean-up (`meshom.orca.mesh.fesom_cleanup`) removes elements with fewer than two edge neighbours, as
     FESOM2's mesh generator fesom2_mesh_gen does (D. Sein, AWI), splits pinch nodes and keeps only the largest sea.
4. **Fjord rule** (`clean.fjord_rule`):
   - Narrow dead-end systems ending in wide bodies of at most 30 cells are removed. A removed piece above 2000 km² is
     put back whole.
   - **One-cell strip rule.** No channel and no dead end one cell wide is left:
     - a dead end goes with its pocket (pocket at most 2000 km²);
     - a ring round an island, a passage with another way round, and an isolated strip are closed;
     - a strip holding a named cell stays;
     - the closures are then checked together: a piece of the main sea they cut off that is above 2000 km² or holds
       a named cell gets its first adjacent closure back.
   - **Neck guard.** A one-cell neck that the loop made (none within 20 km of a neck the mask already had) gets back
     the removed cells within 1.5 cell sizes of its path (3 or 5 if none is that near), pinned. The loop then reruns,
     5 rounds at most.
   - `[[clean.fjord_keep]]` polygons protect their cells (the St. Lawrence estuary in Shift).

## Depth (`depth.py`, `pipeline.mesh_folder`)

1. Node depth from GEBCO 2024 (ice-surface grid): the mean of GEBCO's ocean pixels in the node's lon-lat box, of
   half-width 2 x half the node's mean edge length. A node with no ocean pixel in its box takes the floor. Every node
   is then raised to the floor: the depth of 4 levels of CORE2, at least 10 m.
2. The insert block's depth (the boa's or the basin's first step) before the smoothing, so the host nodes at its
   mouths are not averaged with land. The host lattice's channels (Gibraltar, Bab el Mandeb) get their depth only
   after the smoothing (step 5).
3. Volume-conserving smoothing, 4 passes (`meshom.bathymetry.depth_policy`).
4. **Graded coastal smoothing** (`depth.coast_smooth_depth`), volume-conserving:
   - only nodes shallower than 500 m are smoothed;
   - passes (5, 4, 3, 3, 2, 2, 1, 1): pass k smooths the nodes within k edge steps of the mesh coast;
   - nodes in `[[depth.coast_smooth_keep]]` boxes are left out (Tsugaru, Sunda).
5. The channels' depth (Gibraltar, Bab el Mandeb), then the block's and the sills' (below); the openings' depth
   caps; the floor.

## Straits

**Channels of the host lattice** (`straits/channel.py`; `[straits] channels`: Gibraltar, Bab el Mandeb).

- The host rows entering the strait are squeezed into `lanes` (3) narrow rows and fan out again. Only node positions
  move; the topology stays the host's.
- Gibraltar: 3 lanes over 24 km on 35.96 N. Bab el Mandeb: 3 lanes over 27 km, north-south along a tilted axis.
- Depth: the inner lines take GEBCO's local bottleneck per host column span, and a two-span crest takes the strait's
  sill. The bank lines take the floor.

**Insert block** (`straits/insert.py`; `[straits] insert`).

- The host cells along the path are erased and replaced by one structured block of 2 lanes. The block conforms to the
  host on 3 host nodes at each mouth: no hanging nodes, no triangles.
- Host nodes move only in a C² bump round each mouth (the pinch).

The two blocks:

- the **boa** (`"boa"`): Aegean to Black Sea in one block, its axis one hook (a convex turn at 40.7 N, then straight
  north into the Bosphorus). Widths: the Dardanelles 8.8 km, the Bosphorus 4.4 km, Marmara 14 km.
  - Deep target: GEBCO's local sills on the narrows and Marmara's real cross-section on the wide part.
  - Shallow target (`block_depth = "shallow"`): the narrows, ramps and Marmara at 30 m.
- the **basin** (`"basin"`): Marmara as a block between the real coasts, its volume scaled to GEBCO's volume of the
  sea, with straight 2-lane transitions to the Dardanelles and the Bosphorus.

Both close the Kerch Strait, so the Sea of Azov is left out.

**Sills** (`straits/sill.py`; `[straits] sills`: 11 straits).

The sill S is GEBCO's deepest bottleneck between a source and a sink box in the strait's window. The mesh then gets
S on FESOM3's levels:

- **deepen:** the cheapest edge-connected path of wet elements between the boxes, closed by a 2 x 2 block at each end,
  is made at least S deep;
- **crest:** the wet nodes within 1.5 cells of the sill point along the strait's axis (and at most the strait's width
  plus 4 cells across) are capped at S.

## Output

`build` writes a folder:

- `fesom/` with `nod2d.out`, `elem2d.out`, `aux3d.out` (FESOM3, CORE2 levels);
- the mesh and its ids in the lattice (`raw.npz`), the node depth, zones, openings, widened, trimmed and fjord masks;
- the GSHHS mask of every lattice cell (`gshhs_mask.npz`), the channels' lattices, the block's record;
- `README.txt` (every rule and count), `READY.txt` (md5s), `write_checks.json` (FESOM3 checks), `build.json`.

| mesh | nodes | elements |
|---|---|---|
| Shift MB | 1,806,960 | 1,781,821 |
| Shift BD, BS | 1,806,864 | 1,781,736 |
| Centre MB | 2,061,627 | 2,033,826 |
| Centre BD, BS | 2,061,532 | 2,033,742 |

## Reproducibility

- The L-BFGS path of the smoother depends on the order of its sums:
  - the joint kernel's chunk count per stage (`[lattice] chunks`; 1 = serial);
  - the OpenBLAS thread count (`[lattice] blas_threads`: the dot products of the line search on vectors over 10 000
    long).
- A lattice made again is bit-identical only with the same settings and the same OpenBLAS build. Elsewhere it is
  equivalent: nodes within a small fraction of a cell, the same counts and topology.
- The build itself runs with one OpenBLAS thread (`meshom.cappetal.__main__.BUILD_BLAS_THREADS`).
- The meshes are reproduced bit for bit from the shipped lattice files (the cap-petals topic of `AGENTS.md`).
