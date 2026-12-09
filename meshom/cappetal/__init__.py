"""Cap-and-petals meshes for FESOM3: a uniform quad cap over the Arctic, joined by a smoothed collar to a global
Mercator band of quads, two band densities joined by a ladder of triangles, a wet mask from the GSHHS coastline,
cleaning rules for straits and fjords, strait channels and insert blocks, and node depth from GEBCO.

A cube-sphere-like polar face joined to a latitude-longitude band is the layout of the LLC grids of MITgcm (Forget et
al., 2015, doi:10.5194/gmd-8-3071-2015).

Modules: cap (the cap, the collar and their smoother), band (the band, the ladder), lattice (the all-cell lattice of
a config), cells, wetmask, clean, depth, checks, pipeline (the FESOM3 mesh folder), straits (channels, blocks, sills),
build (a mesh from its config), config. Command line: python -m meshom.cappetal (see __main__).
"""
