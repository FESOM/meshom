"""Cap-and-petals meshes from a config (docs/examples/cap_petals_*.toml).

usage:
  python -m meshom.cappetal lattice CONFIG          the all-cell lattice (cache_dir/lattice_<layout>_<key>.npz, key:
                                                   md5 of the [lattice] table) and its GSHHS cover into [data]
                                                   cache_dir (with [data] lattice_file set: only that lattice's cover)
  python -m meshom.cappetal build CONFIG OUT_DIR    the FESOM3 mesh folder (makes the cover first if it is missing)

The OpenBLAS thread count is set before numpy starts: [lattice] blas_threads for the lattice step, BUILD_BLAS_THREADS
for the build (the L-BFGS line search and other long dot products round differently with another count).
"""
import os
import sys

BUILD_BLAS_THREADS = 1


def openblas_threads():
    """OpenBLAS's live thread count (the library numpy loaded, found in the environment's lib folder), or None."""
    import ctypes
    for name in ("libopenblas.so.0", "libblas.so.3", "libopenblas.dylib"):
        p = os.path.join(sys.prefix, "lib", name)
        if os.path.exists(p):
            try:
                return int(ctypes.CDLL(p).openblas_get_num_threads())
            except (OSError, AttributeError):
                return None
    return None


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] not in ("lattice", "build") or len(argv) != (2 if argv[0] == "lattice" else 3):
        print(__doc__)
        return 2
    from meshom.cappetal import config
    cfg = config.load(argv[1])
    blas = str(int(cfg["lattice"]["blas_threads"]) if argv[0] == "lattice" else BUILD_BLAS_THREADS)
    if "numpy" in sys.modules and os.environ.get("OPENBLAS_NUM_THREADS") != blas:
        print(f"warning: numpy already started; OPENBLAS_NUM_THREADS is not {blas}", flush=True)
    os.environ["OPENBLAS_NUM_THREADS"] = blas
    from meshom.cappetal import build

    def log(msg):
        print(msg, flush=True)
    log(f"OpenBLAS threads: {openblas_threads()} (wanted {blas}; None: not found)")
    if argv[0] == "lattice":
        build.make_lattice(cfg, log)
    else:
        build.build(cfg, argv[2], log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
