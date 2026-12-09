"""The TOML config of a cap-and-petals mesh (docs/examples/cap_petals_*.toml). Loading needs no numpy, so the command
line can set the BLAS threads before numpy starts."""
import tomllib
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "cappetal"


def load(path) -> dict:
    """The config as a dict; [data] paths with ~ expanded; `_path` = the config file."""
    p = Path(path).expanduser().resolve()
    cfg = tomllib.loads(p.read_text())
    cfg["_path"] = str(p)
    for k in ("gebco", "gshhs_dir", "cache_dir", "lattice_file"):
        v = cfg["data"].get(k)
        if v:
            cfg["data"][k] = str(Path(v).expanduser())
    return cfg


def openings_path(cfg) -> Path:
    """[clean] openings: a file name in meshom/data/cappetal, or a path."""
    p = Path(cfg["clean"]["openings"]).expanduser()
    return p if p.is_absolute() or p.exists() else DATA / p
