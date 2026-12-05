"""Paths and constants. The analyzer only reads the data folders; everything it writes goes under ROOT_OUT.

A run is one structure on one wafer: its pre-etch and post-etch image folders and Hitachi's .msr files.
set_run() points IMAGES, MSR and OUT at one run; the per-run steps (pairs, analyze) read them.
The steps shared by all runs (labels, train, collect, overview) write to ROOT_OUT directly.

Like floAnalyzer, outputs go to analysisOutput/ in the folder holding etchAnalyzer, wherever that is.
"""

import re
from pathlib import Path

ANALYZER = Path(__file__).resolve().parent.parent
PROJECT = ANALYZER.parent
ROOT_OUT = PROJECT / "analysisOutput" / "etch"  # replaced by run.py -o


def hitachi_work(name: str) -> Path:
    """Hitachi research files (recipe, repro, edges, edge_compare): ROOT_OUT/.work/hitachi/<name>."""
    p = ROOT_OUT / ".work" / "hitachi" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


# --- inputs (read only)
PRE_ROOT = PROJECT / "02_HitachiRun02_9waferProcess_preEtch"  # <S>/<S>_Part*/<date>_<time>_<nn>-<S>_Jan20_W<n>/
POST_ROOT = PROJECT / "03_HitachiRun03_9waferProcess-postETCH"  # <S>/<date>_<time>_<nn>-<S>_Mar20_W<n>[P1]/
PRE_MSR_DIR = PRE_ROOT / "MSRfiles/CornellCorrectedData23Jan20"  # Hitachi, pre-etch: every structure and wafer
POST_MSR_DIR = {"TGAP": POST_ROOT / "TGAP/MSR file"}  # Hitachi, post-etch: TGAP only

STRUCTURES = ["TGAP", "DTGAP", "TTGAP", "UL", "ETE", "TETE", "FLG", "TCL"]
WAFERS = list(range(1, 10))

# --- geometry
PX = 512  # images are 512 x 512; the field of view (um) is read from each image's cond.txt
CELL_PITCH_UM = 50  # test cells on a chip: 6 x 6 grid
GRID = [1, 2, 3, 4, 5, 6]  # grid column and row numbers, counted from the smallest chip coordinate

# --- U-Net
HOLDOUT_WAFER = 9  # held out of training, to measure agreement on unseen wafers

# --- set by run.py: --force re-segments every mask, including those of an earlier run (postmap reuses a mask only
# if it was written by this process, e.g. by analyze just before, or if FORCE is off)
FORCE = False
STARTED = __import__("time").time()

# --- the current run, set by set_run()
STRUCTURE: str = ""
WAFER: int = 0
IMAGES: dict[str, Path] = {}  # "pre"/"post" -> image folder (unzipped): *-02MS.tif, each with *-02MS.tif_cnd/cond.txt
MSR: dict[str, Path | None] = {}  # "pre"/"post" -> Hitachi .msr, or None
OUT = ROOT_OUT

_RUN_NAME = re.compile(r"^\d{8}_\d{6}_\d{2}-(?P<s>[A-Z]+)_(?:Jan|Mar)20_W(?P<w>\d)(?:P\d)?$")


def find_runs() -> dict[tuple[str, int], dict[str, Path]]:
    """(structure, wafer) -> {"pre": folder, "post": folder} for every run whose two folders exist."""
    found: dict[tuple[str, int], dict[str, Path]] = {}
    for kind, pattern in (("pre", "*/*/*"), ("post", "*/*")):
        root = PRE_ROOT if kind == "pre" else POST_ROOT
        for d in root.glob(pattern):
            m = _RUN_NAME.match(d.name)
            if d.is_dir() and m and m["s"] in STRUCTURES:
                found.setdefault((m["s"], int(m["w"])), {})[kind] = d
    return {k: v for k, v in sorted(found.items()) if len(v) == 2}


def _msr(kind: str, folder: Path) -> Path | None:
    if kind == "pre":
        cor = PRE_MSR_DIR / f"{folder.name}_COR.msr"  # a corrected file, where Hitachi made one, wins
        path = cor if cor.exists() else PRE_MSR_DIR / f"{folder.name}.msr"
    else:
        d = POST_MSR_DIR.get(folder.name.split("-", 1)[1].split("_")[0])
        path = d / f"{folder.name}.msr" if d else None
    return path if path and path.exists() else None


def set_run(structure: str, wafer: int, runs: dict | None = None) -> None:
    global STRUCTURE, WAFER, IMAGES, MSR, OUT
    runs = runs or find_runs()
    STRUCTURE, WAFER = structure, wafer
    IMAGES = runs[(structure, wafer)]
    MSR = {k: _msr(k, IMAGES[k]) for k in ("pre", "post")}
    OUT = ROOT_OUT / ".work" / structure / f"W{wafer}"


def image(kind: str, name: str, folder: Path | None = None) -> Path:
    """Path of an input image; kind is "pre" or "post", name e.g. "E04_M0002-02MS"."""
    return (folder or IMAGES[kind]) / f"{name}.tif"


def out(*parts: str) -> Path:
    p = OUT.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def root_out(*parts: str) -> Path:
    p = ROOT_OUT.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
