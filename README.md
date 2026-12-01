# etchAnalyzer

Compares pre-etch and post-etch SEM images of every test structure (TGAP, DTGAP, TTGAP, UL, ETE, TETE, FLG,
TCL) on every wafer (W1–W9).
- Segment:  U-Net footprint masks (everything inside the outer edge of a structure's bright edge band)
- Measure:  each structure's critical dimensions, **Width** and **Gap**, as the layouts of Lau et al. (IEEE TSM
  38(3), 2025, Fig. 2) define them, at the bottom of the sidewalls (the outer edge of the footprint)
- Quantify: change of both through etch
- Check:    against Hitachi's CD-SEM values: pre-etch for every structure, post-etch for TGAP

A **run** is one structure on one wafer: 72 runs, about 180 pre-etch sites each, paired with their post-etch images.

## Where to put input data

Put the data folders next to `etchAnalyzer`, unzipped, as delivered:

```
<folder>/
├── etchAnalyzer/
├── 02_HitachiRun02_9waferProcess_preEtch/
│   ├── <S>/<S>_Part1|2/<date>_<time>_<nn>-<S>_Jan20_W<n>/          pre-etch images, every structure S
│   └── MSRfiles/CornellCorrectedData23Jan20/<same name>.msr         Hitachi, pre-etch
└── 03_HitachiRun03_9waferProcess-postETCH/
    ├── <S>/<date>_<time>_<nn>-<S>_Mar20_W<n>[P1]/                   post-etch images
    └── TGAP/MSR file/<same name>.msr                                Hitachi, post-etch (TGAP only)
```
Images are read in place, never copied or changed. Runs are found by folder name; other locations go at the top
of `src/config.py`.

## Run
Once, from `<folder>`:

```bash
python3 -m venv etchAnalyzer/.venv
```

```bash
etchAnalyzer/.venv/bin/pip install -r etchAnalyzer/requirements.txt
```

Then:

```bash
etchAnalyzer/.venv/bin/python -I etchAnalyzer/src/run.py
```

runs every step whose output is missing. `run.py analyze -s TGAP ETE -w 1 2` runs chosen steps on chosen runs;
`--force` runs them again.

## What happens

Everything is written to `<folder>/analysisOutput/etch/`: results to `results/`, a run's working files to
`.work/<S>/W<n>/`, the labels and the model to `.work/labels/` and `.work/model/`.

| Step | Scope | Time | Writes |
|---|---|---|---|
| `pairs` | per run | seconds | `.work/<S>/W<n>/work/sites.csv`, `work/pairs.csv`: each pre-etch site with its post-etch image, both images' scale, and Hitachi's values |
| `labels` | all runs | ~15 min | `.work/labels/`: masks to train the U-Net on, each checked before it is kept; `sheet_<S>.png` to check them by eye |
| `train` | all runs | ~70 min (CPU) | `.work/model/unet.pt`, `train_log.csv`. Skipped while `unet.pt` exists. |
| `analyze` | per run | ~1 min a run (MPS) | `.work/<S>/W<n>/work/masks/`, `metrics.csv` (the 5 paired chips), `check/chip_0_0.png` |
| `postmap` | per run | ~1 min a run | `.work/<S>/W<n>/post_all.csv`: every post-etch image (17 chips; 45 on TGAP W1), reusing analyze's masks |
| `collect` | all runs | seconds | `results/metrics_all.csv`, `results/summary_by_run.csv`; prints the agreement with Hitachi per structure |
| `wafermap` | all runs | seconds | `results/figures/wafermap_<S>.png`, `results/wafermap_by_chip.csv`: each chip's Δ deviation from its wafer mean (5 paired chips, large-block style) |

A default run does every step whose output is missing, and redoes the later steps of a run (and collect, wafermap)
when one of its steps was redone. `--force` redoes everything; postmap then segments every post-etch image again
instead of reusing masks from an earlier run.

`hitachimap`, `overview`, `summarize`, and `spatial` are optional and run only when explicitly named.

## What Width and Gap are

The structures are raised lines (Hitachi's recipes call them `Line`), so the footprint's edge is the bottom of the
sidewalls. Pre-etch the edge shows as a thin bright ring and its outer half-height is that bottom. After etch the
sidewalls slope and make a bright band tens of nm wide; its bottom is the band's foot, 15 % of the way up from the
level beside it (`labels.post_foot`; for TCL `labels.tcl_outer_line`). Beside an open area that level is the
background; in a narrow gap or space it is lowered toward the gap's own, darker floor. Hitachi's post-etch TGAP
values sit there too. Width change is therefore bottom (post-etch Si) minus bottom (pre-etch resist).

| Structure | Width | Gap |
|---|---|---|
| TGAP, DTGAP, TTGAP | the vertical trace, over its straight part | each horizontal trace's tip to the vertical trace, along its centre line; mean over the traces |
| UL | the tongue | the tongue's tip to the U's bottom |
| ETE, TETE | the lines, over their straight parts | tip to tip along each pair's centre line; mean over the pairs |
| FLG | the central line, in the top quarter of the image | — |
| TCL | the outermost L line, in the upper part of its vertical leg (pre-etch, where it is cut by the image edge in cols 4-6: the next line) | — |

A site's scale comes from the field of view in its `cond.txt`: most images are 2.0 µm wide (3.91 nm per pixel),
but TETE pre-etch and a third of UL pre-etch are 2.7 µm, and TTGAP pre-etch 2.00–2.05 µm.

Grid column 1 holds the narrowest designs, which are not resolved in the multi-line structures: neighbouring lines
merge into one block. Such sites are flagged `merged`; for ETE, TETE and TCL their Width is then a block's and is
left out. A Gap closed by a neck is 0, flagged `connected`, and left out of the summaries, as the paper does.

## How the labels are made

No single classical rule segments every structure: the dark haze between close pre-etch lines joins them, and TCL's
lines fill most of the field. Three sources can label an image (`labels.py`): the classical rule, a ridge filter on
the thin bright edge rings of pre-etch lines (haze has none), and the U-Net trained on TGAP alone. For each
structure and kind they are tried in an order chosen against Hitachi, and the first mask that passes QC is kept:
the structure's recipe can measure it, its lines are not merged (outside column 1), and, pre-etch, its Width and
Gap are within max(15 nm, 8 %) and max(25 nm, 10 %) of Hitachi's. Wafer 9 is labelled but never trained on, so
Hitachi's values there check the whole chain independently.

## Outputs

Columns in `metrics.csv` / `metrics_all.csv`:
- **`structure`, `wafer`, `chip`, `grid_col`, `grid_row`:** the site.
- **`pre_nm_per_px`, `post_nm_per_px`:** each image's scale.
- **`pre_ok` / `post_ok`, `*_why`:** whether the mask could be measured, and why not.
- **`pre_connected` / `post_connected`:** a neck closes the Gap (Gap is 0).
- **`pre_merged` / `post_merged`:** fewer lines than the layout has (unresolved, or joined).
- **`pre_width`, `post_width`, `d_width`; `pre_gap`, `post_gap`, `d_gap`:** before, after, change (nm).
- **`hitachi_pre_width`, `hitachi_pre_gap`, `hitachi_post_width`, `hitachi_post_gap`:** Hitachi's values.

`summary_by_run.csv` holds, per structure and wafer, how many sites count, the mean and SD of each quantity, and
the agreement with Hitachi (offset, SD, r).

## Data extraction interface

`src/extract.py` provides a programmatic interface for querying critical dimensions:

```python
from extract import get_cd, get_width, get_gap

# Single cell: TGAP, wafer 1, chip (0,0), row 4, col 4
result = get_cd("TGAP", wafer=1, chip="0,0", row=4, col=4)
# Returns: {"pre_width": 257.7, "post_width": 527.3, "d_width": 269.7,
#           "pre_gap": 367.0, "post_gap": 214.8, "d_gap": -152.2, ...}

# All cells of one chip
results = get_cd("TGAP", wafer=1, chip="0,0")

# Convenience functions (like the result tables, they leave out merged blocks' Widths and connected Gaps)
width = get_width("TGAP", 1, chip="0,0", row=4, col=4, stage="delta")  # single value
gaps = get_gap("TGAP", 1, chip="0,0", stage="delta")  # list of values
```

Command line:
```bash
python extract.py TGAP 1                        # all TGAP W1 data
python extract.py TGAP 1 --chip "0,0"           # center chip
python extract.py TGAP 1 --chip "0,0" -r 4 -c 4 # one cell
python extract.py TGAP 1 --limit 5 --ok-only    # first 5 OK sites
python extract.py TGAP 1 -f d_width d_gap       # only these fields
python extract.py TGAP 1 --json                 # JSON output
```
