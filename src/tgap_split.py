"""Debug interface: TGAP in the style of hitachi_wafer_<w>.png, with and without the post-etch sidewall bands.

Two rows of four wafer maps (one wafer per figure):
  row 1, with the outer wall:    dWidth, Post Width, dGap, Post Gap
  row 2, without the outer wall: dWidth*, Post Width*, dGap*, Post Gap*
Each map holds the five chips measured before and after etch (centre and arms). The number in a chip is its raw
value (nm) and the chip's colour is that same value on the map's own [min, max] colour bar (red positive, blue
negative); the mean of the five is written under the map.

With the outer wall: the measured post_width / post_gap (foot of the sidewall) and their change from pre-etch.
Without: post_width - left band - right band (top CD), post_gap + V's left band + H tip's band (top gap), and the
change of those from pre-etch. Bands: bright sidewall, foot to the inner half-height edge.

Usage (from the folder holding etchAnalyzer):
  etchAnalyzer/.venv/bin/python -I etchAnalyzer/src/tgap_split.py            # W1
  etchAnalyzer/.venv/bin/python -I etchAnalyzer/src/tgap_split.py -w 7       # W7
  etchAnalyzer/.venv/bin/python -I etchAnalyzer/src/tgap_split.py --all      # W1..W9

Writes only new files:
  results/figures/tgap_split_W<w>.png
  results/tgap_split_W<w>.csv
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves the script's folder off sys.path

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tifffile  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

import config  # noqa: E402
import wafermap as wm  # noqa: E402
from summarize import STYLE  # noqa: E402
from wafermap_outerwall import h_tip_wall, v_walls  # noqa: E402

STRUCTURE = "TGAP"
KEEP = ["0,0", "0,5", "0,-5", "4,0", "-4,0"]  # centre and arms, the chips measured both times
BLOCK = (2.8, 2.4)  # dies wide, high: wide enough for a value like +127.7
FONT = 10
TEXT = 10
MIN_CELLS = 5

COLS = [("dW", "ΔWidth"), ("W", "Post Width"), ("dG", "ΔGap"), ("G", "Post Gap")]
ROWS = [("With outer wall", {"dW": "dW", "W": "W", "dG": "dG", "G": "G"}),
        ("Without outer wall", {"dW": "dWn", "W": "Wn", "dG": "dGn", "G": "Gn"})]


def num(x) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def site_values(wafer: int) -> dict[str, dict[str, tuple[float, int]]]:
    """{quantity: {chip: (median over its cells, n)}} for one wafer."""
    config.set_run(STRUCTURE, wafer, config.find_runs())
    rows = list(csv.DictReader(open(config.OUT / "metrics.csv")))
    cache = {}

    def bands(image: str, nm: float):
        if image in cache:
            return cache[image]
        out = None
        path = config.OUT / "work/masks/post" / f"{image}.png"
        if path.exists():
            img = tifffile.imread(config.image("post", image))
            mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) > 127
            v = v_walls(img, mask, nm)
            if v:
                v["tip"] = h_tip_wall(img, mask, nm)
                out = v
        cache[image] = out
        return out

    raw = {k: {} for k in ("dW", "W", "dG", "G", "dWn", "Wn", "dGn", "Gn")}
    for r in rows:
        if r["pre_ok"] != "True" or r["post_ok"] != "True":
            continue
        chip = r["chip"]
        nm = num(r["post_nm_per_px"])
        pre_w, post_w = num(r["pre_width"]), num(r["post_width"])
        pre_g, post_g = num(r["pre_gap"]), num(r["post_gap"])
        b = bands(r["post_image"], nm) if r["post_image"] and np.isfinite(nm) else None
        if np.isfinite(pre_w) and np.isfinite(post_w):
            raw["W"].setdefault(chip, []).append(post_w)
            raw["dW"].setdefault(chip, []).append(post_w - pre_w)
            if b:
                w_net = post_w - b["wall_l"] - b["wall_r"]
                raw["Wn"].setdefault(chip, []).append(w_net)
                raw["dWn"].setdefault(chip, []).append(w_net - pre_w)
        if (r["pre_connected"] == "False" and r["post_connected"] == "False"
                and np.isfinite(pre_g) and np.isfinite(post_g)):
            raw["G"].setdefault(chip, []).append(post_g)
            raw["dG"].setdefault(chip, []).append(post_g - pre_g)
            if b and b.get("tip"):
                g_net = post_g + b["wall_l"] + b["tip"]
                raw["Gn"].setdefault(chip, []).append(g_net)
                raw["dGn"].setdefault(chip, []).append(g_net - pre_g)
    out = {}
    for k, by_chip in raw.items():
        out[k] = {c: (float(np.median(v)), len(v)) for c, v in by_chip.items() if len(v) >= MIN_CELLS}
    return out


def draw(ax, vals, mean, cmap, norm, signed: bool) -> None:
    """Reference-style wafer map, with raw value in each chip and deviation colour."""
    disc = Circle((0, 0), wm.WAFER_R, facecolor="#fafaf8", edgecolor="#8c8c8c", lw=0.7, zorder=1)
    ax.add_patch(disc)
    for xy in (([-wm.WAFER_R, wm.WAFER_R], [0, 0]), ([0, 0], [-wm.WAFER_R, wm.WAFER_R])):
        ax.plot(*xy, color="#e4e4e0", lw=0.5, zorder=2)
    use_int = bool(vals) and all(abs(v) > 100 for v, _ in vals.values())
    for c, (v, n) in vals.items():
        x, y = wm.die_xy(c)
        rgba = cmap(norm(v - mean))
        bw, bh = wm.DIE[0] * BLOCK[0], wm.DIE[1] * BLOCK[1]
        ax.add_patch(Rectangle((x - bw / 2, y - bh / 2), bw, bh, facecolor=rgba, edgecolor=wm.INK, lw=0.45,
                               zorder=3))
        dark = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2] < 0.52
        if use_int:
            txt = f"{v:+.0f}" if signed else f"{v:.0f}"
        else:
            txt = f"{v:+.1f}" if signed else f"{v:.1f}"
        ax.text(x, y, txt.replace("-", "−"), ha="center", va="center", fontsize=FONT,
                color="white" if dark else wm.INK, zorder=4)
    ax.set_xlim(-wm.WAFER_R - 1, wm.WAFER_R + 1)
    ax.set_ylim(-wm.WAFER_R - 1, wm.WAFER_R + 1)
    ax.set_aspect("equal")
    ax.axis("off")


def figure(wafer: int, values: dict, out_png: Path, out_csv: Path) -> None:
    plt.rcParams.update(STYLE)
    maps, means = {}, {}
    for row_label, keys in ROWS:
        for base, _ in COLS:
            q = keys[base]
            vals = {c: values[q][c] for c in KEEP if c in values[q]}
            mean = float(np.mean([v for v, _ in vals.values()])) if vals else np.nan
            maps[q], means[q] = vals, mean

    fig = plt.figure(figsize=(2.45 * 4 + 1.6, 2.75 * 2 + 1.0), layout="constrained")
    gs = fig.add_gridspec(2, 8, width_ratios=[1, 0.05] * 4, wspace=0.04, hspace=0.14)
    for i, (row_label, keys) in enumerate(ROWS):
        first = None
        for j, (base, label) in enumerate(COLS):
            ax = fig.add_subplot(gs[i, 2 * j])
            first = first or ax
            q = keys[base]
            vals = maps[q]
            # the block's colour is its own raw value (the number written in it), on this map's own [min, max]:
            # red positive, blue negative, stronger = further from 0, so colour and number always agree
            raw = [v for v, _ in vals.values()]
            lo, hi = (min(raw), max(raw)) if raw else (-1.0, 1.0)
            cmap, norm = wm.zero_anchored_cmap(lo, hi)  # 5 values: plain linear
            draw(ax, vals, 0.0, cmap, norm, signed=(base in ("dW", "dG")))
            ax.set_title(f"{label}{'*' if i == 1 else ''}", fontsize=TEXT + 3, pad=5)
            mean = means[q]
            mtxt = "no data" if not np.isfinite(mean) else f"mean = {mean:.0f} nm".replace("-", "−")
            ax.text(0.5, -0.02, mtxt, transform=ax.transAxes, ha="center", va="top", fontsize=TEXT, color=wm.INK)
            if raw:
                wm.colorbar_minmax(fig, fig.add_subplot(gs[i, 2 * j + 1]), cmap, norm, lo, hi, "", is_cax=True,
                                   signed=(base in ("dW", "dG")))
        first.text(-0.07, 0.5, row_label, transform=first.transAxes, rotation=90, ha="right", va="center",
                   fontsize=TEXT + 1)
    fig.suptitle(f"{STRUCTURE} W{wafer}", fontsize=TEXT + 12, fontweight="bold")
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["quantity", "chip", "value_nm", "wafer_mean_nm", "deviation_nm", "n_cells"])
        for row_label, keys in ROWS:
            for base, _ in COLS:
                q = keys[base]
                for c in KEEP:
                    if c in values[q]:
                        v, n = values[q][c]
                        w.writerow([f"{base}{'*' if row_label.startswith('Without') else ''}", c, f"{v:.2f}",
                                    f"{means[q]:.2f}", f"{v - means[q]:.2f}", n])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-w", "--wafer", type=int, choices=config.WAFERS, default=1, help="wafer (default 1)")
    ap.add_argument("--all", action="store_true", help="every wafer")
    args = ap.parse_args()
    wafers = config.WAFERS if args.all else [args.wafer]
    for w in wafers:
        values = site_values(w)
        out_png = config.root_out("results", "figures", f"tgap_split_W{w}.png")
        out_csv = config.root_out("results", f"tgap_split_W{w}.csv")
        figure(w, values, out_png, out_csv)
        print(f"tgap_split: W{w}: {out_png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
