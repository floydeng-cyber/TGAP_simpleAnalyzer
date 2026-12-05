"""Diagnostic PNGs: a measurement JPG with Hitachi's markers and our mask edges, and the profile with both.

Left: the JPG crop around the measurement box. Hitachi's per-sub-box edges (the tick markers) are red (left) and
cyan (right) dots, our mask's edges on the same sub-box rows (hitachi_compare.our_edges) yellow (left) and orange
(right). Right: the mean profile over the box rows of the site's -02MS.tif (no overlay) with Hitachi's edges
(solid red / cyan) and ours (dashed yellow / orange) and their levels.
Sites come from .work/hitachi/hitachi_edge_compare.csv: the ones whose ours - stored CD is nearest to the group's median
(`--which median`) or the largest (`--which worst`). `python hitachi_diag.py -s TETE -k post -q width -O 0 -n 2`.
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves the script's folder off sys.path

import config  # noqa: E402
import hitachi_compare as hc  # noqa: E402
import hitachi_edges as he  # noqa: E402
import hitachi_repro as hr  # noqa: E402


def draw(r, folders, tifs, out: Path, title_extra=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    S, W, kind = r["structure"], r["wafer"], r["kind"]
    key = (r["chip"], r["grid_col"], r["grid_row"])
    stem = tifs[(S, W, kind, *key)]
    folder = folders[(S, int(W))][kind]
    im = cv2.imread(str(he.jpg_path(r, folder)), 0)
    tif = cv2.imread(str(folder / (stem + ".tif")), 0)
    mask = cv2.imread(str(config.ROOT_OUT / ".work" / S / f"W{W}" / "work/masks" / kind / f"{stem}.png"), 0) > 0
    mk = he.read_markers(r, im)
    if mk["xy"]:
        im, tif, mask = im.T, tif.T, mask.T
    px = float(r["field_um"]) * 1000 / 512
    pt = int(float(r["sum_lines_point"]))
    types = hc.edge_types(r)
    oL, oR = hc.our_edges(mask, mk, pt, types)
    ys, L, R = mk["ys"], mk["L"], mk["R"]
    keep = np.ones(len(L), bool)
    xs = np.concatenate([L, R, oL[~np.isnan(oL)], oR[~np.isnan(oR)]])
    x0, x1 = int(xs.min()) - 45, int(xs.max()) + 46
    x0, x1 = max(x0, 0), min(x1, im.shape[1])
    y0, y1 = max(int(ys.min()) - 30, 0), min(int(ys.max()) + 31, im.shape[0])
    fig, ax = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1, 1.25]})
    ax[0].imshow(tif[y0:y1, x0:x1], cmap="gray", extent=(x0 - .5, x1 - .5, y1 - .5, y0 - .5), vmin=np.percentile(tif, 1), vmax=np.percentile(tif, 99.5))
    ax[0].contour(np.arange(x0, x1), np.arange(y0, y1), mask[y0:y1, x0:x1].astype(float), [0.5], colors="#e6c200", linewidths=0.7)
    ax[0].plot(L, ys, ".", c="red", ms=5, label="Hitachi L")
    ax[0].plot(R, ys, ".", c="cyan", ms=5, label="Hitachi R")
    ax[0].plot(oL, ys, "x", c="yellow", ms=4, label="ours L")
    ax[0].plot(oR, ys, "x", c="orange", ms=4, label="ours R")
    ax[0].legend(loc="upper right", fontsize=7)
    ax[0].set_title(f"tif of the site (same field), mask contour yellow ({'rows = profile axis x' if not mk['xy'] else 'transposed: profile axis x'})", fontsize=8)
    sl = int(float(r["sum_lines"]))
    rows = slice(max(int(mk["cy"] - sl / 2), 0), min(int(mk["cy"] + sl / 2) + 1, im.shape[0]))
    ptif = hr.smooth(tif[rows, x0:x1].astype(float).mean(0))
    pjpg = hr.smooth(hr.sub_profiles(im, im >= hr.OVERLAY, mk["cx"], mk["cy"], sl, pt, max(int(r["meas_point"]), 2), x0, x1).mean(0))
    xx = np.arange(x0, x1)
    ax[1].plot(xx, ptif, "k", lw=1.4, label="tif (mean over box rows)")
    ax[1].plot(xx, pjpg, c="0.55", lw=1, label="JPG (overlay interpolated)")
    for xv, c, ls in ((np.mean(L), "red", "-"), (np.mean(R), "cyan", "-"), (np.nanmean(oL), "gold", "--"), (np.nanmean(oR), "orange", "--")):
        ax[1].axvline(xv, c=c, ls=ls, lw=1.6)
    ax[1].set_xlabel(f"x px (1 px = {px:.2f} nm)")
    ax[1].legend(fontsize=8, loc="upper right")
    d = r
    ax[1].set_title(f"{S} {kind} W{W} chip {r['chip']} ({r['grid_col']},{r['grid_row']}) {r['image']}  {r['quantity']} obj {r['object']} thr {r['threshold'] if 'threshold' in r else r['l_threshold']} %\n"
                    f"Hitachi stored {float(r['value_nm']):.1f}  ours on its rows {np.nanmean(oR - oL) * px:.1f} (mean)  {title_extra}", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=85)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-s", "--structure", required=True)
    ap.add_argument("-k", "--kind", required=True, choices=["pre", "post"])
    ap.add_argument("-q", "--quantity", required=True, choices=["width", "gap"])
    ap.add_argument("-O", "--object", default="0")
    ap.add_argument("-n", type=int, default=2)
    ap.add_argument("--which", default="median", choices=["median", "worst", "random"])
    ap.add_argument("-w", "--wafer")
    ap.add_argument("--csv", default=None)
    ap.add_argument("-d", "--dir", required=True)
    a = ap.parse_args()
    cmp = [d for d in csv.DictReader(open(a.csv or config.hitachi_work("hitachi_edge_compare.csv")))
           if d["structure"] == a.structure and d["kind"] == a.kind and d["quantity"] == a.quantity
           and d["object"] == a.object and d["flag"] == "ok" and (not a.wafer or d["wafer"] == a.wafer)]
    v = np.array([float(d["d_cd_stored_nm"]) for d in cmp])
    if a.which == "median":
        order = np.argsort(np.abs(v - np.median(v)))
    elif a.which == "worst":
        order = np.argsort(-np.abs(v))
    else:
        order = np.random.default_rng(0).permutation(len(v))
    allrows = hr.read_rows()
    tifs = hc.site_masks(allrows)
    byimg = {(r["structure"], r["wafer"], r["kind"], r["image"]): r for r in allrows}
    folders = config.find_runs()
    Path(a.dir).mkdir(parents=True, exist_ok=True)
    for i in order[:a.n]:
        d = cmp[i]
        r = byimg[(d["structure"], d["wafer"], d["kind"], d["image"])]
        out = Path(a.dir) / f"{a.structure}_{a.kind}_{a.quantity}_o{a.object}_{a.which}_W{d['wafer']}_{d['image'][:-5]}.png"
        draw(r, folders, tifs, out, f"ours-stored {float(d['d_cd_stored_nm']):+.1f}  dL {d['dL_nm']} dR {d['dR_nm']} nm  attr {d['attr_L']}/{d['attr_R']}")
        print(out)


if __name__ == "__main__":
    main()
