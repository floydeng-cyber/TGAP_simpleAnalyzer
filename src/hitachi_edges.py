"""Hitachi's own edge markers, read off the measurement JPGs, and what they say about the stored values.

Every <name>-01MS.jpg has Hitachi's overlay burnt in (hitachi_repro.py): at each sub-box of the measurement box a
short horizontal tick, 5 px wide, centred on the edge Hitachi found, on both sides (the 1 px line between ticks
is the same edge, joined up). The tick centre is the edge position rounded to a whole pixel. `markers()` finds
the tick rows (rows inside the box with a >= 4 px run of overlay pixels), `read_markers()` returns, per
sub-box, the left and right marker x in JPG pixels (profile axis; the image is transposed for xy_direction 1).
The marker-derived value is the same trimmed mean over the sub-boxes Hitachi's Mean' is (the smallest sub-box gap for
gaps: the stored gap values are the minimum over the sub-boxes), times the field of view / 512.

Writes .work/hitachi/hitachi_edges.csv, one row per JPG with a stored value: ids, quantity, object, threshold, stored
value, median left / right marker (px), marker-derived value, number of rows, and prints how well the
marker-derived value reproduces the stored one. `python hitachi_edges.py --help`.
"""

import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves the script's folder off sys.path

import config  # noqa: E402
import hitachi_repro as hr  # noqa: E402

TICK_MEAN = 232  # grey level: mean over a 5 px tick (first try; read_markers retries at 215 and 200)

COLS = ["structure", "wafer", "kind", "image", "chip", "grid_col", "grid_row", "quantity", "object", "threshold",
        "n_points", "n_rows", "stored_nm", "left_px", "right_px", "marker_nm", "diff_nm", "marker_median_nm", "flag"]


def jpg_path(row, folder: Path) -> Path:
    return folder / (row["image"] + ".jpg")


def tick_centres(line: np.ndarray, n=2, level=None):
    """centres of the (up to n) 5 px ticks of one row: the non-overlapping 5 px windows of highest mean that are
    >= TICK_MEAN (overlay pixels are 235-255 after JPEG, the SEM signal beside them is lower, but a bright edge
    band next to a tick can widen the run, so the window with the highest mean is used, not the run)."""
    v = line.astype(float)
    m = np.convolve(v, np.ones(5) / 5, "valid")  # m[i] = mean of v[i:i+5], centre i + 2
    out = []
    m = m.copy()
    for _ in range(n):
        i = int(np.argmax(m))
        if m[i] < (level or TICK_MEAN):
            break
        # centre of all windows within 4 of the best, in the same neighbourhood (ties on a wide plateau)
        near = [j for j in range(max(i - 3, 0), min(i + 4, len(m))) if m[j] >= m[i] - 4]
        out.append(float(np.mean(near)) + 2)
        m[max(i - 7, 0):i + 8] = 0
    return sorted(out)


def markers(im: np.ndarray, cx, cy, sl, pt, mp, level=None):
    """-> list of (y, [tick centres x...]) for every row inside the measurement box that has two ticks."""
    H = im.shape[0]
    y0 = int(round(cy - sl / 2)) - 1
    y1 = int(round(cy + sl / 2)) + 2
    out = []
    for y in range(max(y0, 0), min(y1, H)):
        r = tick_centres(im[y], level=level)
        if len(r) >= 2:
            out.append((y, r))
    return out


def read_markers(row, im: np.ndarray):
    """-> dict(L=[...], R=[...], ys=[...], flag): per sub-box left / right marker x (JPG px, profile axis)."""
    xy = int(row["xy_direction"] or 0)
    cx, cy = int(row["cursor_x"]), int(row["cursor_y"])
    if xy:
        im, cx, cy = im.T, cy, cx
    sl, pt, mp = (int(float(row[k])) for k in ("sum_lines", "sum_lines_point", "meas_point"))
    for level in (TICK_MEAN, 215, 200):  # thin ticks of dense boxes are fainter after JPEG: retry lower
        ticks = markers(im, cx, cy, sl, pt, max(mp, 2), level)
        if len(ticks) >= max(2, int(0.5 * mp)):
            break
    L, R, ys = [], [], []
    for y, r in ticks:
        if len(r) != 2:  # more than two runs: keep the two nearest to the cursor on its two sides
            lo = [x for x in r if x < cx]
            hi = [x for x in r if x >= cx]
            if not lo or not hi:
                continue
            r = [lo[-1], hi[0]]
        L.append(r[0])
        R.append(r[1])
        ys.append(y)
    flag = "ok" if len(L) >= max(2, int(0.5 * mp)) else "few ticks"
    return {"L": np.array(L), "R": np.array(R), "ys": np.array(ys), "flag": flag, "cx": cx, "cy": cy, "xy": xy,
            "mp": mp}


def marker_value(row, mk, px_nm):
    """-> (value, median, keep): Hitachi's site value from the per-sub-box marker distances. Widths: mean after
    dropping sub-boxes more than 3 MAD from the median. Gaps: the smallest sub-box gap, which is what the stored
    gap values turn out to be (min over the markers: median error -0.6 nm, 1-2 nm spread; the mean is +1 ...
    +9 nm above them, the median +1 ... +6 nm)."""
    w = mk["R"] - mk["L"]
    med = np.median(w)
    if row["quantity"] == "gap":
        keep = w == w.min()
        return w.min() * px_nm, med * px_nm, keep
    mad = np.median(np.abs(w - med)) or 1e-9
    keep = np.abs(w - med) <= 3 * 1.4826 * mad
    return w[keep].mean() * px_nm, med * px_nm, keep


def process_row(r, folders):
    folder = folders[(r["structure"], int(r["wafer"]))][r["kind"]]
    d = {k: r[k] for k in ("structure", "wafer", "kind", "image", "chip", "grid_col", "grid_row", "quantity", "object")}
    d["threshold"] = r["l_threshold"]
    d["stored_nm"] = r["value_nm"]
    im = cv2.imread(str(jpg_path(r, folder)), 0)
    if im is None:
        d["flag"] = "no image"
        return d, None
    mk = read_markers(r, im)
    d["n_rows"] = len(mk["L"])
    d["flag"] = mk["flag"]
    if mk["flag"] != "ok":
        return d, mk
    px_nm = float(r["field_um"]) * 1000 / 512
    val, med, keep = marker_value(r, mk, px_nm)
    d.update(n_points=int(keep.sum()), left_px=round(float(np.median(mk["L"][keep])), 2),
             right_px=round(float(np.median(mk["R"][keep])), 2), marker_nm=round(val, 2),
             marker_median_nm=round(med, 2), diff_nm=round(val - float(r["value_nm"]), 2))
    mk["keep"] = keep
    return d, mk


def summary(res):
    g = defaultdict(list)
    for d in res:
        g[(d["structure"], d["kind"], d["quantity"], d["object"])].append(d)
    print(f"{'structure':6} {'kind':4} {'qty':5} {'obj':3} {'n':>6} {'noTick':>6} {'med|d|':>7} {'bias':>6} {'<0.5':>5} {'<1nm':>5} {'<3nm':>5}")
    for k in sorted(g):
        v = g[k]
        dd = np.array([d["diff_nm"] for d in v if "diff_nm" in d])
        if not len(dd):
            print(f"{k[0]:6} {k[1]:4} {k[2]:5} {k[3]:3} {len(v):6d} {len(v):6d}")
            continue
        a = np.abs(dd)
        print(f"{k[0]:6} {k[1]:4} {k[2]:5} {k[3]:3} {len(v):6d} {len(v) - len(dd):6d} {np.median(a):7.2f} {np.median(dd):6.2f} "
              f"{(a < .5).mean():5.2f} {(a < 1).mean():5.2f} {(a < 3).mean():5.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-s", "--structures", nargs="*")
    ap.add_argument("-k", "--kinds", nargs="*", choices=["pre", "post"])
    ap.add_argument("-n", "--per-group", type=int)
    ap.add_argument("-o", "--out", default=None)
    a = ap.parse_args()
    t0 = time.time()
    rows = hr.select(hr.read_rows(), a.structures, a.kinds, a.per_group)
    folders = config.find_runs()
    res = [process_row(r, folders)[0] for r in rows]
    out = Path(a.out) if a.out else config.hitachi_work("hitachi_edges.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(res)
    summary(res)
    print(f"{len(res)} JPGs in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
