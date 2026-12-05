"""Re-implementation of Hitachi's CD-SEM threshold measurement, checked against Hitachi's own stored values.

Every measurement image <name>-01MS.jpg has a folder <name>-01MS.jpg_cnd/ with AMP (the recipe) and cond.txt (the
cursor and the value Hitachi measured, "!Cursor_inf ... "153.44 nm""). hitachi_recipe.py has collected both
(.work/hitachi/hitachi_recipe.csv). This step measures the same JPG again from the recipe alone and writes, per image,
the value it reproduces (.work/hitachi/hitachi_repro.csv), so that every later disagreement between Hitachi and
etchAnalyzer can be attributed to a concrete cause.

What the JPG is (found by inspection, then relied on)
- The JPG is the measured image with Hitachi's overlay burnt in before JPEG compression: the value as text, a
  scale bar, a roughness curve, two dashed lines (the cursor frame) and, at every measured point, a marker at the
  detected edge (a 1 px vertical line at the mean edge, with a small tick at each of the sub-boxes). The raw
  SEM images never reach grey level 230 outside the overlay, so overlay pixels are the pixels >= 230 (`OVERLAY`);
  they sit exactly at the edge crossings, so ignoring them is not an option: rows that carry a tick (>= 5 overlay
  pixels in the box) are dropped and the single marker pixel left in every other row is replaced by a linear
  interpolation along the profile (`clean_image`). Without this the reproduced values are 10-15 nm wide.
- <name>-02MS.tif (even M only; present for part of the sites, see `has_tif` in hitachi_recipe.csv) is the second
  frame of the same site: same pixels, independent noise, no overlay. `source=tif` measures it instead of the JPG.

AMP fields, as established
- measurement 0 = width, 4 = gap (meas_kind 1 / 13 / 14). object 15 = a gap (space between two lines); 0 = the
  line the site is named for; 1, 2, 3 = other measurements of the multi-line structures (TCL, FLG, UL, TETE), see
  `LINE` for which two edges each one takes.
- xy_direction 0: the profile runs along x (lines vertical), 1: along y (lines horizontal). The image is
  transposed for 1 so that the profile axis is always x.
- `Measurment_cursor` (cx, cy) of cond.txt: the box is `sum_lines` px long along the line, centred on cy, and
  centred on cx across it (the edges are found by search, they need not be symmetric about cx).
- meas_point (16 or 32): number of sub-boxes. Sub-box k (k = 0 .. meas_point-1) is centred at
  cy - sum_lines / 2 + k * sum_lines / (meas_point - 1) and is `sum_lines_point` px thick; the dashed cursor frame
  is drawn sum_lines + sum_lines_point long, which confirms this. The profile of a sub-box is the mean over its rows.
- smoothing 5: moving average of the profile over 5 px (differential 5 is not needed).
- l_threshold / r_threshold (%): the level of the edge between a base and the edge peak: pre-etch 50, post-etch 15
  (some 20, a few 50). Used as written, no rescaling.
- search_area (px; 2.0 um images: about design_rule / 3.906 nm): only a scale for the search window, which has to reach
  the flat background beyond both edges (the base is taken there). The window is `LINE[..][1]` x search_area on each
  side of cx for lines (1.0 ... 2.5 depending on structure; the best value is not sharp) and GAP_WINDOW x for gaps.
  It is not the box the recipe means: post-etch lines are wider than search_area, and some edges lie 1.4 x outside.
- Edge of a line (object 0): profile = background | bright edge band | line | bright edge band | background.
  Edge peaks = prominent maxima (prominence >= 25 % of the profile's range) of the smoothed profile; a = the first,
  b = the last in the window. Base = mean of the 8 px at the window's end ("end"), or the lowest point outside the
  peaks ("min": needed where a neighbouring structure's band lies at the window's end: UL, TCL, TETE, TTGAP post).
  Edge = where the profile, walking away from the peak, crosses base + threshold x (peak - base), interpolated
  linearly (sub-pixel). Width = right - left. Which flank of a and b is used depends on the object (verified against
  the markers Hitachi drew, which show the edges it used): object 0, outer flanks; UL obj 2 / FLG obj 2 / TETE obj 2,
  the left flank of both (a distance between two lines); UL obj 3 / FLG obj 3, the right flank of both; TCL obj 1,
  the inner flanks (the space between two lines).
- Gap (object 15): the two prominent maxima nearest to cx, scanned outwards (l_direction 1 = leftwards,
  r_direction 0 = rightwards: this is why a gap has 1 / 0); the base is the minimum of the profile between them, the
  edge is the crossing on the flank facing the gap.
- Site value = mean over the sub-boxes after dropping those more than 3 MAD from the median (Hitachi's Mean' of
  its .msr; the .msr's Mean' equals the JPG value). Tip-to-tip gaps (gap_shape2 = 1: ETE, TETE) take the median.
- Not reproduced: post-etch objects 1 / 2 / 3 (TCL, TETE, UL, FLG), which are neither the outer edges nor a simple
  same-flank pair, the post-etch UL object 0 widths (~6 nm), and the Gaps (3-9 nm). See the accuracy table the run prints.

Writes .work/hitachi/hitachi_repro.csv (one row per measured JPG) and prints per structure / kind / quantity: n,
median |reproduced - stored|, the share within 1 and 3 nm, and the worst cases. `python hitachi_repro.py --help`.
"""

import argparse
import csv
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves the script's folder off sys.path

import config  # noqa: E402

OVERLAY = 230  # grey level from which a pixel is overlay, not SEM signal
TICK_ROW = 5  # a row with this many overlay pixels in the box carries a tick and is dropped
SMOOTH = 5  # px, moving average
BASE_PX = 8  # px at the window's ends that make the base level
PROM = 0.25  # prominence of an edge peak, as a share of the profile's range
# Per (structure, kind, object): edge mode of `edges_line`, window half-width (search_area units) and base level.
# Found by grid search against the stored values of 30 JPGs per group (hitachi_repro_grid in the scratchpad of the
# study); a group absent here uses mode "outer", window 1.2 and base "end".
#           (structure, kind, object): (mode,  window, base)
LINE = {("UL", "pre", "0"): ("outer", 1.2, "end"), ("UL", "pre", "2"): ("lo", 1.2, "end"),
        ("UL", "pre", "3"): ("hi", 1.4, "end"), ("UL", "post", "0"): ("outer", 1.2, "min"),
        ("UL", "post", "2"): ("lo", 1.4, "min"), ("UL", "post", "3"): ("hi", 2.5, "min"),
        ("FLG", "pre", "0"): ("outer", 1.0, "end"), ("FLG", "pre", "2"): ("lo", 1.4, "end"),
        ("FLG", "pre", "3"): ("hi", 1.4, "end"), ("FLG", "post", "0"): ("outer", 1.2, "end"),
        ("TCL", "pre", "0"): ("outer", 1.2, "end"), ("TCL", "pre", "1"): ("inner", 1.0, "end"),
        ("TCL", "post", "0"): ("outer", 1.0, "min"), ("TCL", "post", "1"): ("inner", 1.6, "end"),
        ("TETE", "pre", "0"): ("outer", 0.8, "end"), ("TETE", "pre", "2"): ("lo", 1.6, "end"),
        ("TETE", "post", "0"): ("outer", 1.6, "min"), ("TETE", "post", "2"): ("lo", 2.5, "min"),
        ("TGAP", "pre", "0"): ("outer", 1.0, "end"), ("TGAP", "post", "0"): ("outer", 1.6, "end"),
        ("ETE", "pre", "0"): ("outer", 1.6, "end"), ("ETE", "post", "0"): ("outer", 1.6, "end"),
        ("DTGAP", "pre", "0"): ("outer", 1.0, "end"), ("DTGAP", "post", "0"): ("outer", 1.0, "end"),
        ("TTGAP", "pre", "0"): ("outer", 1.0, "end"), ("TTGAP", "post", "0"): ("outer", 1.0, "min")}
LINE_DEFAULT = ("outer", 1.2, "end")
GAP_WINDOW = 1.2

COLS = ["structure", "wafer", "kind", "image", "chip", "grid_col", "grid_row", "quantity", "object", "threshold",
        "source", "n_points", "stored_nm", "repro_nm", "diff_nm", "left_px", "right_px", "flag"]


def line_cfg(row):
    return LINE.get((row["structure"], row["kind"], row["object"]), LINE_DEFAULT)


def window(row) -> float:
    return GAP_WINDOW if row["quantity"] == "gap" else line_cfg(row)[1]


# ---------------------------------------------------------------- image
def clean_image(im: np.ndarray):
    """overlay mask (>= OVERLAY); tick rows are found later per box."""
    return im >= OVERLAY


def sub_profiles(im, mask, cx, cy, sl, pt, mp, x0, x1, overlay=True):
    """one profile per sub-box (mp x (x1 - x0)): mean over the rows without a tick; the single overlay pixel
    that every other row has is replaced by a linear interpolation along the profile."""
    H = im.shape[0]
    out = np.full((mp, x1 - x0), np.nan)
    xs = np.arange(x1 - x0)
    for k in range(mp):
        yc = cy - sl / 2 + k * sl / (mp - 1)
        ya = max(int(round(yc - pt / 2)), 0)
        yb = min(ya + pt, H)
        if yb <= ya:
            continue
        blk = im[ya:yb, x0:x1].astype(float)
        if overlay:
            mk = mask[ya:yb, x0:x1]
            good = mk.sum(1) < TICK_ROW
            if good.sum() < max(2, pt // 4):
                good[:] = True
            blk, mk = blk[good], mk[good]
            for i in np.nonzero(mk.any(1))[0]:
                g = ~mk[i]
                if g.sum() > 2:
                    blk[i, mk[i]] = np.interp(xs[mk[i]], xs[g], blk[i, g])
        out[k] = blk.mean(0)
    return out


def smooth(p, n=SMOOTH):
    if n <= 1:
        return p
    pp = np.pad(p, (n // 2, n - 1 - n // 2), mode="edge")
    return np.convolve(pp, np.ones(n) / n, "valid")


# ---------------------------------------------------------------- edges
def prominent_peaks(ps, prom=PROM):
    n, rng = len(ps), np.ptp(ps)
    pk = []
    for i in range(1, n - 1):
        if ps[i] >= ps[i - 1] and ps[i] > ps[i + 1]:
            l = i - 1
            lo_l = ps[i]
            while l >= 0 and ps[l] <= ps[i]:
                lo_l = min(lo_l, ps[l])
                l -= 1
            r = i + 1
            lo_r = ps[i]
            while r < n and ps[r] <= ps[i]:
                lo_r = min(lo_r, ps[r])
                r += 1
            if l < 0:
                lo_l = ps[i] - 2 * rng
            if r >= n:
                lo_r = ps[i] - 2 * rng
            if ps[i] - max(lo_l, lo_r) >= prom * rng:
                pk.append(i)
    return pk


def cross(p, i, step, lev):
    """sub-pixel position where p falls to lev, walking from i in direction step."""
    j, n = i, len(p)
    while 0 <= j + step < n and p[j] > lev:
        j += step
    if p[j] > lev:
        return float(j)
    a, b = p[j], p[j - step]
    return j - step * (lev - a) / (b - a) if b != a else float(j)


def edges_line(ps, thr, mode="outer", base="end"):
    """edges of the outermost two prominent peaks a, b (first / last in the window); None if there are fewer than
    two. Each peak has a left flank (lo: crossing walking left) and a right flank (hi: walking right).
    mode outer: lo(a), hi(b)  (a line: its outer edges);  inner: hi(a), lo(b)  (a space between two lines);
    lo: lo(a), lo(b) and hi: hi(a), hi(b)  (same flank of both: distance between two lines)."""
    pk = prominent_peaks(ps)
    if len(pk) < 2:
        return None
    a, b = pk[0], pk[-1]
    if base == "min":  # lowest point outside the peaks (the background), not the mean of the window's ends
        bl, br = ps[:a + 1].min(), ps[b:].min()
    else:
        bl, br = ps[:BASE_PX].mean(), ps[-BASE_PX:].mean()
    lo = lambda i, base: cross(ps, i, -1, base + thr * (ps[i] - base))
    hi = lambda i, base: cross(ps, i, 1, base + thr * (ps[i] - base))
    return {"outer": lambda: (lo(a, bl), hi(b, br)), "inner": lambda: (hi(a, bl), lo(b, br)),
            "lo": lambda: (lo(a, bl), lo(b, br)), "hi": lambda: (hi(a, bl), hi(b, br))}[mode]()


def edges_gap(ps, c, thr):
    """the two prominent peaks nearest to c, edges on the flanks facing the gap."""
    pk = prominent_peaks(ps)
    left = [i for i in pk if i < c]
    right = [i for i in pk if i >= c]
    if not left or not right:
        return None
    a, b = left[-1], right[0]
    base = ps[a:b + 1].min()
    return cross(ps, a, 1, base + thr * (ps[a] - base)), cross(ps, b, -1, base + thr * (ps[b] - base))


# ---------------------------------------------------------------- one site
def trimmed_mean(v):
    v = np.asarray(v, float)
    if len(v) < 4:
        return float(v.mean())
    med = np.median(v)
    mad = np.median(np.abs(v - med)) or 1e-9
    keep = np.abs(v - med) <= 3 * 1.4826 * mad
    return float(v[keep].mean())


def measure(row, folder: Path, source="jpg"):
    """-> dict(repro_nm, left_px, right_px, n_points, source, flag)"""
    name = row["image"]
    path = folder / (name + ".jpg") if source == "jpg" else folder / (name[:-len("01MS")] + "02MS.tif")
    im = cv2.imread(str(path), 0)
    if im is None:
        return {"flag": "no image"}
    xy = int(row["xy_direction"] or 0)
    cx, cy = int(row["cursor_x"]), int(row["cursor_y"])
    if xy:
        im, cx, cy = im.T, cy, cx
    sl, pt, sa, mp = (int(float(row[k])) for k in ("sum_lines", "sum_lines_point", "search_area", "meas_point"))
    mp = max(mp, 2)
    W = int(round(sa * window(row)))
    x0, x1 = max(cx - W, 0), min(cx + W, im.shape[1])
    mask = clean_image(im) if source == "jpg" else None
    P = sub_profiles(im, mask, cx, cy, sl, pt, mp, x0, x1, overlay=source == "jpg")
    px_nm = float(row["field_um"]) * 1000 / im.shape[1]
    thr = float(row["l_threshold"]) / 100
    gap = row["quantity"] == "gap"
    L, R = [], []
    for p in P:
        if np.isnan(p).any():
            continue
        ps = smooth(p)
        e = edges_gap(ps, cx - x0, thr) if gap else edges_line(ps, thr, *line_cfg(row)[::2])
        if e:
            L.append(e[0] + x0)
            R.append(e[1] + x0)
    if not L:
        return {"flag": "no edges"}
    w = np.array(R) - np.array(L)
    med = np.median(w)
    mad = np.median(np.abs(w - med)) or 1e-9
    keep = np.abs(w - med) <= 3 * 1.4826 * mad
    if gap and row["gap_shape2"] == "1":  # tip to tip: the sub-boxes see the curvature of the tips, median
        val = float(med)
        keep = np.abs(w - med) <= 0.5 * np.ptp(w) + 1e-9
    else:
        val = float(w[keep].mean())
    return {"repro_nm": val * px_nm, "left_px": float(np.mean(np.array(L)[keep])),
            "right_px": float(np.mean(np.array(R)[keep])), "n_points": int(keep.sum()), "source": source, "flag": "ok",
            "_P": P, "_x0": x0, "_cx": cx, "_cy": cy, "_sl": sl, "_pt": pt, "_sa": sa, "_xy": xy, "_L": L, "_R": R,
            "_px_nm": px_nm}


# ---------------------------------------------------------------- diagnostics
def diagnostic(row, folder: Path, out: Path):
    """PNG: the JPG with the measurement box and the found edges, and the sub-box profiles with their edges."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = measure(row, folder, "jpg")
    im = cv2.imread(str(folder / (row["image"] + ".jpg")), 0)
    fig, ax = plt.subplots(1, 2, figsize=(14, 6.4), gridspec_kw={"width_ratios": [1, 1.25]})
    ax[0].imshow(im, cmap="gray", vmin=0, vmax=255)
    ax[0].axis("off")
    if m.get("flag") == "ok":
        xy, sl, sa, cx, cy = m["_xy"], m["_sl"], m["_sa"], m["_cx"], m["_cy"]
        W = int(round(sa * window(row)))
        mp = len(m["_P"])
        ys = [cy - sl / 2 + k * sl / (mp - 1) for k in range(mp)]
        # box and edges in image coordinates (x, y swapped back for xy_direction 1)
        def xyplot(xs, ys_):
            return (ys_, xs) if xy else (xs, ys_)
        bx, by = xyplot([cx - W, cx + W, cx + W, cx - W, cx - W], [ys[0] - m["_pt"] / 2, ys[0] - m["_pt"] / 2, ys[-1] + m["_pt"] / 2, ys[-1] + m["_pt"] / 2, ys[0] - m["_pt"] / 2])
        ax[0].plot(bx, by, "c-", lw=0.8)
        for E, c in ((m["_L"], "r"), (m["_R"], "lime")):
            ex, ey = xyplot(E, ys[:len(E)])
            ax[0].plot(ex, ey, ".", c=c, ms=3)
        ax[1].plot(np.arange(m["_x0"], m["_x0"] + m["_P"].shape[1]), m["_P"].T, c="0.8", lw=0.5)
        ax[1].plot(np.arange(m["_x0"], m["_x0"] + m["_P"].shape[1]), np.nanmean(m["_P"], 0), "k", lw=1.5)
        ax[1].axvline(m["left_px"], c="r")
        ax[1].axvline(m["right_px"], c="lime")
        ax[1].axvline(cx, c="b", ls=":")
        ax[1].set_xlabel("px along the profile (red / green: reproduced edges, blue: cursor)")
    row_txt = f"{row['structure']} {row['kind']} W{row['wafer']} {row['image']}  {row['quantity']} obj {row['object']}  thr {row['l_threshold']} %"
    ax[1].set_title(f"{row_txt}\nstored {row['value_nm']} nm   reproduced {m.get('repro_nm', float('nan')):.2f} nm   flag {m.get('flag')}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=80)
    plt.close(fig)


# ---------------------------------------------------------------- driver
def read_rows():
    with open(config.hitachi_work("hitachi_recipe.csv")) as f:
        return list(csv.DictReader(f))


def run_folders():
    return config.find_runs()


def select(rows, structures=None, kinds=None, per_group=None, seed=0, quantities=None, with_value=True):
    out = [r for r in rows if r["quantity"] and (r["value_nm"] != "" or not with_value)
           and (not structures or r["structure"] in structures) and (not kinds or r["kind"] in kinds)
           and (not quantities or r["quantity"] in quantities)]
    if per_group:
        g = defaultdict(list)
        for r in out:
            g[(r["structure"], r["kind"], r["quantity"], r["object"])].append(r)
        rng = random.Random(seed)
        out = []
        for k in sorted(g):
            rng.shuffle(g[k])
            out += g[k][:per_group]
    return out


def process(rows, runs, source="jpg"):
    res = []
    for r in rows:
        folder = runs[(r["structure"], int(r["wafer"]))][r["kind"]]
        src = source if (source == "jpg" or r["has_tif"] == "1") else "jpg"
        m = measure(r, folder, src)
        d = {k: r[k] for k in ("structure", "wafer", "kind", "image", "chip", "grid_col", "grid_row", "quantity", "object")}
        d["threshold"] = r["l_threshold"]
        d["stored_nm"] = r["value_nm"]
        d["flag"] = m.get("flag", "")
        for k in ("source", "n_points", "left_px", "right_px"):
            d[k] = m.get(k, "")
        if "repro_nm" in m:
            d["repro_nm"] = round(m["repro_nm"], 2)
            if r["value_nm"] != "":
                d["diff_nm"] = round(m["repro_nm"] - float(r["value_nm"]), 2)
        res.append(d)
    return res


def summary(res):
    g = defaultdict(list)
    for d in res:
        g[(d["structure"], d["kind"], d["quantity"], d["object"])].append(d)
    print(f"{'structure':6} {'kind':4} {'qty':5} {'obj':3} {'n':>6} {'nofit':>5} {'med|d|':>7} {'bias':>6} {'<1nm':>5} {'<3nm':>5} {'<8nm':>5}")
    for k in sorted(g):
        v = g[k]
        diffs = np.array([d["diff_nm"] for d in v if "diff_nm" in d])
        if not len(diffs):
            continue
        a = np.abs(diffs)
        print(f"{k[0]:6} {k[1]:4} {k[2]:5} {k[3]:3} {len(v):6d} {len(v) - len(diffs):5d} {np.median(a):7.2f} {np.median(diffs):6.2f} "
              f"{(a < 1).mean():5.2f} {(a < 3).mean():5.2f} {(a < 8).mean():5.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-s", "--structures", nargs="*")
    ap.add_argument("-k", "--kinds", nargs="*", choices=["pre", "post"])
    ap.add_argument("-q", "--quantities", nargs="*", choices=["width", "gap"])
    ap.add_argument("-n", "--per-group", type=int, help="sample this many JPGs per structure/kind/quantity/object")
    ap.add_argument("--source", choices=["jpg", "tif"], default="jpg")
    ap.add_argument("--diag", type=int, metavar="N", help="write N diagnostic PNGs (worst + random) to --diag-dir")
    ap.add_argument("--diag-dir", default=None)
    ap.add_argument("-o", "--out", default=None, help="csv (default .work/hitachi/hitachi_repro.csv)")
    a = ap.parse_args()
    t0 = time.time()
    rows = select(read_rows(), a.structures, a.kinds, a.per_group, quantities=a.quantities)
    res = process(rows, run_folders(), a.source)
    dt = time.time() - t0
    out = Path(a.out) if a.out else config.hitachi_work("hitachi_repro.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(res)
    summary(res)
    if a.diag:
        d = Path(a.diag_dir)
        d.mkdir(parents=True, exist_ok=True)
        byk = {(r["structure"], r["wafer"], r["kind"], r["image"]): r for r in rows}
        worst = sorted((x for x in res if "diff_nm" in x), key=lambda x: -abs(x["diff_nm"]))[:a.diag]
        for x in worst:
            r = byk[(x["structure"], x["wafer"], x["kind"], x["image"])]
            diagnostic(r, run_folders()[(r["structure"], int(r["wafer"]))][r["kind"]],
                       d / f"{x['structure']}_{x['kind']}_{x['quantity']}_o{x['object']}_W{x['wafer']}_{x['image'][:-5]}.png")
    print(f"{len(res)} JPGs in {dt:.0f} s ({1000 * dt / max(len(res), 1):.1f} ms each) -> {out}")


if __name__ == "__main__":
    main()
