"""Hitachi's edge markers against etchAnalyzer's mask edges, on Hitachi's own sub-box rows.

For every measurement JPG with a stored value (hitachi_recipe.csv) whose site has a mask of ours
(.work/<S>/W<n>/work/masks/<kind>/<tif>.png: pre-etch the 5 paired chips, post-etch every chip):
- Hitachi's edges: the tick markers burnt into the JPG (hitachi_edges.py), per sub-box, left and right (px).
- Our edges: the boundaries of our footprint mask on the same rows, the sub-box's rows (`sum_lines_point` px
  thick, as Hitachi's profile averages them). The boundary type follows what Hitachi measures: a line's outer
  edges (rise, fall), a space / gap (fall, rise), two lines' left flanks (rise, rise) or right flanks (fall, fall)
  (`MODE`, as in hitachi_repro.LINE). In each row the boundary of that type nearest to Hitachi's marker is taken;
  the sub-box's edge is the median over its rows. A gap is the smallest sub-box gap (Hitachi's stored gaps are the
  minimum over their markers), a width the trimmed mean. Pixel i's centre is at x = i, so a boundary between pixels i
  and i + 1 is at i + 0.5, which is also where Hitachi's marker (a rounded sub-pixel position) belongs.
- Same frame: every JPG of a site (width and gap acquisitions) is registered to the site's -02MS.tif to within
  0.01-0.02 px (phase correlation; `register` checks a sample), so our mask, made from the tif, applies to all of
  them without shifting. They carry independent noise, not the same pixels.
Per site it writes ours - Hitachi per edge (dL, dR, px and nm), the CDs (Hitachi's stored value, the markers',
ours on Hitachi's rows, ours from metrics_all / post_all on our own rows) and, per edge, an attribution:
  agree   |ours - Hitachi| <= AGREE px
  level   the tif's profile has no prominent peak between the two edges: the same flank, the difference is the
          level (the % of the band) at which the edge is taken; levels of both edges on that flank are written
  peak    another prominent peak lies between them: a different flank, band or line
Writes .work/hitachi/hitachi_edge_compare.csv; `python hitachi_compare.py --help`.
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
import hitachi_edges as he  # noqa: E402
import hitachi_repro as hr  # noqa: E402

AGREE = 1.5  # px
NEAR = 3  # px: a peak this close to either edge does not count as lying between them
RISE, FALL = "r", "f"
GAP_TYPES = (FALL, RISE)
MODE = {"outer": (RISE, FALL), "inner": (FALL, RISE), "lo": (RISE, RISE), "hi": (FALL, FALL)}

COLS = ["structure", "wafer", "kind", "image", "chip", "grid_col", "grid_row", "quantity", "object", "threshold",
        "same_frame", "nm_px", "n_rows", "stored_nm", "marker_nm", "ours_hrows_nm", "ours_hrows_mean_nm", "ours_metrics_nm",
        "hL_px", "hR_px", "oL_px", "oR_px", "dL_px", "dR_px", "dL_nm", "dR_nm", "dL_all_nm", "dR_all_nm", "d_cd_marker_nm", "d_cd_stored_nm",
        "attr_L", "attr_R", "level_hL", "level_oL", "level_hR", "level_oR", "pitch_h_nm", "pitch_o_nm", "flag"]


def edge_types(r):
    if r["quantity"] == "gap":
        return GAP_TYPES
    return MODE[hr.line_cfg(r)[0]]


def boundaries(m: np.ndarray):
    """per row: (rises, falls) arrays of boundary x (between pixel i and i + 1 -> i + 0.5)."""
    d = np.diff(m.astype(np.int8), axis=1)
    rises = [np.nonzero(row == 1)[0] + 0.5 for row in d]
    falls = [np.nonzero(row == -1)[0] + 0.5 for row in d]
    return rises, falls


def nearest(arr, x):
    if len(arr) == 0:
        return np.nan
    return float(arr[np.argmin(np.abs(arr - x))])


def our_edges(mask, mk, pt, types):
    """per sub-box (rows of mk): ours left / right = median over the sub-box rows of the nearest boundary of the
    required type to the marker. -> arrays oL, oR."""
    rises, falls = boundaries(mask)
    H = mask.shape[0]
    oL, oR = [], []
    for y, l, rr in zip(mk["ys"], mk["L"], mk["R"]):
        rows = range(max(int(round(y - pt / 2)), 0), min(int(round(y + pt / 2)), H))
        a, b = [], []
        for yy in rows:
            a.append(nearest(rises[yy] if types[0] == RISE else falls[yy], l))
            b.append(nearest(rises[yy] if types[1] == RISE else falls[yy], rr))
        oL.append(np.nanmedian(a) if not np.all(np.isnan(a)) else np.nan)
        oR.append(np.nanmedian(b) if not np.all(np.isnan(b)) else np.nan)
    return np.array(oL), np.array(oR)


def flank_level(ps, x, peaks):
    """level (0 = base, 1 = peak) of the smoothed profile ps at x, relative to the nearest prominent peak and the
    lowest value between that peak and 40 px further out on x's side of it."""
    if not peaks:
        return np.nan
    p = min(peaks, key=lambda i: abs(i - x))
    step = 1 if x >= p else -1
    stretch = []
    j = p
    while 0 <= j < len(ps) and abs(j - p) <= 40:
        stretch.append(ps[j])
        j += step
    base = min(stretch)
    if ps[p] - base < 1e-6:
        return np.nan
    xi = int(round(min(max(x, 0), len(ps) - 1)))
    return float((ps[xi] - base) / (ps[p] - base))


def attribute(ps, xh, xo, x0):
    """-> ('agree' | 'level' | 'peak', level at xh, level at xo); positions in JPG px, ps starts at x0."""
    if np.isnan(xo):
        return "none", np.nan, np.nan
    pk = hr.prominent_peaks(ps)
    ah, ao = xh - x0, xo - x0
    lv = (flank_level(ps, ah, pk), flank_level(ps, ao, pk))
    if abs(xo - xh) <= AGREE:
        return "agree", *lv
    lo, hi = sorted((ah, ao))
    between = [p for p in pk if lo + NEAR < p < hi - NEAR]
    return ("peak" if between else "level"), *lv


def site_masks(rows):
    """(structure, wafer, kind, chip, col, row) -> tif stem of the site (the has_tif row's image)."""
    t = {}
    for r in rows:
        if r["grid_col"] and r["has_tif"] == "1":
            t[(r["structure"], r["wafer"], r["kind"], r["chip"], r["grid_col"], r["grid_row"])] = r["image"][:-len("01MS")] + "02MS"
    return t


def metrics_lookup():
    out = {}
    with open(config.ROOT_OUT / "metrics_all.csv") as f:
        for m in csv.DictReader(f):
            out[("pre", m["structure"], m["wafer"], m["chip"], m["grid_col"], m["grid_row"])] = m
    return out


def post_lookup(S, W):
    p = config.ROOT_OUT / ".work" / S / f"W{W}" / "post_all.csv"
    out = {}
    if p.exists():
        with open(p) as f:
            for m in csv.DictReader(f):
                out[(m["chip"], m["grid_col"], m["grid_row"])] = m
    return out


def num(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def our_cd(r, S, W, kind, key, MET, POST):
    """our CD of this quantity from metrics_all (pre) / post_all (post), on our own rows (None where not measured
    or excluded: merged width, connected gap)."""
    if kind == "pre":
        m = MET.get(("pre", S, W, *key))
        if not m or m["pre_ok"] != "True":
            return None
        if r["quantity"] == "gap":
            return None if m["pre_connected"] == "True" else num(m["pre_gap"])
        return None if m["pre_merged"] == "True" and S in ("ETE", "TETE", "TCL") else num(m["pre_width"])
    m = POST.get(key)
    if not m or m["ok"] != "True":
        return None
    if r["quantity"] == "gap":
        return None if m["connected"] == "True" else num(m["gap"])
    return None if m["merged"] == "True" and S in ("ETE", "TETE", "TCL") else num(m["width"])


def compare_site(r, folders, tifs, MET, POSTS, cache):
    S, W, kind = r["structure"], r["wafer"], r["kind"]
    key = (r["chip"], r["grid_col"], r["grid_row"])
    d = {k: r[k] for k in ("structure", "wafer", "kind", "image", "chip", "grid_col", "grid_row", "quantity", "object")}
    d["threshold"] = r["l_threshold"]
    d["same_frame"] = r["has_tif"]
    d["stored_nm"] = r["value_nm"]
    stem = tifs.get((S, W, kind, *key))
    if stem is None:
        d["flag"] = "no tif"
        return d
    mp = config.ROOT_OUT / ".work" / S / f"W{W}" / "work/masks" / kind / f"{stem}.png"
    if not mp.exists():
        d["flag"] = "no mask"
        return d
    folder = folders[(S, int(W))][kind]
    im = cv2.imread(str(he.jpg_path(r, folder)), 0)
    mask = cv2.imread(str(mp), 0)
    tif = cv2.imread(str(folder / (stem + ".tif")), 0)
    if im is None or mask is None or tif is None:
        d["flag"] = "no image"
        return d
    mk = he.read_markers(r, im)
    if mk["flag"] != "ok":
        d["flag"] = mk["flag"]
        return d
    mask = mask > 0
    if mk["xy"]:
        mask, tif = mask.T, tif.T
    px = float(r["field_um"]) * 1000 / 512
    pt = int(float(r["sum_lines_point"]))
    types = edge_types(r)
    oL, oR = our_edges(mask, mk, pt, types)
    ok = ~np.isnan(oL) & ~np.isnan(oR)
    if ok.sum() < 3:
        d["flag"] = "no mask edges"
        return d
    L, R = mk["L"][ok], mk["R"][ok]
    oL, oR = oL[ok], oR[ok]
    ys = mk["ys"][ok]
    wh, wo = R - L, oR - oL
    # same trimmed mean / median as hitachi_edges.marker_value, applied to Hitachi's widths
    val_h, med_h, keep = he.marker_value(r, {"L": L, "R": R}, px)
    # a gap is the smallest sub-box gap (Hitachi: stored = min over the markers), ours the same way
    val_o = float(wo.min() if r["quantity"] == "gap" else wo[keep].mean()) * px
    d.update(nm_px=round(px, 4), n_rows=int(ok.sum()), marker_nm=round(val_h, 2), ours_hrows_nm=round(val_o, 2),
             ours_hrows_mean_nm=round(float(wo.mean()) * px, 2),
             hL_px=round(float(np.mean(L[keep])), 2), hR_px=round(float(np.mean(R[keep])), 2),
             oL_px=round(float(np.mean(oL[keep])), 2), oR_px=round(float(np.mean(oR[keep])), 2))
    dl, dr = oL[keep] - L[keep], oR[keep] - R[keep]
    d["dL_px"], d["dR_px"] = round(float(np.mean(dl)), 2), round(float(np.mean(dr)), 2)
    d["dL_all_nm"], d["dR_all_nm"] = round(float(np.mean(oL - L)) * px, 1), round(float(np.mean(oR - R)) * px, 1)
    d["dL_nm"], d["dR_nm"] = round(d["dL_px"] * px, 1), round(d["dR_px"] * px, 1)
    d["d_cd_marker_nm"] = round(val_o - val_h, 2)
    d["d_cd_stored_nm"] = round(val_o - float(r["value_nm"]), 2)
    pc = our_cd(r, S, W, kind, key, MET, POSTS(S, W))
    d["ours_metrics_nm"] = "" if pc is None else round(pc, 2)
    # attribution on the profile of the tif over the rows of the sub-box nearest the median edge, mean over the box
    sl, cy, cx = int(float(r["sum_lines"])), mk["cy"], mk["cx"]
    x0 = max(int(np.median(np.minimum(L, oL))) - 60, 0)
    x1 = min(int(np.median(np.maximum(R, oR))) + 61, tif.shape[1])
    rows = slice(max(int(cy - sl / 2), 0), min(int(cy + sl / 2) + 1, tif.shape[0]))
    ps = hr.smooth(tif[rows, x0:x1].astype(float).mean(0))
    aL = attribute(ps, d["hL_px"], d["oL_px"], x0)
    aR = attribute(ps, d["hR_px"], d["oR_px"], x0)
    d["attr_L"], d["level_hL"], d["level_oL"] = aL[0], *(None if np.isnan(v) else round(v, 2) for v in aL[1:])
    d["attr_R"], d["level_hR"], d["level_oR"] = aR[0], *(None if np.isnan(v) else round(v, 2) for v in aR[1:])
    if types[0] == types[1]:  # a pitch: both edges on the same flank
        d["pitch_h_nm"] = round((d["hR_px"] - d["hL_px"]) * px, 2)
        d["pitch_o_nm"] = round((d["oR_px"] - d["oL_px"]) * px, 2)
    d["flag"] = "ok"
    return d


def summary(res):
    g = defaultdict(list)
    for d in res:
        if d.get("flag") == "ok":
            g[(d["structure"], d["kind"], d["quantity"], d["object"])].append(d)
    print(f"{'S':6} {'kind':4} {'q':5} {'o':2} {'n':>6} | ours-H(stored) med  sd | dL med  dR med (nm) | attr L: agree/level/peak | R")
    for k in sorted(g):
        v = g[k]
        c = np.array([x["d_cd_stored_nm"] for x in v])
        dl = np.array([x["dL_nm"] for x in v])
        dr = np.array([x["dR_nm"] for x in v])
        fr = lambda s: "/".join(f"{np.mean([x[s] == a for x in v]):.2f}" for a in ("agree", "level", "peak"))
        print(f"{k[0]:6} {k[1]:4} {k[2]:5} {k[3]:2} {len(v):6d} | {np.median(c):+7.1f} {c.std():6.1f} | {np.median(dl):+6.1f} {np.median(dr):+6.1f} | {fr('attr_L')} | {fr('attr_R')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-s", "--structures", nargs="*")
    ap.add_argument("-k", "--kinds", nargs="*", choices=["pre", "post"])
    ap.add_argument("-n", "--per-group", type=int)
    ap.add_argument("-o", "--out", default=None)
    a = ap.parse_args()
    t0 = time.time()
    allrows = hr.read_rows()
    tifs = site_masks(allrows)
    rows = hr.select(allrows, a.structures, a.kinds, a.per_group)
    folders = config.find_runs()
    MET = metrics_lookup()
    pc = {}

    def POSTS(S, W):
        if (S, W) not in pc:
            pc[(S, W)] = post_lookup(S, W)
        return pc[(S, W)]

    res = []
    for i, r in enumerate(rows):
        res.append(compare_site(r, folders, tifs, MET, POSTS, None))
        if i % 5000 == 0:
            print(i, len(rows), f"{time.time() - t0:.0f} s", flush=True)
    out = Path(a.out) if a.out else config.hitachi_work("hitachi_edge_compare.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(res)
    summary(res)
    flags = defaultdict(int)
    for d in res:
        flags[d.get("flag")] += 1
    print(dict(flags), f"{len(res)} JPGs in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
