"""Ground-truth-free checks of Hitachi's and etchAnalyzer's edges, from .work/hitachi/hitachi_edge_compare.csv.

  table      per structure / kind / quantity / object: ours - Hitachi (stored value) on Hitachi's rows, the same per
             edge (dL, dR), the shares of `agree` / `level` / `peak` per edge, and ours on Hitachi's rows against
             ours from metrics_all / post_all on our own rows (rows effect)
  pitch      pre -> post change of left-flank-to-left-flank (or right-to-right) distances (the 'lo' / 'hi' objects of
             UL, FLG, TETE; TCL's inner-flank spaces): the etch keeps the pitch, so the change measures how well a
             method follows the same line through the etch. Hitachi's markers against ours.
  equiv      the Hitachi threshold at which Hitachi's own algorithm (hitachi_repro.measure, on the site's tif) would
             put its edges where ours are: left and right separately, from a sample of sites (widths, which the
             reproduction matches to < 1 nm). It turns a position difference into a level difference.
  repeat     frame-to-frame repeatability of Hitachi's algorithm (JPG vs tif) and row scatter, Hitachi's markers vs ours
  sens       how far each edge moves, in nm, per 1 % of threshold (Hitachi's algorithm on the tif): the steepness of
             the flank at the level used, pre-etch 50 %, post-etch 15 %.
`python hitachi_checks.py table|pitch|equiv|sens -s TETE -k post`.
"""

import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves the script's folder off sys.path

import config  # noqa: E402
import hitachi_compare as hc  # noqa: E402
import hitachi_repro as hr  # noqa: E402


def fnum(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def read_cmp(path=None):
    with open(path or config.hitachi_work("hitachi_edge_compare.csv")) as f:
        return [d for d in csv.DictReader(f) if d["flag"] == "ok"]


def table(cmp, structures=None, kinds=None):
    g = defaultdict(list)
    for d in cmp:
        if (not structures or d["structure"] in structures) and (not kinds or d["kind"] in kinds):
            g[(d["structure"], d["kind"], d["quantity"], d["object"])].append(d)
    print(f"{'S':6}{'kind':5}{'q':6}{'o':3}{'n':>6} | ours-H med  mean   sd | dL    dR  (mean nm) | L agree/level/peak | R agree/level/peak | lvl H/o (L) | rows effect")
    for k in sorted(g):
        v = g[k]
        c = np.array([float(d["d_cd_stored_nm"]) for d in v])
        dl = np.array([float(d["dL_nm"]) for d in v])
        dr = np.array([float(d["dR_nm"]) for d in v])
        fr = lambda s: "/".join(f"{np.mean([x[s] == a for x in v]):.2f}" for a in ("agree", "level", "peak"))  # noqa: E731
        lh = [fnum(x["level_hL"]) for x in v if fnum(x["level_hL"]) is not None]
        lo = [fnum(x["level_oL"]) for x in v if fnum(x["level_oL"]) is not None]
        both = [(float(x["ours_hrows_mean_nm"]) if k[2] == "gap" else float(x["ours_hrows_nm"])) - float(x["ours_metrics_nm"])
                for x in v if x["ours_metrics_nm"] != ""]
        eff = f"{np.median(both):+6.1f} (n={len(both)})" if both else "-"
        print(f"{k[0]:6}{k[1]:5}{k[2]:6}{k[3]:3}{len(v):6d} | {np.median(c):+7.1f} {c.mean():+6.1f} {c.std():6.1f} | {dl.mean():+6.1f} {dr.mean():+6.1f} | "
              f"{fr('attr_L')} | {fr('attr_R')} | {np.median(lh) if lh else float('nan'):.2f}/{np.median(lo) if lo else float('nan'):.2f} | {eff}")


def pitch(cmp):
    pre, post = {}, {}
    for d in cmp:
        if d["pitch_h_nm"] == "":
            continue
        key = (d["structure"], d["wafer"], d["chip"], d["grid_col"], d["grid_row"], d["object"])
        (pre if d["kind"] == "pre" else post)[key] = d
    g = defaultdict(list)
    for k, p in pre.items():
        q = post.get(k)
        if q:
            g[(k[0], k[5])].append((float(p["pitch_h_nm"]), float(q["pitch_h_nm"]), float(p["pitch_o_nm"]), float(q["pitch_o_nm"])))
    print(f"{'S':6}{'obj':4}{'n':>5} | pitch pre H | post-pre Hitachi  med  sd | post-pre ours  med  sd | (ours - H) pre   post")
    for k in sorted(g):
        a = np.array(g[k])
        dh, do = a[:, 1] - a[:, 0], a[:, 3] - a[:, 2]
        print(f"{k[0]:6}{k[1]:4}{len(a):5d} | {np.median(a[:, 0]):9.1f} | {np.median(dh):+8.1f} {dh.std():6.1f} | {np.median(do):+8.1f} {do.std():6.1f} | "
              f"{np.median(a[:, 2] - a[:, 0]):+6.1f} {np.median(a[:, 3] - a[:, 1]):+6.1f}")


def tif_row(r, folders):
    f = folders[(r["structure"], int(r["wafer"]))][r["kind"]]
    return f


def at_threshold(r, folder, t, tifs):
    """hitachi_repro.measure on the site's tif (the same field as every JPG of the site) at threshold t %."""
    rr = dict(r)
    rr["l_threshold"] = str(t)
    stem = tifs.get((r["structure"], r["wafer"], r["kind"], r["chip"], r["grid_col"], r["grid_row"]))
    if stem is None:
        return {"flag": "no tif"}
    rr["image"] = stem[:-len("02MS")] + "01MS"
    return hr.measure(rr, folder, "tif")


def equiv(cmp, recipe, n, structures, kinds, quantities=("width",)):
    """for a sample: the threshold at which Hitachi's algorithm on the tif has its left / right edge at ours."""
    folders = config.find_runs()
    tifs = hc.site_masks(recipe)
    byimg = {(r["structure"], r["wafer"], r["kind"], r["image"]): r for r in recipe}
    g = defaultdict(list)
    for d in cmp:
        if d["structure"] in structures and d["kind"] in kinds and d["quantity"] in quantities:
            g[(d["structure"], d["kind"], d["quantity"], d["object"])].append(d)
    rng = random.Random(0)
    grid = [3, 5, 8, 10, 12, 15, 18, 20, 25, 30, 35, 40, 50, 60, 70]
    print(f"{'S':6}{'kind':5}{'q':6}{'o':3}{'n':>4} | Hitachi thr | equiv. thr: L med (IQR) | R med (IQR) | repro err (nm)")
    for k in sorted(g):
        v = g[k]
        rng.shuffle(v)
        tl, tr, err = [], [], []
        for d in v[:n]:
            r = byimg[(d["structure"], d["wafer"], d["kind"], d["image"])]
            folder = tif_row(r, folders)
            base = at_threshold(r, folder, float(r["l_threshold"]), tifs)
            if base.get("flag") != "ok":
                continue
            err.append(base["repro_nm"] - float(r["value_nm"]))
            L, R = [], []
            for t in grid:
                m = at_threshold(r, folder, t, tifs)
                L.append(m.get("left_px", np.nan))
                R.append(m.get("right_px", np.nan))
            oL, oR = float(d["oL_px"]), float(d["oR_px"])
            for arr, o, out in ((np.array(L), oL, tl), (np.array(R), oR, tr)):
                ok = ~np.isnan(arr)
                if ok.sum() < 4:
                    continue
                a, gg = arr[ok], np.array(grid)[ok]
                if np.all(np.diff(a) > 0) or np.all(np.diff(a) < 0) or True:
                    # edge position against threshold is monotone (left moves in, right out, as the threshold rises)
                    o_ = np.argsort(a)
                    if a.min() <= o <= a.max():
                        out.append(float(np.interp(o, a[o_], gg[o_])))
                    else:
                        out.append(np.nan if o > a.max() or o < a.min() else np.nan)
        f = lambda x: (np.nanmedian(x), np.nanpercentile(x, 25), np.nanpercentile(x, 75)) if len(x) and not np.all(np.isnan(x)) else (np.nan,) * 3  # noqa: E731
        a, b = f(tl), f(tr)
        print(f"{k[0]:6}{k[1]:5}{k[2]:6}{k[3]:3}{len(err):4d} | {float(r['l_threshold']):6.0f}      | {a[0]:6.1f} ({a[1]:.1f}-{a[2]:.1f})   | {b[0]:6.1f} ({b[1]:.1f}-{b[2]:.1f}) | {np.median(err) if err else float('nan'):+.1f} "
              f"(out of grid L {np.isnan(tl).mean():.2f} R {np.isnan(tr).mean():.2f})")


def sens(recipe, n, structures, kinds):
    folders = config.find_runs()
    tifs = hc.site_masks(recipe)
    g = defaultdict(list)
    for r in recipe:
        if r["value_nm"] and r["grid_col"] and r["structure"] in structures and r["kind"] in kinds and r["quantity"] == "width":
            g[(r["structure"], r["kind"], r["object"])].append(r)
    rng = random.Random(1)
    print(f"{'S':6}{'kind':5}{'o':3}{'n':>4} | thr % | d(left)/d(thr) nm per %  | d(right)/d(thr) | d(CD)/d(thr)   (threshold +-3 %)")
    for k in sorted(g):
        v = g[k]
        rng.shuffle(v)
        res = []
        for r in v[:n]:
            folder = tif_row(r, folders)
            t0 = float(r["l_threshold"])
            a, b = at_threshold(r, folder, t0 - 3, tifs), at_threshold(r, folder, t0 + 3, tifs)
            if a.get("flag") == "ok" and b.get("flag") == "ok":
                px = a["_px_nm"]
                res.append(((b["left_px"] - a["left_px"]) * px / 6, (b["right_px"] - a["right_px"]) * px / 6))
        if res:
            x = np.array(res)
            cd = x[:, 1] - x[:, 0]
            print(f"{k[0]:6}{k[1]:5}{k[2]:3}{len(x):4d} | {float(v[0]['l_threshold']):4.0f}  | {np.median(x[:, 0]):+6.2f} ({np.percentile(x[:, 0], 25):+.2f}..{np.percentile(x[:, 0], 75):+.2f}) | "
                  f"{np.median(x[:, 1]):+6.2f} | {np.median(cd):+6.2f} (IQR {np.percentile(cd, 25):+.2f}..{np.percentile(cd, 75):+.2f})")


def repeat(cmp, recipe, n, structures, kinds):
    """consistency between the two frames of a site, and the scatter along the line within one frame:
    - frame: Hitachi's algorithm (the reproduction) on the JPG and on the site's tif, whose noise is independent
      (width objects only: the reproduction matches the stored values to ~1 nm there); its CD difference between
      frames is the method's repeatability. Ours cannot be repeated that way (the overlay on the JPG sits on the
      edges our rule reads); what it has is ours (tif) - Hitachi (JPG), in table, which holds both frames' noise.
    - scatter: SD over the sub-boxes of the width, Hitachi's markers against our mask edges on the same rows."""
    import cv2
    import hitachi_edges as he
    folders = config.find_runs()
    tifs = hc.site_masks(recipe)
    byimg = {(r["structure"], r["wafer"], r["kind"], r["image"]): r for r in recipe}
    g = defaultdict(list)
    for d in cmp:
        if d["structure"] in structures and d["kind"] in kinds and d["quantity"] == "width" and d["object"] == "0":
            g[(d["structure"], d["kind"])].append(d)
    rng = random.Random(2)
    print(f"{'S':6}{'kind':5}{'n':>4} | Hitachi-algorithm tif - jpg CD (nm): med  sd | row scatter SD of width (nm): Hitachi markers  ours mask")
    for k in sorted(g):
        v = g[k]
        rng.shuffle(v)
        fr, sh, so = [], [], []
        for d in v[:n]:
            r = byimg[(d["structure"], d["wafer"], d["kind"], d["image"])]
            folder = tif_row(r, folders)
            a = hr.measure(r, folder, "jpg")
            b = at_threshold(r, folder, float(r["l_threshold"]), tifs)
            if a.get("flag") == "ok" and b.get("flag") == "ok":
                fr.append(b["repro_nm"] - a["repro_nm"])
            im = cv2.imread(str(he.jpg_path(r, folder)), 0)
            mk = he.read_markers(r, im)
            stem = tifs[(r["structure"], r["wafer"], r["kind"], r["chip"], r["grid_col"], r["grid_row"])]
            mask = cv2.imread(str(config.ROOT_OUT / ".work" / r["structure"] / f"W{r['wafer']}" / "work/masks" / r["kind"] / f"{stem}.png"), 0) > 0
            if mk["flag"] != "ok":
                continue
            if mk["xy"]:
                mask = mask.T
            oL, oR = hc.our_edges(mask, mk, int(float(r["sum_lines_point"])), hc.edge_types(r))
            px = float(r["field_um"]) * 1000 / 512
            ok = ~np.isnan(oL) & ~np.isnan(oR)
            if ok.sum() > 5:
                sh.append(np.std(mk["R"][ok] - mk["L"][ok]) * px)
                so.append(np.std(oR[ok] - oL[ok]) * px)
        if fr:
            print(f"{k[0]:6}{k[1]:5}{len(fr):4d} | {np.median(fr):+6.2f} {np.std(fr):5.2f} | {np.median(sh):6.1f} {np.median(so):6.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["table", "pitch", "equiv", "sens", "repeat"])
    ap.add_argument("-s", "--structures", nargs="*")
    ap.add_argument("-k", "--kinds", nargs="*", choices=["pre", "post"])
    ap.add_argument("-n", type=int, default=40)
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    structs = a.structures or config.STRUCTURES
    kinds = a.kinds or ["pre", "post"]
    if a.what == "table":
        table(read_cmp(a.csv), a.structures, a.kinds)
    elif a.what == "pitch":
        pitch(read_cmp(a.csv))
    elif a.what == "equiv":
        equiv(read_cmp(a.csv), hr.read_rows(), a.n, structs, kinds)
    elif a.what == "repeat":
        repeat(read_cmp(a.csv), hr.read_rows(), a.n, structs, kinds)
    else:
        sens(hr.read_rows(), a.n, structs, kinds)


if __name__ == "__main__":
    main()
