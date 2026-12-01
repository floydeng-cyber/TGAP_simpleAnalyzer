"""Hitachi's POST-etch Width and Gap for every site, read from the measurement JPGs' text files (hitachi_recipe.csv).

Only TGAP has post-etch .msr values; the other structures have just the per-image values in
`<image>-01MS.jpg_cnd/cond.txt`, which hitachi_recipe.py collects. This step turns them into one row per site.

Rule (validated on pre-etch, where the same rows reproduce the .msr values behind metrics_all's hitachi_pre_*):
- Width: the row with AMP object 0. Pre-etch it equals the .msr value (|diff| < 1 nm at 91-100 % of sites per
  structure and column) and is the line our Width measures (ours - object 0 is -6 ... +4 nm per column; the
  exception is col 1 of the merged-block structures). Objects 1, 2, 3 (TCL line 2, TETE / UL / FLG other lines)
  are other lines and are not used; they only count towards n_objects.
- Gap: the (only) gap row of the site.
- A site has one row per object and quantity; the recipe threshold of the used row is kept (post is mostly 15 %,
  some images 20 %, a few FLG / TCL 50 %): the foot our post edge uses is 15 %, so rows with another threshold
  are flagged by post_threshold_*.
- TGAP: where metrics_all has Hitachi's post .msr value (the 5 paired chips) it is used (source "msr"), otherwise
  the JPG value (source "jpg"). JPG and .msr differ by more than 1 nm at about 10 % of TGAP sites.
- Empty values (Hitachi measured nothing) stay empty.

Writes ROOT_OUT/results/hitachi_post_sites.csv and prints ours - Hitachi (post_ok, not merged / not connected).
"""

import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves the script's folder off sys.path

import config  # noqa: E402

COLS = ["structure", "wafer", "chip", "grid_col", "grid_row", "hitachi_post_width", "hitachi_post_gap",
        "post_threshold_w", "post_threshold_g", "n_objects", "source"]


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def build(recipe_rows, metrics) -> list[dict]:
    sites = defaultdict(dict)
    nobj = defaultdict(set)
    for r in recipe_rows:
        if r["kind"] != "post" or not r["quantity"] or not r["grid_col"]:
            continue
        k = (r["structure"], r["wafer"], r["chip"], r["grid_col"], r["grid_row"])
        if r["quantity"] == "width":
            nobj[k].add(r["object"])
            if r["object"] != "0":
                continue
        sites[k][r["quantity"]] = (num(r["value_nm"]), r["l_threshold"])
    out = []
    for k, d in sorted(sites.items(), key=lambda kv: (kv[0][0], int(kv[0][1]), kv[0][2], int(kv[0][3]), int(kv[0][4]))):
        w, g = d.get("width", (None, "")), d.get("gap", (None, ""))
        src = "jpg"
        m = metrics.get(k)
        if k[0] == "TGAP" and m and (num(m["hitachi_post_width"]) is not None or num(m["hitachi_post_gap"]) is not None):
            src = "msr"
            w = (num(m["hitachi_post_width"]), w[1]) if num(m["hitachi_post_width"]) is not None else w
            g = (num(m["hitachi_post_gap"]), g[1]) if num(m["hitachi_post_gap"]) is not None else g
        out.append(dict(zip(COLS, [*k, "" if w[0] is None else f"{w[0]:.2f}", "" if g[0] is None else f"{g[0]:.2f}",
                                   w[1], g[1], max(len(nobj[k]), 1) if k in nobj else 0, src])))
    return out


def report(sites, metrics) -> None:
    H = {(s["structure"], s["wafer"], s["chip"], s["grid_col"], s["grid_row"]): s for s in sites}
    for q in ("width", "gap"):
        print(f"\nours - Hitachi post {q} (nm): mean +- SD (n); per wafer means W1..W9")
        for S in config.STRUCTURES if hasattr(config, "STRUCTURES") else sorted({k[0] for k in H}):
            nh = sum(num(s[f"hitachi_post_{q}"]) is not None for s in sites if s["structure"] == S)
            d, pw = [], defaultdict(list)
            for k, m in metrics.items():
                if k[0] != S or m["post_ok"] != "True" or k not in H:
                    continue
                if (m["post_merged"] if q == "width" else m["post_connected"]) == "True":
                    continue
                o, h = num(m[f"post_{q}"]), num(H[k][f"hitachi_post_{q}"])
                if o is not None and h is not None:
                    d.append(o - h)
                    pw[int(k[1])].append(o - h)
            if len(d) > 1:
                print(f"{S:6s} sites with value {nh:5d}  {st.mean(d):+7.1f} +- {st.pstdev(d):5.1f} (n={len(d)})  "
                      + " ".join(f"{st.mean(pw[w]):+.0f}" if pw[w] else "  na" for w in range(1, 10)))


def main() -> None:
    recipe = list(csv.DictReader(open(config.root_out("results/hitachi_recipe.csv"))))
    metrics = {(r["structure"], r["wafer"], r["chip"], r["grid_col"], r["grid_row"]): r
               for r in csv.DictReader(open(config.root_out("results/metrics_all.csv")))}
    sites = build(recipe, metrics)
    with open(config.root_out("results/hitachi_post_sites.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(sites)
    print(f"hitachi_post: {len(sites)} sites")
    report(sites, metrics)


if __name__ == "__main__":
    main()
