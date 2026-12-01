"""Step 5 (all runs): one table of every site of every run, and a summary per run.

Which sites count (used by the overview figures too):
  - Width: measurable before and after etch, a Width both times, and for ETE/TETE/TCL not merged either time
            (then the Width is a block's; measure.BLOCK_IF_MERGED);
  - Gap:   the same, and open both times (a neck closes it; the paper leaves those out as well).

Writes to ROOT_OUT:
  metrics_all.csv     every run's metrics.csv, one after the other
  summary_by_run.csv  per structure and wafer: how many sites count, mean and SD of Width and Gap before and
                      after etch and of their changes, and the agreement with Hitachi (pre-etch: every structure;
                      post-etch: TGAP, the only structure Hitachi measured after etch)
"""

import csv

import numpy as np

import config
from analyze import COLS
from measure import HAS_GAP, line_width


def num(x) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def width_ok(r) -> bool:
    return r["pre_ok"] == "True" and r["post_ok"] == "True" and np.isfinite(num(r["pre_width"])) \
        and np.isfinite(num(r["post_width"])) and line_width(r["structure"], r["pre_merged"]) \
        and line_width(r["structure"], r["post_merged"])


def gap_ok(r) -> bool:
    return HAS_GAP[r["structure"]] and r["pre_ok"] == "True" and r["post_ok"] == "True" \
        and r["pre_connected"] == "False" and r["post_connected"] == "False" \
        and np.isfinite(num(r["pre_gap"])) and np.isfinite(num(r["post_gap"]))


def read_all() -> list[dict]:
    return list(csv.DictReader(open(config.ROOT_OUT / "results" / "metrics_all.csv")))


def agreement(ours, theirs) -> dict:
    ours, theirs = np.asarray(ours, float), np.asarray(theirs, float)
    s = np.isfinite(ours) & np.isfinite(theirs) & (theirs > 0)
    if s.sum() < 3:
        return {"n": int(s.sum()), "offset": np.nan, "sd": np.nan, "r": np.nan}
    d = ours[s] - theirs[s]
    return {"n": int(s.sum()), "offset": float(d.mean()), "sd": float(d.std(ddof=1)),
            "r": float(np.corrcoef(ours[s], theirs[s])[0, 1])}


def mean_sd(v) -> tuple[float, float]:
    v = np.asarray([x for x in v if np.isfinite(x)])
    return (float(v.mean()) if len(v) else np.nan, float(v.std(ddof=1)) if len(v) > 1 else np.nan)


def summary(rows: list[dict]) -> dict:
    w = [r for r in rows if width_ok(r)]
    g = [r for r in rows if gap_ok(r)]
    out = {"n_pairs": len(rows), "n_width": len(w), "n_gap": len(g),
           "n_pre_ok": sum(r["pre_ok"] == "True" for r in rows), "n_post_ok": sum(r["post_ok"] == "True" for r in rows),
           "n_merged_pre": sum(r["pre_merged"] == "True" for r in rows),
           "n_merged_post": sum(r["post_merged"] == "True" for r in rows),
           "n_neck_pre": sum(r["pre_connected"] == "True" for r in rows),
           "n_neck_post": sum(r["post_connected"] == "True" for r in rows)}
    for k, rs in (("pre_width", w), ("post_width", w), ("d_width", w), ("pre_gap", g), ("post_gap", g), ("d_gap", g)):
        out[f"{k}_mean"], out[f"{k}_sd"] = mean_sd(num(r[k]) for r in rs)
    pre_ok = [r for r in rows if r["pre_ok"] == "True"]
    post_ok = [r for r in rows if r["post_ok"] == "True"]
    for name, rs, kind in (("pre", pre_ok, "pre"), ("post", post_ok, "post")):
        lw = [r for r in rs if line_width(r["structure"], r[f"{kind}_merged"])]
        a = agreement([num(r[f"{kind}_width"]) for r in lw], [num(r[f"hitachi_{kind}_width"]) for r in lw])
        out.update({f"hit_{name}_width_{k}": v for k, v in a.items()})
        open_ = [r for r in rs if r[f"{kind}_connected"] == "False"]
        a = agreement([num(r[f"{kind}_gap"]) for r in open_], [num(r[f"hitachi_{kind}_gap"]) for r in open_])
        out.update({f"hit_{name}_gap_{k}": v for k, v in a.items()})
    return out


def main() -> None:
    rows, summ = [], []
    runs = config.find_runs()
    for s, w in runs:
        path = config.ROOT_OUT / ".work" / s / f"W{w}" / "metrics.csv"
        if not path.exists():
            print(f"collect: {s} W{w} has no metrics.csv")
            continue
        rs = list(csv.DictReader(open(path)))
        rows += rs
        summ.append({"structure": s, "wafer": w, **summary(rs)})
    with open(config.root_out("results", "metrics_all.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=COLS)
        wr.writeheader()
        wr.writerows(rows)
    with open(config.root_out("results", "summary_by_run.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(summ[0]))
        wr.writeheader()
        wr.writerows([{k: (f"{v:.2f}" if isinstance(v, float) and np.isfinite(v) else "" if isinstance(v, float) else v)
                       for k, v in r.items()} for r in summ])
    print(f"collect: {len(rows)} sites from {len(summ)} runs")
    for s in config.STRUCTURES:
        rs = [r for r in rows if r["structure"] == s]
        if not rs:
            continue
        a = summary(rs)
        line = (f"collect: {s:6s} {a['n_width']}/{a['n_pairs']} with Width, {a['n_gap']} with Gap; "
                f"vs Hitachi pre W {a['hit_pre_width_offset']:+.1f} ± {a['hit_pre_width_sd']:.1f} nm (r {a['hit_pre_width_r']:.3f})")
        if HAS_GAP[s]:
            line += f", G {a['hit_pre_gap_offset']:+.1f} ± {a['hit_pre_gap_sd']:.1f} nm (r {a['hit_pre_gap_r']:.3f})"
        if a["hit_post_width_n"]:
            line += (f"; post W {a['hit_post_width_offset']:+.1f} ± {a['hit_post_width_sd']:.1f}, "
                     f"G {a['hit_post_gap_offset']:+.1f} ± {a['hit_post_gap_sd']:.1f} nm")
        print(line)
