"""Sidewall (bright band) width of a post-etch trace, measured from the band itself.

Top-down SEM: the post-etch mask edge is the FOOT of the sidewall (the mask follows the band's outer edge), and the
sidewall shows as a bright band just inside it. This module measures that band's width, from the foot (d = 0) to
the band's inner edge, on a profile averaged over many rows that are aligned on their own foot.

Reusable for other structures: `edge_profile` takes any list of (row, first inside column, direction) and returns the
aligned mean profile across an edge; `inner_edge` finds the band's inner edge on it by one of several definitions.
`tgap_walls` applies them to TGAP (vertical trace V's two walls, horizontal trace H's tip).

Inner-edge definitions (all local to the band, none uses the level at the middle of the line):
  steep   the steepest inward fall after the band's peak (inflection of the band's inner flank)
  half    the half-height of that same fall: between the level just before it and the one just after it
  peak    the peak position itself (a lower bound; the band's centre)
  dark    reference only (the earlier criterion): halfway from the peak to the darkest level anywhere inside
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves the script folder off sys.path

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from measure import edge_runs, runs  # noqa: E402

LEAD = 8  # px outside the foot kept in the profile (for plots)
STEEP_PX_MAX = 64  # deepest inner edge looked for (px from the foot, ~250 nm)
FALL_PX = 8  # px either side of the steepest point that make up "the fall"
MAX_PX = 72  # deepest profile sample
METHODS = ("steep", "half", "peak", "dark")


def edge_profile(img: np.ndarray, edges: list[tuple[int, int, int]], n: int = MAX_PX, sigma: float = 1.0) -> np.ndarray:
    """Mean profile across an edge. edges = (row, x0, s): x0 is the first pixel inside the trace, s = +1 if inward is
    to increasing x, -1 if to decreasing x. Sample k (k = -LEAD .. n-1) is img[row, x0 + s*k], at distance d = k + 0.5 px
    from the foot. Returns an array of length LEAD + n."""
    sm = cv2.GaussianBlur(img.astype(np.float32), (0, 0), sigma) if sigma else img.astype(np.float32)
    w = img.shape[1]
    ks = np.arange(-LEAD, n)
    acc = np.zeros(len(ks))
    for y, x0, s in edges:
        acc += sm[y, np.clip(x0 + s * ks, 0, w - 1)]
    return acc / max(len(edges), 1)


def dist(prof: np.ndarray) -> np.ndarray:
    return np.arange(-LEAD, len(prof) - LEAD) + 0.5


def inner_edge(prof: np.ndarray, method: str, limit: int | None = None) -> float | None:
    """Distance (px) from the foot to the band's inner edge, or None. `limit` caps how deep to look (px from foot)."""
    d = dist(prof)
    lim = min(limit or MAX_PX, MAX_PX)
    sel = np.flatnonzero((d > 0) & (d < lim))
    if len(sel) < 6:
        return None
    p = prof
    ip = int(sel[np.argmax(p[sel])])
    if method == "peak":
        return float(d[ip])
    g = np.gradient(p)
    hi = min(int(sel[-1]), int(np.searchsorted(d, STEEP_PX_MAX)))
    if hi - ip < 3:
        return None
    js = ip + int(np.argmin(g[ip:hi + 1]))  # steepest inward fall after the peak
    if js >= hi - 1 and hi < int(sel[-1]):  # still falling at the edge of the search range: no inner edge found
        return None  # (a fall running to the line's centre, the `limit`, is kept: the wall cannot be wider than that)
    if method == "steep":
        return float(d[js])
    if method == "half":  # half-height of that same fall: between the level just before it and the one just after
        a, b = max(ip, js - FALL_PX), min(int(sel[-1]), js + FALL_PX)
        lvl = (p[a:js + 1].max() + p[js:b + 1].min()) / 2
        for j in range(js - FALL_PX if js - FALL_PX > ip else ip, b + 1):
            if p[j] <= lvl and j > ip:
                t = min(max((p[j - 1] - lvl) / max(p[j - 1] - p[j], 1e-9), 0.0), 1.0)
                return float(d[j - 1] + t)
        return None
    if method == "dark":  # reference: half-way from the peak down to the darkest level anywhere inward (old criterion)
        lvl = (p[ip] + p[ip:sel[-1] + 1].min()) / 2
        for j in range(ip + 1, int(sel[-1]) + 1):
            if p[j] <= lvl:
                t = min(max((p[j - 1] - lvl) / max(p[j - 1] - p[j], 1e-9), 0.0), 1.0)
                return float(d[j - 1] + t)
        return None
    raise ValueError(method)


def v_edges(mask: np.ndarray):
    """Rows of the vertical trace V (the rows its Width uses) as (left, right) foot columns; None if not found."""
    h, w = mask.shape
    col_run = np.array([max((b - a for a, b in runs(mask[:, x])), default=0) for x in range(w)])
    if col_run.max() < 0.3 * h:
        return None
    cols = np.flatnonzero(col_run > 0.5 * col_run.max())
    vrun = max(np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1), key=len)
    vc = (vrun.min() + vrun.max()) // 2
    raw = []
    for y in range(int(0.12 * h), int(0.88 * h)):
        rr = [q for q in runs(mask[y]) if q[0] <= vc < q[1]]
        if rr and rr[0][1] - rr[0][0] >= 10:
            raw.append((y, rr[0][0], rr[0][1]))
    if len(raw) < 20:
        return None
    ml, mr = np.median([l for _, l, _ in raw]), np.median([r for _, _, r in raw])
    rows = [q for q in raw if abs(q[1] - ml) <= 8 and abs(q[2] - mr) <= 8]
    return rows if len(rows) >= 20 else None


def h_tip_edges(mask: np.ndarray, half: int = 5):
    """Rows around the centre of H's tip as (row, last inside column) so that inward is to decreasing x."""
    h, w = mask.shape
    bands = edge_runs(mask[:, 1])
    if len(bands) != 1 or bands[0][1] - bands[0][0] < 10:
        return None
    yc = (bands[0][0] + bands[0][1]) // 2
    out = []
    for y in range(yc - half, yc + half + 1):
        rr = [q for q in runs(mask[y]) if q[0] <= 2]
        if rr:
            out.append((y, rr[0][1] - 1))
    if len(out) < 2 * half - 1:
        return None
    tips = [x for _, x in out]
    if np.max(tips) - np.min(tips) > 6 or np.median(tips) < 95 or np.median(tips) > w - 20:
        return None
    return out


def tgap_profiles(img: np.ndarray, mask: np.ndarray) -> dict | None:
    """Aligned mean profiles across V's left and right foot and H's tip foot, plus V's half width (px)."""
    rows = v_edges(mask)
    if rows is None:
        return None
    hw = int(np.median([r - l for _, l, r in rows]) // 2)
    out = {"left": edge_profile(img, [(y, l, 1) for y, l, r in rows]),
           "right": edge_profile(img, [(y, r - 1, -1) for y, l, r in rows]), "hw": hw}
    tip = h_tip_edges(mask)
    out["tip"] = edge_profile(img, [(y, x, -1) for y, x in tip]) if tip else None
    return out


def tgap_walls(img: np.ndarray, mask: np.ndarray, nm: float, method: str) -> dict | None:
    """{'left','right','tip'} wall widths (nm; tip may be missing) by one definition."""
    pr = tgap_profiles(img, mask)
    if pr is None:
        return None
    lim = max(10, pr["hw"] - 6)
    res = {k: inner_edge(pr[k], method, lim if k != "tip" else None) for k in ("left", "right", "tip") if pr[k] is not None}
    if res.get("left") is None or res.get("right") is None:
        return None
    return {k: v * nm for k, v in res.items() if v is not None}


# ---------------------------------------------------------------- TGAP: per-site table
CHOSEN = "half"  # the definition used for the figures


def sites_table() -> list[dict]:
    """One row per paired TGAP site with sidewall widths (nm) and the top-of-sidewall CDs. Needs the masks that
    analyze/postmap already wrote; reads images only."""
    import cv2
    import tifffile

    import config
    from collect import num, read_all

    runs_ = config.find_runs()
    rows = [dict(r) for r in read_all() if r["structure"] == "TGAP"]
    out = []
    for w in sorted({int(r["wafer"]) for r in rows}):
        config.set_run("TGAP", w, runs_)
        for r in [x for x in rows if int(x["wafer"]) == w]:
            row = {k: r[k] for k in ("wafer", "chip", "grid_col", "grid_row", "pre_image", "post_image", "pre_ok",
                                     "post_ok", "pre_connected", "post_connected", "pre_merged", "post_merged",
                                     "pre_width", "post_width", "d_width", "pre_gap", "post_gap", "d_gap",
                                     "hitachi_pre_width", "hitachi_pre_gap", "hitachi_post_width",
                                     "hitachi_post_gap")}
            row["structure"] = "TGAP"
            res = {}
            mpath = config.OUT / "work/masks/post" / f"{r['post_image']}.png"
            nm = num(r["post_nm_per_px"])
            if r["post_ok"] == "True" and r["post_image"] and mpath.exists() and np.isfinite(nm):
                pr = tgap_profiles(tifffile.imread(config.image("post", r["post_image"])),
                                   cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE) > 127)
                if pr:
                    lim = max(10, pr["hw"] - 6)
                    for m in ("half", "steep"):
                        e = {k: inner_edge(pr[k], m, lim if k != "tip" else None) for k in ("left", "right", "tip")
                             if pr[k] is not None}
                        if e.get("left") is not None and e.get("right") is not None:
                            res[m] = {k: v * nm for k, v in e.items() if v is not None}
            pw, pg = num(r["post_width"]), num(r["post_gap"])
            prw, prg = num(r["pre_width"]), num(r["pre_gap"])
            for m, suffix in (("half", ""), ("steep", "_steep")):
                b = res.get(m)
                wl, wr = (b["left"], b["right"]) if b else (np.nan, np.nan)
                wt = b.get("tip", np.nan) if b else np.nan
                wtop = pw - wl - wr
                gtop = pg + wl + wt if r["post_connected"] == "False" else np.nan
                row.update({f"wall_left{suffix}": wl, f"wall_right{suffix}": wr, f"wall_tip{suffix}": wt,
                            f"post_width_top{suffix}": wtop, f"post_gap_top{suffix}": gtop,
                            f"d_width_top{suffix}": wtop - prw, f"d_gap_top{suffix}": gtop - prg})
            out.append(row)
        print(f"sidewall: W{w} done", flush=True)
    return out


def main() -> None:
    import csv

    import config

    rows = sites_table()
    path = config.root_out("results", "tgap_sidewall_sites.csv")
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.2f}" if isinstance(v, float) and np.isfinite(v) else ("" if isinstance(v, float) else v))
                         for k, v in r.items()})
    print(f"sidewall: {len(rows)} sites -> {path}")


if __name__ == "__main__":
    main()
