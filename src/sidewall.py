"""Sidewall (bright band) width of a post-etch trace, measured from the band itself.

Top-down SEM: the post-etch mask edge is the FOOT of the sidewall (the mask follows the band's outer edge), and the
sidewall shows as a bright band just inside it. This module measures that band's width, from the foot (d = 0) to
the band's inner edge, on a profile averaged over many rows that are aligned on their own foot.

Reusable for other structures: `edge_profile` takes any list of (row, first inside column, direction) and returns the
aligned mean profile across an edge; `inner_edge` finds the band's inner edge on it by one of several definitions.
`tgap_walls` applies them to TGAP (vertical trace V's two walls, horizontal trace H's tip); `site_profiles` does the
same for every structure, on the very lines and rows its Width and Gap are measured on (measure.PROBE records them).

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

import measure  # noqa: E402
from measure import edge_runs, run_at, runs  # noqa: E402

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


def v_edges(mask: np.ndarray, skip: np.ndarray | None = None):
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
        if skip is not None and skip[y]:
            continue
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


# ---------------------------------------------------------------- every structure
# A profile set is {"a", "b", "tip", "face"}: (profile, depth limit px) of the two walls beside the measured line (Width),
# and of the two facing edges of the Gap: the line's tip and the thing it faces (V's wall, U's bottom, the other tip).
Pr = tuple  # (profile, limit)


def tgap_set(img: np.ndarray, mask: np.ndarray) -> dict | None:
    pr = tgap_profiles(img, mask)
    if pr is None:
        return None
    lim = max(10, pr["hw"] - 6)
    return {"a": (pr["left"], lim), "b": (pr["right"], lim), "face": (pr["left"], lim),
            "tip": (pr["tip"], None) if pr["tip"] is not None else None}


def tip_edges(comp: np.ndarray, yc: int, from_left: bool, half: int = 5):
    """Rows around a line's centre row as (row, last inside column, inward step) at its tip; None if the tip is ragged."""
    w = comp.shape[1]
    out = []
    for y in range(yc - half, yc + half + 1):
        if not 0 <= y < comp.shape[0]:
            continue
        rr = [q for q in runs(comp[y]) if (q[0] <= 2 if from_left else q[1] >= w - 2)]
        if rr:
            out.append((y, rr[0][1] - 1, -1) if from_left else (y, rr[-1][0], 1))
    if len(out) < 2 * half - 1:
        return None
    xs = [x for _, x, _ in out]
    if np.max(xs) - np.min(xs) > 6 or not 40 < np.median(xs) < w - 40:
        return None
    return out


def line_edges(lines: list) -> tuple[list, list, int] | None:
    """Both side edges of horizontal lines [(comp, centre row, columns)] on the transposed image: (col, row, step)."""
    top, bot, hws = [], [], []
    for comp, yc, cols in lines:
        for x in cols:
            r = run_at(comp[:, x], yc)
            if r is not None and r[0] <= yc + 3 and r[1] > yc - 3:  # the rows measure.thickness counts
                top.append((x, r[0], 1))
                bot.append((x, r[1] - 1, -1))
                hws.append((r[1] - r[0]) // 2)
    if len(hws) < 5:
        return None
    return top, bot, int(np.median(hws))


def track_edges(track: list) -> tuple[list, list, int] | None:
    if len(track) < 5:
        return None
    return ([(y, a, 1) for y, (a, b) in track], [(y, b - 1, -1) for y, (a, b) in track],
            int(np.median([(b - a) // 2 for _, (a, b) in track])))


def u_bottom_edges(mask: np.ndarray, probe_h: list) -> tuple[list, int] | None:
    """UL (rotated, tongue from the left): the U's bottom facing the tongue's tip, on the tongue's rows."""
    rows = []
    for e in probe_h:
        if e["tip"] is None:
            return None
        r0, r1 = e["band"]
        for y in range(r0, r1):
            rr = [q for q in runs(mask[y]) if q[0] >= e["tip"] + 2 and q[1] - q[0] >= 10]
            if rr:
                rows.append((y, rr[0][0], rr[0][1]))
    if len(rows) < 20:
        return None
    ml, mr = np.median([l for _, l, _ in rows]), np.median([r for _, _, r in rows])
    rows = [q for q in rows if abs(q[1] - ml) <= 8 and abs(q[2] - mr) <= 8]
    if len(rows) < 20:
        return None
    return [(y, l, 1) for y, l, r in rows], int(np.median([r - l for _, l, r in rows]) // 2)


def site_profiles(structure: str, img: np.ndarray, mask: np.ndarray, nm: float) -> tuple[dict | None, dict]:
    """Profile set across the walls of the lines a site's Width and Gap are measured on, plus the measurement itself.
    Looks at the mask exactly as measure.measure does (so UL is turned a quarter), and takes the rows/columns from
    measure.PROBE. Anything not found is left out of the set."""
    if structure == "TGAP":
        return tgap_set(img, mask), {}
    measure.PROBE.clear()
    res = measure.measure(mask, structure, nm, post=True)
    if not res["ok"]:
        return None, res
    pb = dict(measure.PROBE)
    handler, _, turns = measure.RECIPES[structure]
    img = np.rot90(img, turns)
    mask = np.rot90(mask.astype(bool), turns)
    it, out = np.ascontiguousarray(img.T), {}

    def put(key, edges, im, lim):
        if edges:
            out[key] = (edge_profile(im, edges), lim)

    if handler in ("flg", "tcl"):
        te = track_edges(pb.get("track", []))
        if te:
            put("a", te[0], img, max(10, te[2] - 6))
            put("b", te[1], img, max(10, te[2] - 6))
        return out or None, res
    if handler in ("tgap", "ul"):
        if "h" not in pb:  # an early-return measurement (connected block, residue): no geometry kept
            return None, res
        hs = pb["h"]
        if structure != "UL":
            skip = np.zeros(mask.shape[0], bool)
            for r0, r1 in pb["bands"]:
                skip[max(0, r0 - 12):r1 + 12] = True
            rows = v_edges(mask, skip if len(pb["bands"]) > 1 else None)
            if rows:
                hw = int(np.median([r - l for _, l, r in rows]) // 2)
                lim = max(10, hw - 6)
                put("a", [(y, l, 1) for y, l, r in rows], img, lim)
                put("b", [(y, r - 1, -1) for y, l, r in rows], img, lim)
                out["face"] = out.get("a")
        else:  # UL: the tongue's sides, its tip, and the U's bottom beside the tip
            le = line_edges([(e["comp"], e["yc"], e["cols"]) for e in hs])
            if le:
                put("a", le[0], it, max(10, le[2] - 6))
                put("b", le[1], it, max(10, le[2] - 6))
            ub = u_bottom_edges(mask, hs)
            if ub:
                put("face", ub[0], img, max(10, ub[1] - 6))
        if not pb["merged"] and not pb["connected"]:
            tes = [tip_edges(e["comp"], e["yc"], True) for e in hs]
            tes = [t for t in tes if t]
            if tes and len(tes) == len(hs):
                put("tip", [q for t in tes for q in t], img, None)
        return out or None, res
    # ETE / TETE: the lines' sides, and the two tips of each gap
    if "lines" not in pb:
        return None, res
    le = line_edges(pb["lines"])
    if le:
        put("a", le[0], it, max(10, le[2] - 6))
        put("b", le[1], it, max(10, le[2] - 6))
    if not pb["connected"] and pb["tips"]:
        tl = [tip_edges(lm, yc, True) for lm, rm, yc in pb["tips"]]
        tr = [tip_edges(rm, yc, False) for lm, rm, yc in pb["tips"]]
        if all(tl) and all(tr):
            put("tip", [q for t in tl for q in t], img, None)
            put("face", [q for t in tr for q in t], img, None)
    return out or None, res


def set_walls(pr: dict | None, method: str, nm: float, strict: bool) -> dict:
    """px -> nm wall widths {'a','b','tip','face'} (NaN where the inner edge was not found). strict (TGAP): a Width wall
    missing on either side leaves everything out."""
    w = {k: np.nan for k in ("a", "b", "tip", "face")}
    if pr:
        for k, v in pr.items():
            if v is None:
                continue
            e = inner_edge(v[0], method, v[1])
            if e is not None:
                w[k] = e * nm
    if strict and not (np.isfinite(w["a"]) and np.isfinite(w["b"])):
        w = {k: np.nan for k in w}
    return w


# ---------------------------------------------------------------- per-site table
CHOSEN = "half"  # the definition used for the figures
STRUCTURES = ("TGAP", "DTGAP", "TTGAP", "UL", "ETE", "TETE", "FLG", "TCL")
KEEP = ("wafer", "chip", "grid_col", "grid_row", "pre_image", "post_image", "pre_ok", "post_ok", "pre_connected",
        "post_connected", "pre_merged", "post_merged", "pre_width", "post_width", "d_width", "pre_gap", "post_gap",
        "d_gap", "hitachi_pre_width", "hitachi_pre_gap", "hitachi_post_width", "hitachi_post_gap")


def sites_table(structures=STRUCTURES) -> list[dict]:
    """One row per paired site with sidewall widths (nm) and the top-of-sidewall CDs. Needs the masks that
    analyze/postmap already wrote; reads images only. wall_left/right: the two sides of the measured line (TGAP: V's
    left and right; UL: the tongue's; ETE/TETE: all lines'; FLG/TCL: the line's); wall_tip and wall_face: the two edges
    facing across the Gap (TGAP: H's tip and V's left wall; UL: tongue tip, U's bottom; ETE/TETE: left tips, right tips)."""
    import tifffile

    import config
    from collect import num, read_all

    runs_ = config.find_runs()
    allrows = [dict(r) for r in read_all()]
    out = []
    for S in structures:
        rows = [r for r in allrows if r["structure"] == S]
        for w in sorted({int(r["wafer"]) for r in rows}):
            config.set_run(S, w, runs_)
            for r in [x for x in rows if int(x["wafer"]) == w]:
                row = {k: r[k] for k in KEEP}
                row["structure"] = S
                res, note = {}, ""
                mpath = config.OUT / "work/masks/post" / f"{r['post_image']}.png"
                nm = num(r["post_nm_per_px"])
                pr = None
                if r["post_ok"] == "True" and r["post_image"] and mpath.exists() and np.isfinite(nm):
                    pr, mres = site_profiles(S, tifffile.imread(config.image("post", r["post_image"])),
                                             cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE) > 127, nm)
                    if mres and abs(mres["width"] - num(r["post_width"])) > 0.5 and np.isfinite(num(r["post_width"])):
                        note = "remeasure differs"
                    if pr is None:
                        note = note or "no lines found"
                else:
                    note = "no post mask"
                pw, pg = num(r["post_width"]), num(r["post_gap"])
                prw, prg = num(r["pre_width"]), num(r["pre_gap"])
                row["note"] = note
                for m, suffix in (("half", ""), ("steep", "_steep")):
                    b = set_walls(pr, m, nm, S == "TGAP")
                    wl, wr, wt, wf = b["a"], b["b"], b["tip"], b["face"]
                    wtop = pw - wl - wr if measure.line_width(S, r["post_merged"]) else np.nan
                    gtop = pg + wf + wt if r["post_connected"] == "False" else np.nan
                    row.update({f"wall_left{suffix}": wl, f"wall_right{suffix}": wr, f"wall_tip{suffix}": wt,
                                f"wall_face{suffix}": wf, f"post_width_top{suffix}": wtop,
                                f"post_gap_top{suffix}": gtop, f"d_width_top{suffix}": wtop - prw,
                                f"d_gap_top{suffix}": gtop - prg})
                out.append(row)
            print(f"sidewall: {S} W{w} done", flush=True)
    return out


def write(rows: list[dict], path, drop=()) -> None:
    import csv

    keys = [k for k in rows[0] if k not in drop]
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{r[k]:.2f}" if isinstance(r[k], float) and np.isfinite(r[k])
                             else ("" if isinstance(r[k], float) else r[k])) for k in keys})


def main() -> None:
    import config

    rows = sites_table()
    path = config.root_out("results", "sidewall_sites.csv")
    write(rows, path)
    # TGAP alone, in the columns the TGAP-only table always had (cdfigure's input)
    extra = {k for k in rows[0] if "wall_face" in k or k == "note"}
    write([r for r in rows if r["structure"] == "TGAP"], config.root_out("results", "tgap_sidewall_sites.csv"), extra)
    print(f"sidewall: {len(rows)} sites -> {path}")


if __name__ == "__main__":
    main()
