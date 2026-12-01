"""Review figure (TGAP only): the wafermap with the post-etch outer sidewall bands removed.

The post-etch footprint's edge is the foot of the bright sidewall band, so `post_width` and `post_gap` include
the projected sidewall width on every side. This script measures those bands and removes them, giving the
critical dimensions at the TOP of the sidewalls:

  post_width_net = post_width - band_left(V) - band_right(V)          (top CD of the vertical trace)
  post_gap_net   = post_gap   + band_left(V) + band_tip(H)            (top gap: both facing walls removed)
  d_<quantity>_net = post_<quantity>_net - pre_<quantity>

Band width: on each side of the trace, from the foot (the mask edge) to the band's inner half-height edge, i.e.
where the profile falls halfway from the band's peak to the dark inside (the definition of
etchAnalyzer-hitachi.measure.inner_cd). V uses its straight part (same rows as Width); H uses its tip's centre row.

Nothing existing is overwritten: this writes only
  results/figures/wafermap_TGAP_outerwall_removed.png
  results/wafermap_TGAP_outerwall_removed_by_chip.csv
  results/tgap_outerwall_removed_sites.csv
"""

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

import config  # noqa: E402
import wafermap as wm  # noqa: E402
from collect import gap_ok, num, read_all, width_ok  # noqa: E402
from measure import HAS_GAP, edge_runs, runs  # noqa: E402
from summarize import STYLE  # noqa: E402

STRUCTURE = "TGAP"
MIN_ROWS = 20  # rows a band needs, as the Width needs MIN_SAMPLES


def smooth(img: np.ndarray, y: int) -> np.ndarray:
    return cv2.GaussianBlur(img[y].astype(np.float32).reshape(1, -1), (0, 0), 1.5).ravel()


def _cross(prof: np.ndarray, xs, peak: float, floor: float) -> float:
    """Half-way point from the band's peak to the dark inside, walking inward along `xs`."""
    lvl = (peak + floor) / 2
    prev = xs[0]
    for x in xs[1:]:
        if prof[x] <= lvl:
            t = (prof[prev] - lvl) / max(prof[prev] - prof[x], 1e-6)
            return prev + t * (x - prev)
        prev = x
    return float(xs[-1])


def v_walls(img: np.ndarray, mask: np.ndarray, nm: float) -> dict | None:
    """Left and right sidewall-band widths of the vertical trace, and the top CD, in nm."""
    h, w = mask.shape
    col_run = np.array([max((b - a for a, b in runs(mask[:, x])), default=0) for x in range(w)])
    if col_run.max() < 0.3 * h:
        return None
    cols = np.flatnonzero(col_run > 0.5 * col_run.max())
    if not len(cols):
        return None
    vrun = max(np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1), key=len)
    vc = (vrun.min() + vrun.max()) // 2
    raw = []
    for y in range(int(0.12 * h), int(0.88 * h)):
        rr = [q for q in runs(mask[y]) if q[0] <= vc < q[1]]
        if not rr:
            continue
        l, r = rr[0]
        if r - l < 10:
            continue
        raw.append((y, l, r))
    if len(raw) < MIN_ROWS:
        return None
    ml = float(np.median([l for _, l, _ in raw]))
    mr = float(np.median([r for _, _, r in raw]))
    rows = [(y, l, r) for y, l, r in raw if abs(l - ml) <= 8 and abs(r - mr) <= 8]  # same edge filter as tgap
    wl, wr, tp = [], [], []
    for y, l, r in rows:
        prof = smooth(img, y)
        win = min(60, max(18, (r - l) // 2))
        pl = max(0, l - 3) + int(np.argmax(prof[max(0, l - 3):min(w, l + win)]))
        pr = max(0, r - win) + int(np.argmax(prof[max(0, r - win):min(w, r + 3)]))
        m0, m1 = min(pl, pr) + 8, max(pl, pr) - 8
        if m1 - m0 < 8:
            continue
        floor = float(np.min(prof[m0:m1]))
        tl = _cross(prof, np.arange(pl, m0 + 1), prof[pl], floor)  # band's inner edge on the left
        tr = _cross(prof, np.arange(pr, m1 - 1, -1), prof[pr], floor)  # ... and on the right
        if tr <= tl:
            continue
        wl.append(tl - l)
        wr.append(r - tr)
        tp.append(tr - tl)
    if len(wl) < MIN_ROWS:
        return None
    return {"wall_l": float(np.median(wl)) * nm, "wall_r": float(np.median(wr)) * nm,
            "top": float(np.median(tp)) * nm, "n": len(wl)}


def h_tip_wall(img: np.ndarray, mask: np.ndarray, nm: float) -> float | None:
    """Projected width of the H trace tip's own sidewall band, along its centre row."""
    h, w = mask.shape
    bands = edge_runs(mask[:, 1])
    if len(bands) != 1:
        return None
    r0, r1 = bands[0]
    if r1 - r0 < 10:
        return None
    yc = (r0 + r1) // 2
    rr = [q for q in runs(mask[yc]) if q[0] <= 2]
    if not rr:
        return None
    tip = rr[0][1]
    if tip < 95 or tip > w - 20:
        return None
    prof = smooth(img, yc)
    lo = max(0, tip - 70)
    pk = lo + int(np.argmax(prof[lo:tip]))
    if pk <= lo + 2 or pk >= tip - 2:
        return None
    top = float(np.median(prof[max(0, pk - 55):max(1, pk - 25)]))
    if prof[pk] - top < 20:
        return None
    lvl = (prof[pk] + top) / 2
    for x in range(pk, max(0, pk - 70), -1):
        if prof[x] <= lvl:
            den = prof[x + 1] - prof[x]
            wall = (tip - (x + ((lvl - prof[x]) / den if den > 1 else 0))) * nm
            return wall if 20 <= wall <= 150 else None
    return None


def bands_of(w: int, image: str, nm: float, cache: dict) -> dict | None:
    key = (w, image)
    if key in cache:
        return cache[key]
    out = None
    path = config.ROOT_OUT / ".work" / STRUCTURE / f"W{w}" / "work/masks/post" / f"{image}.png"
    if path.exists():
        try:
            img = tifffile.imread(config.image("post", image))
            mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) > 127
            v = v_walls(img, mask, nm)
            if v:
                v["tip"] = h_tip_wall(img, mask, nm)
                out = v
        except Exception as exc:  # noqa: BLE001 - a broken image only drops the site
            print(f"outerwall: {STRUCTURE} W{w} {image}: {exc}")
    cache[key] = out
    return out


def build():
    runs = config.find_runs()
    paired = [dict(r) for r in read_all() if r["structure"] == STRUCTURE]
    cache = {}
    for w in sorted({int(r["wafer"]) for r in paired}):
        config.set_run(STRUCTURE, w, runs)
        for r in [x for x in paired if int(x["wafer"]) == w]:
            nm = num(r["post_nm_per_px"])
            if r["post_ok"] == "True" and np.isfinite(nm) and r["post_image"]:
                bands_of(w, r["post_image"], nm, cache)
    # paired rows: replace d_width / d_gap with the wall-removed changes
    audit = []
    for r in paired:
        w = int(r["wafer"])
        nm = num(r["post_nm_per_px"])
        b = cache.get((w, r["post_image"])) if r["post_ok"] == "True" else None
        pre_w, post_w = num(r["pre_width"]), num(r["post_width"])
        pre_g, post_g = num(r["pre_gap"]), num(r["post_gap"])
        net_w = post_w - b["wall_l"] - b["wall_r"] if b else np.nan
        tip = b.get("tip") if b else None
        net_g = post_g + b["wall_l"] + tip if (b and tip and np.isfinite(post_g)
                                               and r["post_connected"] == "False") else np.nan
        r["d_width_net"] = net_w - pre_w if np.isfinite(net_w) and np.isfinite(pre_w) else np.nan
        r["d_gap_net"] = net_g - pre_g if np.isfinite(net_g) and np.isfinite(pre_g) else np.nan
        r["d_width"] = r["d_width_net"]
        r["d_gap"] = r["d_gap_net"]
        audit.append({"structure": STRUCTURE, "wafer": w, "chip": r["chip"], "grid_col": r["grid_col"],
                      "grid_row": r["grid_row"], "post_image": r["post_image"],
                      "nm_per_px": f"{nm:.4f}", "post_width": f"{post_w:.1f}" if np.isfinite(post_w) else "",
                      "wall_left": f"{b['wall_l']:.1f}" if b else "", "wall_right": f"{b['wall_r']:.1f}" if b else "",
                      "top_width": f"{b['top']:.1f}" if b else "", "post_gap": f"{post_g:.1f}" if np.isfinite(post_g) else "",
                      "htip_wall": f"{tip:.1f}" if tip else "", "n_rows": b["n"] if b else "",
                      "post_width_net": f"{net_w:.1f}" if np.isfinite(net_w) else "",
                      "post_gap_net": f"{net_g:.1f}" if np.isfinite(net_g) else "",
                      "pre_width": f"{pre_w:.1f}" if np.isfinite(pre_w) else "",
                      "pre_gap": f"{pre_g:.1f}" if np.isfinite(pre_g) else "",
                      "d_width": f"{r['d_width_net']:.1f}" if np.isfinite(r["d_width_net"]) else "",
                      "d_gap": f"{r['d_gap_net']:.1f}" if np.isfinite(r["d_gap_net"]) else ""})
    return paired, audit


# ---------------------------------------------------------------- the figure, in wafermap.py's clean large-block format


def figure(structure, paired, runs, table) -> None:
    wafers = [w for w in config.WAFERS if (structure, w) in runs]
    keys = [("width", width_ok, "Width*")] + ([("gap", gap_ok, "Gap*")] if HAS_GAP[structure] else [])
    nk = len(keys)
    fig = plt.figure(figsize=(2.1 * len(wafers) + 1.4, (2.35 + 1.1) * nk + 0.6), layout="constrained")
    outer = fig.add_gridspec(nk, 1, hspace=0.08)
    for b, (key, ok, label) in enumerate(keys):
        gs = outer[b].subgridspec(2, len(wafers), height_ratios=[1, 0.55], hspace=0.05, wspace=0.02)
        wm.block(fig, gs, structure, key, ok, label, paired, wafers, table, heads=b == 0,
                 field=f"d_{key}_net", qty_name=f"d_{key}_net")
    fig.suptitle(f"{structure} (no outer wall)", fontsize=wm.TEXT + 16, fontweight="bold")
    fig.savefig(config.root_out("results", "figures", "wafermap_TGAP_outerwall_removed.png"), dpi=300,
                bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main() -> None:
    plt.rcParams.update(STYLE)
    paired, audit = build()
    table = []
    figure(STRUCTURE, paired, config.find_runs(), table)
    with open(config.root_out("results", "wafermap_TGAP_outerwall_removed_by_chip.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    with open(config.root_out("results", "tgap_outerwall_removed_sites.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(audit[0]))
        w.writeheader()
        w.writerows(audit)
    n = sum(1 for r in audit if r["wall_left"])
    print(f"outerwall: {len(audit)} paired sites, {n} with bands; {len(table)} chip values; "
          f"figures in {config.ROOT_OUT / 'results' / 'figures'}")


if __name__ == "__main__":
    main()
