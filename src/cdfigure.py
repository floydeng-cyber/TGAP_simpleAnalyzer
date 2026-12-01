"""Critical-dimension sample figures for the 8 structures (raw nm, post - pre, never a deviation from a mean).

  results/figures/cd_<S>.png       recipes (W1..W9) and chip positions on one axis: change of Width and of Gap
                                   (post - pre), with the sidewall (foot) and without it (top of the sidewall);
                                   FLG and TCL have no Gap, so only the Width panel is drawn
  results/figures/hitachi_<S>.png  ours - Hitachi, per wafer: pre-etch, post-etch with and without the sidewall

Input: results/sidewall_sites.csv (sidewall.py) and results/hitachi_post_sites.csv (Hitachi's post-etch values).
Only Hitachi post-etch values measured at the 15 % threshold are used (ours is the 15 % foot); other rows are left
out and counted in the printout. W5 is never drawn "without the sidewall" (its inner edge is not found).
Not part of run.py: `python cdfigure.py [STRUCTURE ...]` (default: all 8).
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves the script's folder off sys.path

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import config  # noqa: E402
from collect import gap_ok, num, width_ok  # noqa: E402

CHIPS = ["0,0", "0,5", "0,-5", "4,0", "-4,0"]
EDGE = CHIPS[1:]
WAFERS = list(range(1, 10))
TEXT = 11
WITH, WITHOUT, PRE = "#1f4e79", "#d1603d", "#6b6b6b"
MIN_COMMON = 10


STRUCTURES = ["TGAP", "DTGAP", "TTGAP", "UL", "ETE", "TETE", "FLG", "TCL"]
NO_GAP = {"FLG", "TCL"}
HIDE_TOP = {5}  # wafers whose "without sidewall" values are not drawn


def load(structure: str) -> list[dict]:
    """Sites of one structure; Hitachi's post-etch values are replaced by the 15 % rows of hitachi_post_sites.csv."""
    res = config.ROOT_OUT / "results"
    hit = {}
    for h in csv.DictReader(open(res / "hitachi_post_sites.csv")):
        if h["structure"] == structure:
            hit[(h["wafer"], h["chip"], h["grid_col"], h["grid_row"])] = h
    rows = [r for r in csv.DictReader(open(res / "sidewall_sites.csv")) if r["structure"] == structure]
    kept = dict(w=0, g=0)
    found = dict(w=0, g=0)
    for r in rows:
        r["wafer"] = int(r["wafer"])
        r["cell"] = (r["grid_col"], r["grid_row"])
        h = hit.get((str(r["wafer"]), r["chip"], r["grid_col"], r["grid_row"]))
        for q, k in (("w", "width"), ("g", "gap")):
            r["hitachi_post_" + k] = ""
            if h and h["hitachi_post_" + k] != "":
                found[q] += 1
                if h["post_threshold_" + q] == "15":
                    r["hitachi_post_" + k] = h["hitachi_post_" + k]
                    kept[q] += 1
    print(f"{structure}: {len(rows)} sites; Hitachi post values found / at 15 % (kept): "
          f"width {found['w']}/{kept['w']}, gap {found['g']}/{kept['g']}; dropped {found['w'] - kept['w']} / "
          f"{found['g'] - kept['g']}")
    return rows


def spread(ys: list[float], lo: float, sep: float) -> list[float]:
    """Move label heights apart (order kept) so neighbours are at least `sep` apart."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for a, b in zip(order, order[1:]):
        out[b] = max(out[b], out[a] + sep)
    return out


def usable(r: dict, q: str) -> bool:
    """Site valid for Width ('w') or Gap ('g') both with and without the sidewall."""
    if q == "w":
        return width_ok(r) and np.isfinite(num(r["d_width_top"]))
    return gap_ok(r) and np.isfinite(num(r["d_gap_top"]))


def chip_values(rows: list[dict], q: str) -> tuple[dict, str]:
    """{(series, wafer, chip): median} for series 'with' / 'without'; cells restricted as described in the return note."""
    ok = [r for r in rows if usable(r, q)]
    cells = {}
    for w in WAFERS:
        by = {}
        n_chip = {}
        for r in ok:
            if r["wafer"] == w:
                by.setdefault(r["cell"], set()).add(r["chip"])
                n_chip[r["chip"]] = n_chip.get(r["chip"], 0) + 1
        have = {c for c in CHIPS if n_chip.get(c, 0) >= 5}  # a wafer may lack a chip (W9: no centre chip, most structures)
        cells[w] = {c for c, ch in by.items() if have <= ch}
    common = set.intersection(*cells.values())
    use_common = len(common) >= MIN_COMMON
    note = (f"{q}: {len(common)} cells valid on all measured chips of every wafer -> "
            f"{'common cells' if use_common else 'PER-WAFER cells (too few common)'}; per-wafer cell counts "
            + ",".join(str(len(cells[w])) for w in WAFERS))
    keep = {w: (common if use_common else cells[w]) for w in WAFERS}
    key = ("d_width", "d_width_top") if q == "w" else ("d_gap", "d_gap_top")
    out = {}
    for w in WAFERS:
        for chip in CHIPS:
            sel = [r for r in ok if r["wafer"] == w and r["chip"] == chip and r["cell"] in keep[w]]
            if sel:
                out[("with", w, chip)] = float(np.median([num(r[key[0]]) for r in sel]))
                if w not in HIDE_TOP:
                    out[("without", w, chip)] = float(np.median([num(r[key[1]]) for r in sel]))
    return out, note


def style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=TEXT, length=3)
    ax.set_xticks(WAFERS)
    ax.set_xticklabels([f"W{w}" for w in WAFERS])


def fig_cd(rows: list[dict], S: str) -> None:
    panels = [("w", "ΔWidth (nm)")] + ([] if S in NO_GAP else [("g", "ΔGap (nm)")])
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 9.5 if len(panels) == 2 else 5.4), sharex=True,
                             layout="constrained", squeeze=False)
    axes = axes[:, 0]
    for ax, (q, name) in zip(axes, panels):
        vals, note = chip_values(rows, q)
        print("cd_" + S, note)
        for ser, col, dx in (("with", WITH, -0.17), ("without", WITHOUT, 0.17)):
            xs = WAFERS
            cv = [vals.get((ser, w, "0,0"), np.nan) for w in xs]
            ax.plot([w + dx for w in xs], cv, color=col, lw=1.0, zorder=2)
            for w in WAFERS:
                ev = [vals[(ser, w, c)] for c in EDGE if (ser, w, c) in vals]
                ax.plot([w + dx] * len(ev), ev, "o", ms=7, mfc="white", mec=col, mew=1.4, ls="", zorder=3)
            ax.plot([w + dx for w in xs], cv, "s", ms=9, mfc=col, mec=col,
                    mew=1.4, ls="", zorder=4)
        ax.axhline(0, color="#8c8c8c", lw=0.8, zorder=1)
        ax.set_ylabel(name, fontsize=TEXT + 3)
        style(ax)
        ax.set_xlim(0.45, 9.45)
        ys = np.array(list(vals.values()))
        pad = 0.12 * (ys.max() - ys.min())
        ax.set_ylim(min(ys.min(), 0) - pad, max(ys.max(), 0) + pad)
        w9 = lambda s: np.mean([vals[(s, 9, c)] for c in CHIPS if (s, 9, c) in vals])  # noqa: E731
        lo, hi = ax.get_ylim()
        yl = spread([w9("with"), w9("without")], lo, 0.2 * (hi - lo))
        ax.text(9.45, yl[0], "  with\n  sidewall", color=WITH, fontsize=TEXT + 1, fontweight="bold", va="center",
                clip_on=False)
        ax.text(9.45, yl[1], "  without\n  sidewall", color=WITHOUT, fontsize=TEXT + 1, fontweight="bold",
                va="center", clip_on=False)
    axes[0].legend(handles=[Line2D([], [], marker="s", ls="", color="#444", ms=9, label="centre chip"),
                            Line2D([], [], marker="o", ls="", mfc="white", mec="#444", mew=1.4, ms=7, label="4 edge chips")],
                   loc="upper left", frameon=False, fontsize=TEXT, ncol=2, handletextpad=0.3, columnspacing=1.2)
    fig.suptitle(S, fontsize=26, fontweight="bold")
    fig.savefig(config.root_out("results", "figures", f"cd_{S}.png"), dpi=200)
    plt.close(fig)


def fig_hitachi(rows: list[dict], S: str) -> None:
    panels = [("w", "Width")] + ([] if S in NO_GAP else [("g", "Gap")])
    fig, axes = plt.subplots(1, len(panels), figsize=(15 if len(panels) == 2 else 8.5, 5.6), sharex=True,
                             layout="constrained", squeeze=False)
    axes = axes[0]
    for ax, (q, name) in zip(axes, panels):
        k = "width" if q == "w" else "gap"
        top = "post_width_top" if q == "w" else "post_gap_top"
        series = (("pre-etch", PRE, -0.24, "pre_" + k, "hitachi_pre_" + k, "pre"),
                  ("post, with sidewall", WITH, 0.0, "post_" + k, "hitachi_post_" + k, "post"),
                  ("post, without sidewall", WITHOUT, 0.24, top, "hitachi_post_" + k, "post"))
        stats = {}
        ends = {}
        for lab, col, dx, ours, theirs, kind in series:
            ms_, ss_, xs = [], [], []
            for w in WAFERS:
                d = []
                for r in ([] if (lab.endswith("without sidewall") and w in HIDE_TOP) else rows):
                    if r["wafer"] != w or not usable(r, q):
                        continue
                    a, h = num(r[ours]), num(r[theirs])
                    if np.isfinite(a) and np.isfinite(h) and h > 0 and np.isfinite(num(r[top])):
                        d.append(a - h)
                if len(d) >= 5:
                    xs.append(w)
                    ms_.append(np.mean(d))
                    ss_.append(np.std(d, ddof=1))
                    stats[(lab, w)] = (len(d), np.mean(d), np.std(d, ddof=1))
                else:
                    xs.append(w)
                    ms_.append(np.nan)
                    ss_.append(np.nan)
            xs = np.array(xs)
            ax.plot(xs + dx, ms_, color=col, lw=1.0, zorder=2)
            ax.errorbar(xs + dx, ms_, yerr=ss_, fmt="s", ms=9, mfc="white", mec=col, mew=1.4, color=col, ecolor=col,
                        elinewidth=1.2, capsize=3, ls="", zorder=3)
            ends[lab] = (col, [m for m in ms_ if np.isfinite(m)][-1] if np.isfinite(ms_).any() else 0.0)
        lo, hi = ax.get_ylim()
        R = hi - lo
        labs = list(ends)
        want = [0.08 * R, -0.08 * R, ends[labs[2]][1]]  # pre-etch and post-with sit at 0 (agree with Hitachi): stack apart
        ys = spread(want, lo, 0.1 * R)
        # keep pre above "post with": spread() only raises, so shift the pair back to straddle 0
        ys[0], ys[1] = (0.08 * R, -0.08 * R) if abs(ends[labs[2]][1]) > 0.2 * R else (ys[0], ys[1])
        for lab, y in zip(labs, ys):
            ax.text(9.5, y, "  " + lab.replace(", ", " ").replace(" sidewall", "\n  sidewall") if "post" in lab else lab,
                    color=ends[lab][0], fontsize=TEXT, fontweight="bold", va="center", clip_on=False)
        print("hitachi", name, {f"{k[0]} W{k[1]}": (v[0], round(v[1], 1), round(v[2], 1)) for k, v in stats.items()})
        ax.axhline(0, color="#8c8c8c", lw=0.9, zorder=1)
        ax.set_ylabel(f"{name}: ours − Hitachi (nm)", fontsize=TEXT + 2)
        style(ax)
        ax.set_xlim(0.4, 9.5)
    fig.suptitle(S, fontsize=26, fontweight="bold")
    fig.savefig(config.root_out("results", "figures", f"hitachi_{S}.png"), dpi=200)
    plt.close(fig)


def main() -> None:
    for S in (sys.argv[1:] or STRUCTURES):
        rows = load(S)
        fig_cd(rows, S)
        fig_hitachi(rows, S)


if __name__ == "__main__":
    main()
