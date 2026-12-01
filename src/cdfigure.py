"""TGAP critical-dimension sample figures (raw nm, post - pre, never a deviation from a mean).

  results/figures/cd_TGAP.png       recipes (W1..W9) and chip positions on one axis: change of Width and of Gap
                                    (post - pre), with the sidewall (foot) and without it (top of the sidewall)
  results/figures/hitachi_TGAP.png  ours - Hitachi, per wafer, pre-etch, post-etch with and without the sidewall

Input: results/tgap_sidewall_sites.csv (sidewall.py). Prints the site-selection rule that was used.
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


def load() -> list[dict]:
    rows = list(csv.DictReader(open(config.ROOT_OUT / "results" / "tgap_sidewall_sites.csv")))
    for r in rows:
        r["wafer"] = int(r["wafer"])
        r["cell"] = (r["grid_col"], r["grid_row"])
        r["structure"] = "TGAP"
    return rows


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
        for r in ok:
            if r["wafer"] == w:
                by.setdefault(r["cell"], set()).add(r["chip"])
        cells[w] = {c for c, ch in by.items() if set(CHIPS) <= ch}
    common = set.intersection(*cells.values())
    use_common = len(common) >= MIN_COMMON
    note = (f"{q}: {len(common)} cells valid on all 5 chips of every wafer -> "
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
                out[("without", w, chip)] = float(np.median([num(r[key[1]]) for r in sel]))
    return out, note


def style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=TEXT, length=3)
    ax.set_xticks(WAFERS)
    ax.set_xticklabels([f"W{w}" for w in WAFERS])


def fig_cd(rows: list[dict]) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 9.5), sharex=True, layout="constrained")
    for ax, q, name in ((axes[0], "w", "ΔWidth (nm)"), (axes[1], "g", "ΔGap (nm)")):
        vals, note = chip_values(rows, q)
        print("cd_TGAP", note)
        for ser, col, dx in (("with", WITH, -0.17), ("without", WITHOUT, 0.17)):
            xs = [w for w in WAFERS if (ser, w, "0,0") in vals]
            ax.plot([w + dx for w in xs], [vals[(ser, w, "0,0")] for w in xs], color=col, lw=1.0, zorder=2)
            for w in WAFERS:
                ev = [vals[(ser, w, c)] for c in EDGE if (ser, w, c) in vals]
                ax.plot([w + dx] * len(ev), ev, "o", ms=7, mfc="white", mec=col, mew=1.4, ls="", zorder=3)
            ax.plot([w + dx for w in xs], [vals[(ser, w, "0,0")] for w in xs], "s", ms=9, mfc=col, mec=col,
                    mew=1.4, ls="", zorder=4)
        ax.axhline(0, color="#8c8c8c", lw=0.8, zorder=1)
        ax.set_ylabel(name, fontsize=TEXT + 3)
        style(ax)
        ax.set_xlim(0.45, 9.45)
        ys = np.array(list(vals.values()))
        pad = 0.12 * (ys.max() - ys.min())
        ax.set_ylim(min(ys.min(), 0) - pad, max(ys.max(), 0) + pad)
        w9 = lambda s: np.mean([vals[(s, 9, c)] for c in CHIPS if (s, 9, c) in vals])  # noqa: E731
        ax.text(9.45, w9("with"), "  with\n  sidewall", color=WITH, fontsize=TEXT + 1, fontweight="bold", va="center",
                clip_on=False)
        ax.text(9.45, w9("without"), "  without\n  sidewall", color=WITHOUT, fontsize=TEXT + 1, fontweight="bold",
                va="center", clip_on=False)
    axes[0].legend(handles=[Line2D([], [], marker="s", ls="", color="#444", ms=9, label="centre chip"),
                            Line2D([], [], marker="o", ls="", mfc="white", mec="#444", mew=1.4, ms=7, label="4 edge chips")],
                   loc="upper left", frameon=False, fontsize=TEXT, ncol=2, handletextpad=0.3, columnspacing=1.2)
    fig.suptitle("TGAP", fontsize=26, fontweight="bold")
    fig.savefig(config.root_out("results", "figures", "cd_TGAP.png"), dpi=200)
    plt.close(fig)


def fig_hitachi(rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), sharex=True, layout="constrained")
    for ax, q, name in ((axes[0], "w", "Width"), (axes[1], "g", "Gap")):
        k = "width" if q == "w" else "gap"
        top = "post_width_top" if q == "w" else "post_gap_top"
        series = (("pre-etch", PRE, -0.24, "pre_" + k, "hitachi_pre_" + k, "pre"),
                  ("post, with sidewall", WITH, 0.0, "post_" + k, "hitachi_post_" + k, "post"),
                  ("post, without sidewall", WITHOUT, 0.24, top, "hitachi_post_" + k, "post"))
        stats = {}
        for lab, col, dx, ours, theirs, kind in series:
            ms_, ss_, xs = [], [], []
            for w in WAFERS:
                d = []
                for r in rows:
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
            xs = np.array(xs)
            ax.plot(xs + dx, ms_, color=col, lw=1.0, zorder=2)
            ax.errorbar(xs + dx, ms_, yerr=ss_, fmt="s", ms=9, mfc="white", mec=col, mew=1.4, color=col, ecolor=col,
                        elinewidth=1.2, capsize=3, ls="", zorder=3)
            lastm = ms_[-1]
            lastm = {"pre-etch": 30.0, "post, with sidewall": -30.0}.get(lab, lastm)
            ax.text(9.5, lastm, "  " + lab.replace(", ", " ").replace(" sidewall", "\n  sidewall") if "post" in lab else lab, color=col, fontsize=TEXT, fontweight="bold",
                    va="center", clip_on=False)
        print("hitachi", name, {f"{k[0]} W{k[1]}": (v[0], round(v[1], 1), round(v[2], 1)) for k, v in stats.items()})
        ax.axhline(0, color="#8c8c8c", lw=0.9, zorder=1)
        ax.set_ylabel(f"{name}: ours − Hitachi (nm)", fontsize=TEXT + 2)
        style(ax)
        ax.set_xlim(0.4, 9.5)
    fig.suptitle("TGAP", fontsize=26, fontweight="bold")
    fig.savefig(config.root_out("results", "figures", "hitachi_TGAP.png"), dpi=200)
    plt.close(fig)


def main() -> None:
    rows = load()
    fig_cd(rows)
    fig_hitachi(rows)


if __name__ == "__main__":
    main()
