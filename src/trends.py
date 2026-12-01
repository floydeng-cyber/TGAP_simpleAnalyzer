"""Optional summary figure step: Pre -> Post CD dumbbell trends across all 8 structures and 9 wafers.

Reads ROOT_OUT/results/metrics_all.csv (filtered with collect.width_ok / collect.gap_ok to match
summary_by_run.csv) and writes two figures to ROOT_OUT/results/figures/:
  - trend_pre_post_width.png  (2 x 4 grid, all 8 structures)
  - trend_pre_post_gap.png    (2 x 3 grid, the 6 structures with Gap)
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

import config  # noqa: E402
from collect import gap_ok, num, read_all, width_ok  # noqa: E402
from measure import HAS_GAP  # noqa: E402
from summarize import STYLE  # noqa: E402

INK = "#1a1a1a"
WIDTH_POST, WIDTH_BAR = "#b2182b", "#f4a582"
GAP_POST, GAP_BAR = "#2166ac", "#92c5de"
TEXT = 10


def _wafer_means(rows: list[dict], structure: str, key: str, ok) -> tuple[list[float], list[float], list[float]]:
    pre_m, post_m, d_m = [], [], []
    rs = [r for r in rows if r["structure"] == structure and ok(r)]
    for w in config.WAFERS:
        rw = [r for r in rs if int(r["wafer"]) == w]
        if rw:
            pre_vals = [num(r[f"pre_{key}"]) for r in rw]
            post_vals = [num(r[f"post_{key}"]) for r in rw]
            d_vals = [num(r[f"d_{key}"]) for r in rw]
            pre_m.append(float(np.nanmean(pre_vals)))
            post_m.append(float(np.nanmean(post_vals)))
            d_m.append(float(np.nanmean(d_vals)))
        else:
            pre_m.append(np.nan)
            post_m.append(np.nan)
            d_m.append(np.nan)
    return pre_m, post_m, d_m


def _fmt_delta(d: float) -> str:
    val = 0.0 if abs(round(d)) == 0 else d
    return f"{val:+.0f}".replace("-", "−")


def _plot_grid(rows: list[dict], structures: list[str], key: str, ok, nrows: int, ncols: int,
               title: str, post_color: str, bar_color: str, out_name: str) -> None:
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(4.2 * ncols + 0.8, 3.8 * nrows + 1.35),
        sharex=True, sharey=True,
    )
    axes_flat = np.asarray(axes).ravel()
    xs = np.arange(1, len(config.WAFERS) + 1)

    series = {s: _wafer_means(rows, s, key, ok) for s in structures}
    all_vals = [v for s in structures for arr in series[s][:2] for v in arr if np.isfinite(v)]
    y_min, y_max = min(all_vals), max(all_vals)
    span = y_max - y_min
    if key == "width":
        ylim = (max(0.0, np.floor((y_min - 0.10 * span) / 20) * 20), np.ceil((y_max + 0.18 * span) / 20) * 20)
    else:
        ylim = (max(0.0, np.floor((y_min - 0.18 * span) / 20) * 20), np.ceil((y_max + 0.10 * span) / 20) * 20)
    y_offset = 0.032 * (ylim[1] - ylim[0])

    for idx, s in enumerate(structures):
        ax = axes_flat[idx]
        pre_m, post_m, d_m = series[s]
        for x, pre_v, post_v, d_v in zip(xs, pre_m, post_m, d_m):
            if not (np.isfinite(pre_v) and np.isfinite(post_v)):
                continue
            ax.plot([x, x], [pre_v, post_v], color=bar_color, lw=2.8, solid_capstyle="round", zorder=2)
            ax.plot(x, pre_v, marker="o", ms=7.5, mfc="white", mec=INK, mew=1.5, ls="none", zorder=3)
            ax.plot(x, post_v, marker="s", ms=7.5, mfc=post_color, mec=post_color, mew=1.0, ls="none", zorder=4)
            if key == "width":
                y_txt = max(pre_v, post_v) + y_offset
                va = "bottom"
            else:
                y_txt = min(pre_v, post_v) - y_offset
                va = "top"
            ax.text(x, y_txt, _fmt_delta(d_v), ha="center", va=va, fontsize=9.5, color=INK, zorder=5)

        ax.set_title(s, fontsize=13, fontweight="bold", pad=6)
        ax.set_ylim(*ylim)
        ax.set_xlim(0.35, len(config.WAFERS) + 0.65)
        ax.set_xticks(xs, [f"W{w}" for w in config.WAFERS])
        ax.tick_params(labelsize=TEXT)
        ax.grid(axis="y", color="#ecece8", lw=0.6, zorder=0)
        if idx % ncols == 0:
            ax.set_ylabel("CD (nm)", fontsize=TEXT + 1)

    for idx in range(len(structures), len(axes_flat)):
        axes_flat[idx].axis("off")

    handles = [
        Line2D([0], [0], marker="o", ms=7.5, mfc="white", mec=INK, mew=1.5, ls="none", label="Pre-etch"),
        Line2D([0], [0], marker="s", ms=7.5, mfc=post_color, mec=post_color, ls="none", label="Post-etch"),
    ]
    fig.suptitle(title, fontsize=TEXT + 16, fontweight="bold", y=0.98)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.925), ncol=2,
               fontsize=TEXT + 1, frameon=False, handletextpad=0.5, columnspacing=2.0)
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.07, top=0.84, wspace=0.08, hspace=0.18)
    fig.savefig(config.root_out("results", "figures", out_name), dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def main() -> None:
    rows = read_all()
    plt.rcParams.update(STYLE)
    _plot_grid(
        rows, list(config.STRUCTURES), "width", width_ok, 2, 4,
        "Pre → Post Width", WIDTH_POST, WIDTH_BAR, "trend_pre_post_width.png",
    )
    gap_structures = [s for s in config.STRUCTURES if HAS_GAP[s]]
    _plot_grid(
        rows, gap_structures, "gap", gap_ok, 2, 3,
        "Pre → Post Gap", GAP_POST, GAP_BAR, "trend_pre_post_gap.png",
    )
    print(f"trends: wrote trend_pre_post_width.png and trend_pre_post_gap.png to {config.ROOT_OUT / 'results' / 'figures'}")


if __name__ == "__main__":
    main()
