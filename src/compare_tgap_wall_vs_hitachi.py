"""TGAP comparison: with sidewall (foot) vs. without sidewall (top CD) against Hitachi CD-SEM.

Outputs one clean 2 x 2 figure:
  analysisOutput/etch/results/figures/compare_tgap_wall_vs_hitachi.png
    Top row:    Post-etch Width (nm) and Post-etch Gap (nm), with Pre-etch mean reference
    Bottom row: ΔWidth = post - pre (nm) and ΔGap = post - pre (nm), with y = 0 reference
  Three curves in every panel across W1-W9:
    - Hitachi CD-SEM (dark grey dashed, hollow diamond)
    - Ours, with sidewall / foot (crimson solid, filled square)
    - Ours, without sidewall / top CD (blue solid, hollow circle)
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves script dir off sys.path

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import config  # noqa: E402
from summarize import STYLE  # noqa: E402

INK = "#1a1a1a"
MUTED = "#6b6b6b"
HIT_COLOR = "#4d4d4d"
FOOT_COLOR = "#b2182b"
TOP_COLOR = "#2166ac"
BAND_FILL = "#dce6f2"
TEXT = 10


def fnum(x) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def load_data() -> dict[str, dict[int, tuple[float, float]]]:
    """Return {series_key: {wafer: (mean, sd)}} over matched TGAP sites."""
    metrics = {
        (int(r["wafer"]), r["chip"], r["grid_col"], r["grid_row"]): r
        for r in csv.DictReader(open(config.ROOT_OUT / "results" / "metrics_all.csv"))
        if r["structure"] == "TGAP"
    }
    ow_rows = list(csv.DictReader(open(config.ROOT_OUT / "results" / "tgap_outerwall_removed_sites.csv")))

    keys = (
        "pre_w", "post_w_foot", "post_w_top", "hit_post_w",
        "d_w_foot", "d_w_top", "hit_d_w",
        "pre_g", "post_g_foot", "post_g_top", "hit_post_g",
        "d_g_foot", "d_g_top", "hit_d_g",
    )
    by_w = {k: {w: [] for w in config.WAFERS} for k in keys}

    for r in ow_rows:
        w = int(r["wafer"])
        mr = metrics.get((w, r["chip"], r["grid_col"], r["grid_row"]))
        if mr is None:
            continue

        pre_w, h_pre_w = fnum(r["pre_width"]), fnum(mr["hitachi_pre_width"])
        pw_f, pw_t, h_pw = fnum(r["post_width"]), fnum(r["post_width_net"]), fnum(mr["hitachi_post_width"])
        if np.isfinite(pw_f) and np.isfinite(pw_t) and np.isfinite(h_pw) and h_pw > 0:
            by_w["post_w_foot"][w].append(pw_f)
            by_w["post_w_top"][w].append(pw_t)
            by_w["hit_post_w"][w].append(h_pw)
            if np.isfinite(pre_w) and np.isfinite(h_pre_w) and h_pre_w > 0:
                by_w["pre_w"][w].append(pre_w)
                by_w["d_w_foot"][w].append(pw_f - pre_w)
                by_w["d_w_top"][w].append(pw_t - pre_w)
                by_w["hit_d_w"][w].append(h_pw - h_pre_w)

        pre_g, h_pre_g = fnum(r["pre_gap"]), fnum(mr["hitachi_pre_gap"])
        pg_f, pg_t, h_pg = fnum(r["post_gap"]), fnum(r["post_gap_net"]), fnum(mr["hitachi_post_gap"])
        if (mr["pre_connected"] == "False" and mr["post_connected"] == "False"
                and np.isfinite(pg_f) and np.isfinite(pg_t) and np.isfinite(h_pg) and h_pg > 0):
            by_w["post_g_foot"][w].append(pg_f)
            by_w["post_g_top"][w].append(pg_t)
            by_w["hit_post_g"][w].append(h_pg)
            if np.isfinite(pre_g) and np.isfinite(h_pre_g) and h_pre_g > 0:
                by_w["pre_g"][w].append(pre_g)
                by_w["d_g_foot"][w].append(pg_f - pre_g)
                by_w["d_g_top"][w].append(pg_t - pre_g)
                by_w["hit_d_g"][w].append(h_pg - h_pre_g)

    out = {}
    for k, wm in by_w.items():
        out[k] = {
            w: (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0) if v else (np.nan, np.nan)
            for w, v in wm.items()
        }
    return out


def plot_panel(ax, wafers, xs, hit_s, foot_s, top_s, title, ylabel, pre_s=None, zero_line=False) -> None:
    y_hit = np.array([hit_s[w][0] for w in wafers])
    y_foot = np.array([foot_s[w][0] for w in wafers])
    y_top = np.array([top_s[w][0] for w in wafers])

    # Shade between foot and top to visually represent total projected sidewall width
    ax.fill_between(xs, y_foot, y_top, color=BAND_FILL, alpha=0.45, zorder=1)

    if pre_s is not None:
        y_pre = np.array([pre_s[w][0] for w in wafers])
        ax.plot(xs, y_pre, color="#8c8c8c", lw=1.1, ls=":", marker=".", ms=5, zorder=2, label="Pre-etch")

    if zero_line:
        ax.axhline(0, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)

    ax.plot(xs, y_hit, color=HIT_COLOR, lw=1.4, ls="--", marker="D", ms=7.5, mfc="white", mew=1.4, zorder=4,
            label="Hitachi")
    ax.plot(xs, y_foot, color=FOOT_COLOR, lw=1.6, marker="s", ms=7.0, mfc=FOOT_COLOR, mec=FOOT_COLOR, zorder=3,
            label="Ours (with sidewall)")
    ax.plot(xs, y_top, color=TOP_COLOR, lw=1.6, marker="o", ms=7.5, mfc="white", mew=1.6, zorder=5,
            label="Ours (without sidewall)")

    # Direct integer annotations for the mean gap between foot and top, and foot vs Hitachi
    diff_fh = float(np.nanmean(y_foot - y_hit))
    diff_ft = float(np.nanmean(np.abs(y_foot - y_top)))
    ax.text(
        0.02, 0.96,
        f"with wall − Hitachi: {diff_fh:+.1f} nm   |   sidewall shift: {diff_ft:.0f} nm".replace("-", "−"),
        transform=ax.transAxes, ha="left", va="top", fontsize=TEXT, color=INK,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.85),
    )

    ax.set_title(title, fontsize=TEXT + 3, fontweight="bold", pad=6)
    ax.set_ylabel(ylabel, fontsize=TEXT + 1)
    ax.set_xlim(-0.45, len(wafers) - 0.55)
    ax.set_xticks(xs, [f"W{w}" for w in wafers])
    ax.tick_params(labelsize=TEXT)
    ax.grid(axis="y", color="#ecece8", lw=0.6, zorder=0)

    # Extra top headroom for the summary badge
    lo, hi = ax.get_ylim()
    span = hi - lo
    ax.set_ylim(lo - 0.06 * span, hi + 0.14 * span)


def main() -> int:
    plt.rcParams.update(STYLE)
    data = load_data()
    wafers = config.WAFERS
    xs = np.arange(len(wafers))

    fig, axs = plt.subplots(2, 2, figsize=(14.5, 9.2))
    plot_panel(axs[0, 0], wafers, xs, data["hit_post_w"], data["post_w_foot"], data["post_w_top"],
               "Post-etch Width", "Width (nm)", pre_s=data["pre_w"])
    plot_panel(axs[0, 1], wafers, xs, data["hit_post_g"], data["post_g_foot"], data["post_g_top"],
               "Post-etch Gap", "Gap (nm)", pre_s=data["pre_g"])
    plot_panel(axs[1, 0], wafers, xs, data["hit_d_w"], data["d_w_foot"], data["d_w_top"],
               "ΔWidth (post − pre)", "ΔWidth (nm)", zero_line=True)
    plot_panel(axs[1, 1], wafers, xs, data["hit_d_g"], data["d_g_foot"], data["d_g_top"],
               "ΔGap (post − pre)", "ΔGap (nm)", zero_line=True)

    fig.suptitle("TGAP: With vs. Without Sidewall vs. Hitachi", fontsize=TEXT + 14, fontweight="bold", y=0.985)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    # Order legend cleanly: Hitachi, Ours (with sidewall), Ours (without sidewall), Pre-etch
    order = [1, 2, 3, 0]
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=4, fontsize=TEXT + 1, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.89))

    out_path = config.root_out("results", "figures", "compare_tgap_wall_vs_hitachi.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"compare_tgap_wall_vs_hitachi: wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
