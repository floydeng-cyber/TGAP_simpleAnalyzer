"""Optional summary figure step: raw Ours - Hitachi (nm) difference across all structures and wafers.

Reads ROOT_OUT/results/metrics_all.csv and writes:
  ROOT_OUT/results/figures/compare_hitachi_summary.png
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

import config  # noqa: E402
from collect import gap_ok, num, read_all, width_ok  # noqa: E402
from measure import HAS_GAP, line_width  # noqa: E402
from summarize import STYLE  # noqa: E402

INK, MUTED, HOLDOUT = "#1a1a1a", "#8c8c8c", "#2166ac"
TEXT = 10


def _diffs_by_wafer(rows: list[dict], filter_fn, diff_fn) -> tuple[list[float], list[float], list[float]]:
    mu, sd, all_d = [], [], []
    for w in config.WAFERS:
        ds = []
        for r in rows:
            if int(r["wafer"]) == w and filter_fn(r):
                d = diff_fn(r)
                if np.isfinite(d):
                    ds.append(d)
        all_d.extend(ds)
        if ds:
            mu.append(float(np.mean(ds)))
            sd.append(float(np.std(ds, ddof=1)) if len(ds) > 1 else 0.0)
        else:
            mu.append(np.nan)
            sd.append(np.nan)
    return mu, sd, all_d


def _panel_data(rows: list[dict]) -> tuple[list[tuple], list[tuple], list[tuple]]:
    row1 = []
    for s in config.STRUCTURES:
        f = lambda r, st=s: r["structure"] == st and r["pre_ok"] == "True" and line_width(st, r["pre_merged"])  # noqa: E731
        d = lambda r: (num(r["pre_width"]) - num(r["hitachi_pre_width"])  # noqa: E731
                       if num(r["hitachi_pre_width"]) > 0 else np.nan)
        row1.append((s, *_diffs_by_wafer(rows, f, d)))

    row2 = []
    for s in [st for st in config.STRUCTURES if HAS_GAP[st]]:
        f = lambda r, st=s: r["structure"] == st and r["pre_ok"] == "True" and r["pre_connected"] == "False"  # noqa: E731
        d = lambda r: (num(r["pre_gap"]) - num(r["hitachi_pre_gap"])  # noqa: E731
                       if num(r["hitachi_pre_gap"]) > 0 else np.nan)
        row2.append((s, *_diffs_by_wafer(rows, f, d)))

    row3 = [
        (
            "TGAP Post Width",
            *_diffs_by_wafer(
                rows,
                lambda r: r["structure"] == "TGAP" and r["post_ok"] == "True" and line_width("TGAP", r["post_merged"]),
                lambda r: num(r["post_width"]) - num(r["hitachi_post_width"]) if num(r["hitachi_post_width"]) > 0 else np.nan,
            ),
        ),
        (
            "TGAP Post Gap",
            *_diffs_by_wafer(
                rows,
                lambda r: r["structure"] == "TGAP" and r["post_ok"] == "True" and r["post_connected"] == "False",
                lambda r: num(r["post_gap"]) - num(r["hitachi_post_gap"]) if num(r["hitachi_post_gap"]) > 0 else np.nan,
            ),
        ),
        (
            "TGAP ΔWidth",
            *_diffs_by_wafer(
                rows,
                lambda r: r["structure"] == "TGAP" and width_ok(r),
                lambda r: ((num(r["post_width"]) - num(r["pre_width"]))
                           - (num(r["hitachi_post_width"]) - num(r["hitachi_pre_width"]))
                           if num(r["hitachi_pre_width"]) > 0 and num(r["hitachi_post_width"]) > 0 else np.nan),
            ),
        ),
        (
            "TGAP ΔGap",
            *_diffs_by_wafer(
                rows,
                lambda r: r["structure"] == "TGAP" and gap_ok(r),
                lambda r: ((num(r["post_gap"]) - num(r["pre_gap"]))
                           - (num(r["hitachi_post_gap"]) - num(r["hitachi_pre_gap"]))
                           if num(r["hitachi_pre_gap"]) > 0 and num(r["hitachi_post_gap"]) > 0 else np.nan),
            ),
        ),
    ]
    return row1, row2, row3


def _row_ylim(panels: list[tuple]) -> tuple[float, float]:
    lo = min(m - s for _, mu, sd, _ in panels for m, s in zip(mu, sd) if np.isfinite(m) and np.isfinite(s))
    hi = max(m + s for _, mu, sd, _ in panels for m, s in zip(mu, sd) if np.isfinite(m) and np.isfinite(s))
    lo = min(lo, 0.0)
    hi = max(hi, 0.0)
    span = max(hi - lo, 10.0)
    return float(np.floor((lo - 0.12 * span) / 5) * 5), float(np.ceil((hi + 0.28 * span) / 5) * 5)


def _draw_panel(ax, title: str, mu: list[float], sd: list[float], all_d: list[float],
                ylim: tuple[float, float], show_ylabel: bool, row_label: str) -> None:
    xs = np.arange(1, len(config.WAFERS) + 1)
    ax.axhline(0, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.plot(xs, mu, color=INK, lw=1.0, zorder=2)

    train_idx = [i for i, w in enumerate(config.WAFERS) if w != config.HOLDOUT_WAFER]
    hold_idx = [i for i, w in enumerate(config.WAFERS) if w == config.HOLDOUT_WAFER]

    ax.errorbar(xs[train_idx], [mu[i] for i in train_idx], yerr=[sd[i] for i in train_idx],
                fmt="s", color=INK, mfc="white", mec=INK, ms=6.0, mew=1.3,
                elinewidth=0.9, capsize=2.8, ls="none", zorder=3)
    ax.errorbar(xs[hold_idx], [mu[i] for i in hold_idx], yerr=[sd[i] for i in hold_idx],
                fmt="s", color=HOLDOUT, mfc=HOLDOUT, mec=HOLDOUT, ms=6.5, mew=1.0,
                elinewidth=1.1, capsize=2.8, ls="none", zorder=4)

    g_mu = float(np.mean(all_d)) if all_d else np.nan
    g_sd = float(np.std(all_d, ddof=1)) if len(all_d) > 1 else np.nan
    if np.isfinite(g_mu):
        g_mu_clean = 0.0 if abs(round(g_mu, 1)) == 0 else g_mu
        note = f"all: {g_mu_clean:+.1f} ± {g_sd:.1f} nm".replace("-", "−")
        ax.text(0.04, 0.94, note, transform=ax.transAxes, ha="left", va="top", fontsize=9.5, color=INK,
                bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85), zorder=5)

    ax.set_title(title, fontsize=12, fontweight="bold", pad=5)
    ax.set_ylim(*ylim)
    ax.set_xlim(0.3, len(config.WAFERS) + 0.7)
    ax.set_xticks(xs, [f"W{w}" for w in config.WAFERS])
    ax.tick_params(labelsize=TEXT)
    if show_ylabel:
        ax.set_ylabel(row_label, fontsize=TEXT + 1)
    else:
        ax.tick_params(labelleft=False)


def main() -> None:
    rows = read_all()
    plt.rcParams.update(STYLE)
    row1, row2, row3 = _panel_data(rows)

    fig = plt.figure(figsize=(23.5, 11.2))
    outer = fig.add_gridspec(3, 1, hspace=0.34, top=0.84, bottom=0.05, left=0.045, right=0.985)

    gs1 = outer[0].subgridspec(1, 8, wspace=0.08)
    ylim1 = _row_ylim(row1)
    for j, (title, mu, sd, all_d) in enumerate(row1):
        _draw_panel(fig.add_subplot(gs1[0, j]), title, mu, sd, all_d, ylim1, j == 0, "Pre-etch Width\n(nm)")

    gs2 = outer[1].subgridspec(1, 8, wspace=0.08)
    ylim2 = _row_ylim(row2)
    for j, (title, mu, sd, all_d) in enumerate(row2):
        _draw_panel(fig.add_subplot(gs2[0, j]), title, mu, sd, all_d, ylim2, j == 0, "Pre-etch Gap\n(nm)")

    gs3 = outer[2].subgridspec(1, 4, wspace=0.10)
    ylim3 = _row_ylim(row3)
    for j, (title, mu, sd, all_d) in enumerate(row3):
        _draw_panel(fig.add_subplot(gs3[0, j]), title, mu, sd, all_d, ylim3, j == 0, "TGAP Post / Δ\n(nm)")

    handles = [
        Line2D([0], [0], marker="s", ms=6.5, mfc="white", mec=INK, mew=1.3, ls="none", label="W1–W8 (train)"),
        Line2D([0], [0], marker="s", ms=7.0, mfc=HOLDOUT, mec=HOLDOUT, ls="none",
               label=f"W{config.HOLDOUT_WAFER} (held out)"),
        Line2D([0], [0], color=MUTED, lw=0.9, ls=(0, (4, 3)), label="Ours = Hitachi (0 nm)"),
    ]
    fig.suptitle("Ours − Hitachi (nm)", fontsize=TEXT + 16, fontweight="bold", y=0.96)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.905), ncol=3,
               fontsize=TEXT + 1, frameon=False, handletextpad=0.5, columnspacing=2.2)

    out_path = config.root_out("results", "figures", "compare_hitachi_summary.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"compare_hitachi: wrote {out_path}")


if __name__ == "__main__":
    main()
