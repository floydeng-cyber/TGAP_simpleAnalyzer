"""Hitachi CD-SEM's own critical dimensions, extracted from the .msr files and drawn as wafer maps.

The same maps as wafermap.py (whose drawing this reuses), from Hitachi's measurements instead of ours:
  - pre-etch, every structure and wafer: 5 chips x 36 cells (the Cornell-corrected files; a _COR file wins);
  - post-etch, TGAP only: 17 chips (45 on Wafer 1), so TGAP also gets the change through etch (post - pre, on
    the 5 chips measured both times, cell by cell).
Width is Hitachi's first Line width (Mean'), Gap its Gap result (pairs.read_msr). A site's cell (grid column and
row, the design) follows from its coordinate in the chip: the 6 x 6 cells sit 50 um apart; the post-etch run
places them a few um off the pre-etch one, so cells are counted from each file's own first column and row.

Only the chips in KEEP (centre and arms) are drawn (and averaged), each as a block BLOCK_SCALE (x, y) dies large so it and its value (0.1 nm) can be read.

Rows of a block (one per critical dimension): TGAP - the change through etch; the other structures -
pre-etch. Under it, the wafer means (+- SD across chips): the between-wafer level.

Also one figure per wafer with every structure's pre-etch maps side by side (wafer_figures).

Writes ROOT_OUT/results/hitachi_cd.csv (one row per Hitachi site), ROOT_OUT/results/figures/
hitachi_wafermap_<structure>.png and ROOT_OUT/results/figures/hitachi_wafer_W<n>.png.
"""

import csv
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

import config  # noqa: E402
from measure import HAS_GAP  # noqa: E402
from pairs import read_msr  # noqa: E402
from summarize import STYLE  # noqa: E402
from wafermap import (BLOCK_FONT, BLOCK_SCALE, INK, KEEP, MUTED, TEXT, chip_values, colorbar,  # noqa: E402
                      scale_limit, strip, wafer, wafer_levels)

PITCH = 50  # um between cells


def msr_files(structure: str) -> dict[tuple[str, int], object]:
    """{("pre"|"post", wafer): .msr path}"""
    out = {}
    for p in sorted(config.PRE_MSR_DIR.glob(f"*-{structure}_Jan20_W*.msr")):
        w = int(re.search(r"_W(\d)", p.name).group(1))
        if p.name.endswith("_COR.msr") or ("pre", w) not in out:
            out[("pre", w)] = p
    d = config.POST_MSR_DIR.get(structure)
    if d is not None:
        for p in sorted(d.glob(f"*-{structure}_Mar20_W*.msr")):
            out[("post", int(re.search(r"_W(\d)", p.name).group(1)))] = p
    return out


def sites(path, structure, kind, w) -> list[dict]:
    m = read_msr(path)
    x0, y0 = min(k[1] for k in m), min(k[2] for k in m)
    return [{"structure": structure, "wafer": w, "kind": kind, "chip": chip,
             "grid_col": round((cx - x0) / PITCH) + 1, "grid_row": round((cy - y0) / PITCH) + 1,
             "x_um": cx, "y_um": cy, "width": v["width"], "gap": v["gap"]}
            for (chip, cx, cy), v in sorted(m.items())]


def value(r, key) -> float:
    v = r[key]
    return float(v) if v != "" and float(v) > 0 else np.nan


def change(pre: list[dict], post: list[dict], key) -> list[dict]:
    """post - pre per (chip, cell), where both were measured."""
    at = {(r["chip"], r["grid_col"], r["grid_row"]): r for r in pre}
    out = []
    for r in post:
        p = at.get((r["chip"], r["grid_col"], r["grid_row"]))
        if p is not None:
            d = value(r, key) - value(p, key)
            out.append({**r, key: d if np.isfinite(d) else ""})
    return out


def block(fig, gs, structure, key, label, data, wafers, rows, table, heads: bool) -> None:
    """heads: write W1..W9 over the first row (only the figure's top row has them)."""
    data = {k: [r for r in v if r["chip"] in KEEP] for k, v in data.items()}
    maps, means = {}, {}
    for kind, _ in rows:
        raw = {}
        for w in wafers:
            if kind == "d":
                rs = change(data.get(("pre", w), []), data.get(("post", w), []), key)
                raw[w] = chip_values(rs, lambda r: float(r[key]) if r[key] != "" else np.nan)
            else:
                raw[w] = chip_values(data.get((kind, w), []), lambda r: value(r, key))
        m_k, mu_k = wafer_levels(raw, wafers)
        for w in wafers:
            maps[(kind, w)], means[(kind, w)] = m_k[w], mu_k[w]
    devs = [[abs(v - means[k]) for v, _ in vals.values()] for k, (vals, _) in maps.items()]
    if not any(devs):
        return
    lim = scale_limit(devs)
    norm = Normalize(-lim, lim)
    axes_maps = []
    for i, (kind, title) in enumerate(rows):
        for j, w in enumerate(wafers):
            ax = fig.add_subplot(gs[i, j])
            vals, common = maps[(kind, w)]
            m = means[(kind, w)]
            wafer(ax, vals, m, norm, scale=BLOCK_SCALE, fontsize=BLOCK_FONT, grid=False, fmt="+.1f")
            if heads and i == 0:
                ax.set_title(f"W{w}", fontsize=TEXT + 2, pad=3)
            axes_maps.append(ax)
            for c, (v, n) in vals.items():
                table.append({"structure": structure, "quantity": f"{kind}_{key}", "wafer": w, "chip": c,
                              "median": f"{v:.1f}", "deviation": f"{v - m:.1f}", "n_cells": n,
                              "common_cells": common})
        first = fig.axes[-len(wafers)]
        first.text(-0.06, 0.5, title, transform=first.transAxes, rotation=90, ha="right", va="center", fontsize=TEXT + 1)
    kind, title = rows[0]
    name = f"Δ{label}" if kind == "d" else f"{title}"
    mu = [means[(kind, w)] for w in wafers]
    sd = [float(np.std([v for v, _ in maps[(kind, w)][0].values()], ddof=1)) if len(maps[(kind, w)][0]) > 1 else 0.0
          for w in wafers]
    strip(fig.add_subplot(gs[len(rows), :]), wafers, mu, sd, f"{name}\n(nm)")
    colorbar(fig, axes_maps, norm, lim, len(rows), f"{label}: deviation from\nits wafer's mean (nm)")


def wafer_figures(pre: dict) -> None:
    """One figure per wafer: every structure's pre-etch Width and Gap on it, side by side.

    pre: {(structure, wafer): sites}. Columns are the structures, rows Width and Gap (FLG and TCL have none);
    each map shows the chips' deviations from that structure's mean on this wafer, the mean written under it.
    A row shares one colour scale over every wafer's figure, so the figures can be compared with each other."""
    keys = [("width", "Width"), ("gap", "Gap")]
    maps = {}
    for (s, w), rows in pre.items():
        rows = [r for r in rows if r["chip"] in KEEP]
        for key, _ in keys:
            if key == "width" or HAS_GAP[s]:
                devs_w, cell_med = chip_values(rows, lambda r, k=key: value(r, k))
                level = float(np.mean(list(cell_med.values()))) if cell_med else np.nan
                vals = {c: (level + d, n) for c, (d, n) in devs_w.items()} if np.isfinite(level) else {}
                mean = float(np.mean([v for v, _ in vals.values()])) if vals else np.nan
                maps[(s, w, key)] = (vals, mean)
    lims = {key: scale_limit([[abs(v - m) for v, _ in vals.values()] for (_, _, k), (vals, m) in maps.items()
                              if k == key]) for key, _ in keys}
    norms = {key: Normalize(-lim, lim) for key, lim in lims.items()}
    structures = [s for s in config.STRUCTURES if any(k[0] == s for k in pre)]
    for w in sorted({w for _, w in pre}):
        fig = plt.figure(figsize=(2.1 * len(structures) + 1.4, 2.75 * len(keys) + 0.9), layout="constrained")
        gs = fig.add_gridspec(len(keys), len(structures), wspace=0.02, hspace=0.06)
        for i, (key, label) in enumerate(keys):
            row_axes = []
            for j, s in enumerate(structures):
                ax = fig.add_subplot(gs[i, j])
                row_axes.append(ax)
                if i == 0:
                    ax.set_title(s, fontsize=TEXT + 3, pad=4)
                if (s, w, key) not in maps:
                    ax.axis("off")
                    ax.text(0.5, 0.5, f"no {label}", transform=ax.transAxes, ha="center", va="center",
                            fontsize=TEXT, color=MUTED)
                    continue
                vals, mean = maps[(s, w, key)]
                wafer(ax, vals, mean, norms[key], scale=BLOCK_SCALE, fontsize=BLOCK_FONT, grid=False, fmt="+.1f")
                mtxt = "no data" if not np.isfinite(mean) else f"mean = {mean:.0f} nm"
                ax.text(0.5, -0.02, mtxt, transform=ax.transAxes, ha="center", va="top", fontsize=TEXT, color=INK)
            row_axes[0].text(-0.06, 0.5, f"Pre-etch {label}", transform=row_axes[0].transAxes, rotation=90,
                             ha="right", va="center", fontsize=TEXT + 1)
            colorbar(fig, row_axes, norms[key], lims[key], 1,
                     f"{label}: deviation from\nthe structure's mean (nm)", fraction=0.01)
        fig.suptitle(f"Hitachi W{w}", fontsize=TEXT + 16, fontweight="bold")
        fig.savefig(config.root_out("results", "figures", f"hitachi_wafer_W{w}.png"), dpi=300, bbox_inches="tight",
                    pad_inches=0.06)
        plt.close(fig)


def figure(structure, data, table) -> None:
    wafers = sorted({w for _, w in data})
    has_post = any(k == "post" for k, _ in data)
    # with post-etch values, only the change: on the 5 chips drawn the post-etch deviations are the change's plus
    # the pre-etch ones, which are a few nm, so a post-etch row would nearly repeat it
    rows = [("d", "Δ (post − pre)")] if has_post else [("pre", "Pre-etch")]
    keys = [("width", "Width")] + ([("gap", "Gap")] if HAS_GAP[structure] else [])
    nk, nr = len(keys), len(rows)
    fig = plt.figure(figsize=(2.1 * len(wafers) + 1.4, (2.35 * nr + 1.1) * nk + 0.6), layout="constrained")
    outer = fig.add_gridspec(nk, 1, hspace=0.08)
    for b, (key, label) in enumerate(keys):
        gs = outer[b].subgridspec(nr + 1, len(wafers), height_ratios=[1] * nr + [0.55], hspace=0.05, wspace=0.02)
        block(fig, gs, structure, key, label, data, wafers,
              [(k, f"{t} {label}" if k != "d" else f"Δ{label}") for k, t in rows], table, heads=b == 0)
    fig.suptitle(f"Hitachi {structure}", fontsize=TEXT + 16, fontweight="bold")
    fig.savefig(config.root_out("results", "figures", f"hitachi_wafermap_{structure}.png"), dpi=300,
                bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main() -> None:
    plt.rcParams.update(STYLE)
    all_sites, table, pre = [], [], {}
    for s in config.STRUCTURES:
        data = {k: sites(p, s, *k) for k, p in msr_files(s).items()}
        for v in data.values():
            all_sites += v
        figure(s, data, table)
        pre.update({(s, w): v for (k, w), v in data.items() if k == "pre"})
        print(f"hitachimap {s}: " + ", ".join(f"{k} W{w} {len(v)}" for (k, w), v in sorted(data.items())), flush=True)
    with open(config.root_out("results", "hitachi_cd.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_sites[0]))
        w.writeheader()
        w.writerows(all_sites)
    with open(config.root_out("results", "hitachi_wafermap_by_chip.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    wafer_figures(pre)
    print(f"hitachimap: {len(all_sites)} sites, figures in {config.ROOT_OUT / 'results' / 'figures'}")

