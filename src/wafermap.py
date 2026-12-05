"""Step 7 (all runs): where on the wafer the critical dimensions change, every wafer, one figure per structure.

Two kinds of variation are mixed in the chip values: between wafers (each was etched differently: W5 changes
least, by 50-60 nm, for every structure) and within a wafer (centre against edge, a few to 30 nm). They are
drawn apart in the clean, large-block layout shared with hitachimap.py:
  - one row per critical dimension (ΔWidth and, where present, ΔGap on the 5 paired chips: centre and 4 arms),
    each chip coloured by its deviation from its wafer's mean and labelled (0.1 nm) with its raw Δ value;
  - a connected wafer-mean strip (± SD across chips) underneath, with a single-line grand mean reference.

A chip's deviation is computed cell-by-cell against each cell's wafer median (so missing narrow designs on one
chip do not shift it), then centred on the 5-chip mean. A wafer's baseline level uses the cells shared across
all wafers (or the wafer's own cells if fewer than MIN_COMMON are shared).

Writes ROOT_OUT/figures/wafermap_<structure>.png and ROOT_OUT/wafermap_by_chip.csv; the optional
step `wafers` (wafers.py) writes figures/wafer_W<n>.png.
"""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

import config  # noqa: E402
from collect import gap_ok, num, read_all, width_ok  # noqa: E402
from measure import HAS_GAP  # noqa: E402
from summarize import STYLE  # noqa: E402

MIN_COMMON = 10
MIN_CELLS = 5  # a chip with fewer measurable cells is left off the map
WAFER_R = 50.0  # mm (.msr wafer_size 100 mm)
DIE = (8.0, 6.5)  # mm (.msr chip_pitch)
DIES_X, DIES_Y = range(-5, 6), range(-6, 7)  # 11 x 13 dies (.msr map_origin 5,6)
KEEP = {"0,0", "0,5", "0,-5", "4,0", "-4,0"}  # centre and four arms, paired pre/post chips
BLOCK_SCALE = (2.8, 2.4)  # dies wide, high: large enough to read +127.7 cleanly
BLOCK_FONT = 10.0
TEXT = 10  # base font size for labels, ticks and legends
INK, MUTED, GRID_LINE, EMPTY = "#1a1a1a", "#6b6b6b", "#d4d4d4", "#f7f7f5"
# diverging with deepened ends for precision; 0.5 is strictly neutral (anchored at 0)
CMAP = LinearSegmentedColormap.from_list(
    "dev",
    [
        (0.00, "#041838"),
        (0.14, "#0b3d7a"),
        (0.28, "#2b7bba"),
        (0.41, "#a6cee3"),
        (0.50, "#f5f5f2"),
        (0.59, "#f4a582"),
        (0.72, "#d6382b"),
        (0.86, "#8c0d18"),
        (1.00, "#42000c"),
    ],
)


def die_xy(chip: str) -> tuple[float, float]:
    i, j = (int(v) for v in chip.split(","))
    return i * DIE[0], j * DIE[1]


def chip_values(rows, value) -> tuple[dict, dict]:
    """({chip: (deviation, n)}, {cell: median over chips}). A chip's deviation is the median over its cells of
    (its value - that cell's median over the OTHER chips of the wafer, at least 2 of them): every cell is compared
    with the same design on the other chips, so which cells a chip happens to have does not move it, and the
    chip's own value never sets its reference (a 5-chip median would give exact ties). cell_med uses all chips."""
    rows = [r for r in rows if np.isfinite(value(r))]
    cells = {}
    for r in rows:
        cells.setdefault((r["grid_col"], r["grid_row"]), []).append((r["chip"], value(r)))
    cell_med = {k: float(np.median([x for _, x in v])) for k, v in cells.items() if len(v) >= 2}
    out = {}
    for c in sorted({r["chip"] for r in rows}):
        v = []
        for r in rows:
            k = (r["grid_col"], r["grid_row"])
            if r["chip"] == c and k in cell_med:
                others = [x for cc, x in cells[k] if cc != c]
                if len(others) >= 2:
                    v.append(value(r) - float(np.median(others)))
        if len(v) >= MIN_CELLS:
            out[c] = (float(np.median(v)), len(v))
    return out, cell_med


def wafer_levels(raw: dict[int, tuple[dict, dict]], wafers: list[int]) -> tuple[dict, dict]:
    """Combine cell-matched chip deviations with a shared-cell wafer baseline across wafers.

    Returns (maps, means) keyed by wafer:
      maps[w]  = ({chip: (value_nm, n)}, common_cells_used)
      means[w] = mean of value_nm across the drawn chips on wafer w
    """
    non_empty = [set(raw[w][1]) for w in wafers if raw[w][1]]
    shared = set.intersection(*non_empty) if non_empty else set()
    common = len(shared) >= MIN_COMMON
    maps, means = {}, {}
    for w in wafers:
        devs_w, cell_med = raw[w]
        use = shared if common else set(cell_med)
        level = float(np.mean([cell_med[k] for k in use])) if use else np.nan
        vals = {c: (level + d, n) for c, (d, n) in devs_w.items()} if np.isfinite(level) else {}
        maps[w] = (vals, common)
        means[w] = float(np.mean([v for v, _ in vals.values()])) if vals else np.nan
    return maps, means


def scale_limit(devs: list[list[float]]) -> float:
    """Symmetric colour limit from the |deviations| of several maps: twice the median of their 90th percentiles,
    at most the 98th percentile of all, in steps of 5 nm (one outlying map saturates instead of washing out)."""
    per = [np.percentile(d, 90) for d in devs if d]
    flat = [v for d in devs for v in d]
    if not per:
        return 5.0
    return max(5.0, 5 * np.ceil(min(2 * np.median(per), np.percentile(flat, 98)) / 5))


def colorbar(fig, axes, norm, lim, n_rows, label, fraction=0.012) -> None:
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), ax=axes, fraction=fraction, pad=0.008,
                      aspect=18 * n_rows / 2, extend="both")
    step = next(s for s in (1, 2, 5, 10, 20, 50) if 2 * lim / s <= 6 * n_rows)
    top = step * np.floor(lim / step)
    cb.set_ticks(np.arange(-top, top + 1e-9, step))
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=TEXT, length=3)
    cb.ax.set_yticklabels([f"{v:+.0f}".replace("-", "−") if v else "0" for v in cb.get_ticks()])
    cb.set_label(label, fontsize=TEXT + 1)


def strip(ax, wafers: list[int], mu: list[float], sd: list[float], ylabel: str) -> None:
    """Between-wafer level strip: connected large markers (± SD across chips) and grand mean line."""
    xs = np.arange(len(wafers))
    ax.errorbar(xs, mu, yerr=sd, color=INK, marker="s", ms=9, mfc="white", mew=1.4, lw=1.0, elinewidth=1.0, capsize=4)
    grand = float(np.nanmean(mu))
    if np.isfinite(grand):
        ax.axhline(grand, color=MUTED, lw=0.6, ls=(0, (4, 3)))
        ax.text(1.005, grand, f"mean = {grand:.0f} nm".replace("-", "−"), fontsize=TEXT, color=MUTED,
                va="center", ha="left", transform=ax.get_yaxis_transform())
    ax.set_xlim(-0.5, len(wafers) - 0.5)
    ax.set_xticks(xs, [""] * len(wafers))  # W1..W9 sit above the top row of maps
    ax.tick_params(labelsize=TEXT)
    ax.set_ylabel(ylabel, fontsize=TEXT + 1)


# one hue per sign (red positive, blue negative), from nearly white to deep; white block text takes over on the dark half
REDS = LinearSegmentedColormap.from_list("pos", ["#fff3ec", "#fcc5ae", "#f58468", "#d93a2f", "#a40f1c", "#5c0010"])
BLUES = LinearSegmentedColormap.from_list("neg", ["#eff6fc", "#bcd9ee", "#72b0dc", "#2f7fc0", "#0f4f96", "#052a5c"])
BOTH = LinearSegmentedColormap.from_list("both", ["#052a5c", "#0f4f96", "#2f7fc0", "#72b0dc", "#bcd9ee", "#f5f3f0",
                                                  "#fcc5ae", "#f58468", "#d93a2f", "#a40f1c", "#5c0010"])


MERGE_NM = 1.0  # medians closer than this are quantisation noise: one colour step
MIN_STEP = 0.75  # every step keeps at least this share of the pure-rank step
MAX_TRUE = 0.30  # largest share of true spacing blended into the rank spacing


def _clusters(vals: list[float]) -> list[tuple[float, float]]:
    """Sorted values -> (lo, hi) groups; a value joins the open group while within MERGE_NM of the group's first."""
    out: list[list[float]] = []
    for v in sorted(vals):
        if out and v - out[-1][0] < MERGE_NM:
            out[-1][1] = v
        else:
            out.append([v, v])
    return [(a, b) for a, b in out]


def _side(vals: list[float], p_lo: float, p_hi: float, anchor_lo=None, anchor_hi=None):
    """Positions in [p_lo, p_hi] for the distinct steps of one side. anchor_lo / anchor_hi: a value pinned to p_lo /
    p_hi (the neutral 0). Returns [(value_lo, value_hi, pos)], strictly increasing in pos across groups."""
    groups = [(a, b) for a, b in _clusters(vals)]
    if anchor_lo is not None:
        groups = [(anchor_lo, anchor_lo)] + groups
    if anchor_hi is not None:
        groups = groups + [(anchor_hi, anchor_hi)]
    k = len(groups)
    if k == 1:
        return [(groups[0][0], groups[0][1], 0.5 * (p_lo + p_hi))]
    reps = np.array([0.5 * (a + b) for a, b in groups])
    rank = np.linspace(0, 1, k)
    span = reps[-1] - reps[0]
    lin = (reps - reps[0]) / span if span > 1e-12 else rank
    best = rank
    for a in np.arange(MAX_TRUE, -1e-9, -0.05):
        pos = (1 - a) * rank + a * lin
        if np.diff(pos).min() >= MIN_STEP / (k - 1) - 1e-12:
            best = pos
            break
    return [(g[0], g[1], p_lo + (p_hi - p_lo) * p) for g, p in zip(groups, best)]


class RankNorm(Normalize):
    """Colour position of a value in [0, 1] of the ramp: the distinct values (medians closer than 1 nm count as one)
    are spread over the whole ramp in equal steps (rank spacing), with at most 30 % true spacing blended in as long
    as no step falls below 75 % of the equal step. Strictly ordered, min at the ramp start, max at its end, equal
    values the same colour. Rows crossing 0 keep 0 at the neutral colour (the ramp's own position of 0) and treat
    the negative and positive sides separately."""

    def __init__(self, values, vmin, vmax):
        super().__init__(vmin, vmax)
        v = np.asarray([x for x in values if np.isfinite(x)], float)
        v = np.unique(np.r_[v, vmin, vmax])
        if vmin < 0 < vmax:
            p0 = -vmin / (vmax - vmin)
            neg = _side([x for x in v if x < 0], 0.0, p0, anchor_hi=0.0)
            pos = _side([x for x in v if x > 0], p0, 1.0, anchor_lo=0.0)
            steps = neg + pos[1:]
        else:
            steps = _side(list(v), 0.0, 1.0)
        xs, ys = [], []
        for a, b, p in steps:
            xs += [a, b]
            ys += [p, p]
        self._xs, self._ys = np.array(xs), np.array(ys)
        if len(steps) == 1:
            self._xs, self._ys = np.array([vmin, vmax]), np.array([steps[0][2]] * 2)
        else:
            self._xs[0], self._xs[-1] = min(self._xs[0], vmin), max(self._xs[-1], vmax)

    def __call__(self, value, clip=None):
        v = np.ma.asarray(value, float)
        return np.ma.masked_invalid(np.interp(v, self._xs, self._ys))

    def inverse(self, value):
        grid = np.linspace(self.vmin, self.vmax, 2001)
        return np.interp(value, np.asarray(self(grid)), grid)


def zero_anchored_cmap(vmin: float, vmax: float, values=None) -> tuple[LinearSegmentedColormap, Normalize]:
    """(cmap, norm) for raw values: warm hues are positive, cool hues negative, the boundary strictly at 0.

    Where the values keep one sign (the usual case: every dWidth > 0, every dGap < 0) the whole light-to-strong
    ramp of that sign is spread over [vmin, vmax]. With `values` (the numbers being drawn) the colour follows their
    ranks as well (RankNorm), and the colour bar is drawn with the values at their true heights, so it shows where
    the colours change fast. Where the values cross 0: cool | pale | warm around 0, linear."""
    if vmax - vmin < 1e-9:
        vmin, vmax = vmin - 1.0, vmax + 1.0
    norm = RankNorm(values, vmin, vmax) if values is not None and len(values) else Normalize(vmin, vmax)
    if vmin >= 0:
        return REDS, norm
    if vmax <= 0:
        return BLUES.reversed(), norm  # the most negative value is the strongest blue
    m = max(abs(vmin), abs(vmax))
    sub = LinearSegmentedColormap.from_list("sub", BOTH(np.linspace(0.5 + 0.5 * vmin / m, 0.5 + 0.5 * vmax / m, 256)))
    return sub, norm


def _fmt_end(v: float, signed: bool = True) -> str:
    if abs(v) < 1e-9:
        return "0"
    if abs(v) > 100:
        s = f"{v:+.0f}" if signed else f"{v:.0f}"
    else:
        s = f"{v:+.1f}" if signed else f"{v:.1f}"
    return s.replace("-", "−")


def colorbar_minmax(fig, target, cmap, norm, vmin: float, vmax: float, label: str,
                    n_rows: int = 1, fraction: float = 0.012, signed: bool = True, is_cax: bool = False) -> None:
    """Unified minimalist colorbar: exact row [vmin, vmax] endpoints only, no intermediate ticks."""
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    kw = {"spacing": "proportional", "boundaries": np.linspace(vmin, vmax, 400)} if isinstance(norm, RankNorm) else {}
    if is_cax:
        cb = fig.colorbar(sm, cax=target, **kw)
    else:
        cb = fig.colorbar(sm, ax=target, fraction=fraction, pad=0.008, aspect=18 * n_rows / 2, **kw)
    cb.set_ticks([vmin, vmax])
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=TEXT, length=0, pad=4)
    cb.ax.set_yticklabels([_fmt_end(vmin, signed=signed), _fmt_end(vmax, signed=signed)])
    cb.set_label(label, fontsize=TEXT + 1, labelpad=6)


def wafer(ax, values: dict, mean: float, norm, scale: float | tuple = BLOCK_SCALE, fontsize: float = BLOCK_FONT,
          grid: bool = False, fmt: str = "+.1f", show_raw: bool = False, color_raw: bool = False,
          cmap=None) -> None:
    """One wafer map. scale > 1 (or (x, y)) draws each measured chip's block that many dies wide, centred on its die
    (only for chips that are not neighbours, or the blocks overlap). grid=False leaves out the die grid and marks
    the wafer's centre lines faintly instead. When show_raw is True, blocks display the raw value v; when color_raw
    is True, block fill also maps raw value v directly onto norm (strict 1-to-1 match with colorbar)."""
    cm = cmap or CMAP
    disc = Circle((0, 0), WAFER_R, facecolor="white" if grid else "#fafaf8", edgecolor="#8c8c8c", lw=0.7, zorder=1)
    ax.add_patch(disc)
    if not grid:
        for xy in (([-WAFER_R, WAFER_R], [0, 0]), ([0, 0], [-WAFER_R, WAFER_R])):
            ax.plot(*xy, color="#e4e4e0", lw=0.5, zorder=2)
    for i in DIES_X if grid else ():  # the die grid, measured or not
        for j in DIES_Y:
            x, y = i * DIE[0], j * DIE[1]
            if np.hypot(abs(x) - DIE[0] / 2 if abs(x) > DIE[0] / 2 else 0,
                        abs(y) - DIE[1] / 2 if abs(y) > DIE[1] / 2 else 0) < WAFER_R:
                r = Rectangle((x - DIE[0] / 2, y - DIE[1] / 2), *DIE, facecolor=EMPTY, edgecolor=GRID_LINE, lw=0.3,
                              zorder=2)
                ax.add_patch(r)
                r.set_clip_path(disc)
    disp = {c: (v if show_raw else v - mean) for c, (v, _) in values.items()}
    use_int = bool(disp) and all(abs(x) > 100 for x in disp.values())
    val_fmt = fmt.replace(".1f", ".0f") if use_int else fmt
    ndig = 0 if use_int else 1
    for c, (v, n) in values.items():
        x, y = die_xy(c)
        cval = v if color_raw else (v - mean)
        txt_v = disp[c]
        txt_v = 0.0 if abs(round(txt_v, ndig)) == 0 else txt_v
        rgba = cm(norm(cval))
        sx, sy = scale if isinstance(scale, tuple) else (scale, scale)
        bw, bh = DIE[0] * sx, DIE[1] * sy
        ax.add_patch(Rectangle((x - bw / 2, y - bh / 2), bw, bh, facecolor=rgba, edgecolor=INK, lw=0.45, zorder=3))
        dark = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2] < 0.52
        ax.text(x, y, f"{txt_v:{val_fmt}}".replace("-", "−"), ha="center", va="center", fontsize=fontsize,
                color="white" if dark else INK, zorder=4)
    ax.set_xlim(-WAFER_R - 1, WAFER_R + 1)
    ax.set_ylim(-WAFER_R - 1, WAFER_R + 1)
    ax.set_aspect("equal")
    ax.axis("off")


def block(fig, gs, r0, structure, key, ok, label, paired, wafers, table, heads: bool,
          field: str | None = None, qty_name: str | None = None) -> None:
    """One critical dimension: Δ wafer maps (5 paired chips) + wafer-mean strip underneath."""
    col = field or f"d_{key}"
    qname = qty_name or col
    raw = {}
    for w in wafers:
        pr = [r for r in paired if int(r["wafer"]) == w and r["chip"] in KEEP and ok(r)]
        raw[w] = chip_values(pr, lambda r, k=col: num(r[k]))
    maps, means = wafer_levels(raw, wafers)
    all_v = [v for w in wafers for v, _ in maps[w][0].values() if np.isfinite(v)]
    if not all_v:
        return
    vmin, vmax = float(np.min(all_v)), float(np.max(all_v))
    cmap, norm = zero_anchored_cmap(vmin, vmax, all_v)
    axes_maps = []
    for j, w in enumerate(wafers):
        ax = fig.add_subplot(gs[r0, j])
        vals, common = maps[w]
        m = means[w]
        wafer(ax, vals, m, norm, scale=BLOCK_SCALE, fontsize=BLOCK_FONT, grid=False, fmt="+.1f",
              show_raw=True, color_raw=True, cmap=cmap)
        if heads:
            ax.set_title(f"W{w}", fontsize=TEXT + 2, pad=3)
        axes_maps.append(ax)
        for c, (v, n) in vals.items():
            table.append({"structure": structure, "quantity": qname, "wafer": w, "chip": c,
                          "median": f"{v:.1f}", "deviation": f"{v - m:.1f}", "n_cells": n,
                          "common_cells": common})
    first = axes_maps[0]
    first.text(-0.06, 0.5, f"Δ{label}", transform=first.transAxes, rotation=90, ha="right", va="center",
               fontsize=TEXT + 1)
    mu = [means[w] for w in wafers]
    sd = [float(np.std([v for v, _ in maps[w][0].values()], ddof=1)) if len(maps[w][0]) > 1 else 0.0 for w in wafers]
    strip(fig.add_subplot(gs[r0 + 1, :len(wafers)]), wafers, mu, sd, f"Δ{label}\n(nm)")
    holder = fig.add_subplot(gs[r0, len(wafers)])  # own column: every row and strip keeps the same x-positions
    holder.axis("off")
    cax = holder.inset_axes([0.0, 0.1, 0.22, 0.8])
    colorbar_minmax(fig, cax, cmap, norm, vmin, vmax, f"Δ{label} (nm)", n_rows=1, signed=True, is_cax=True)


def read_post_all(structure) -> dict[int, list[dict]]:
    out = {}
    for w in config.WAFERS:
        p = config.ROOT_OUT / ".work" / structure / f"W{w}" / "post_all.csv"
        if p.exists():
            out[w] = list(csv.DictReader(open(p)))
    return out


def figure(structure, paired, runs, table) -> None:
    wafers = [w for w in config.WAFERS if (structure, w) in runs]
    keys = [("width", width_ok, "Width")] + ([("gap", gap_ok, "Gap")] if HAS_GAP[structure] else [])
    nk = len(keys)
    fig = plt.figure(figsize=(2.1 * len(wafers) + 1.4, (2.35 + 1.1) * nk + 0.6), layout="constrained")
    # one gridspec for every row: all maps and strips share exactly the same column positions
    gs = fig.add_gridspec(2 * nk, len(wafers) + 1, height_ratios=[1, 0.55] * nk,
                          width_ratios=[1] * len(wafers) + [0.45], hspace=0.08, wspace=0.02)
    for b, (key, ok, label) in enumerate(keys):
        block(fig, gs, 2 * b, structure, key, ok, label, paired, wafers, table, heads=b == 0)
    fig.suptitle(structure, fontsize=TEXT + 16, fontweight="bold")
    fig.savefig(config.root_out("figures", f"wafermap_{structure}.png"), dpi=300, bbox_inches="tight",
                pad_inches=0.06)
    plt.close(fig)


def wafer_figures(rows: list[dict], runs: dict) -> None:
    """One figure per wafer: every structure's ΔWidth and ΔGap on it, side by side.

    Columns are the structures, rows ΔWidth and ΔGap (FLG and TCL show 'no Gap'); each chip block is
    labelled with its raw Δ value and coloured by its deviation from that structure's 5-chip mean on this
    wafer, with the wafer mean written below. Each row shares one colour scale across all 9 wafers."""
    keys = [("width", width_ok, "Width"), ("gap", gap_ok, "Gap")]
    structures = [s for s in config.STRUCTURES if any(k[0] == s for k in runs)]
    maps, means = {}, {}
    for s in structures:
        rs = [r for r in rows if r["structure"] == s]
        wafers_s = [w for w in config.WAFERS if (s, w) in runs]
        for key, ok, _ in keys:
            if key == "width" or HAS_GAP[s]:
                col = f"d_{key}"
                raw = {w: chip_values([r for r in rs if int(r["wafer"]) == w and r["chip"] in KEEP and ok(r)],
                                      lambda r, k=col: num(r[k]))
                       for w in wafers_s}
                m_s, mu_s = wafer_levels(raw, wafers_s)
                for w in wafers_s:
                    maps[(s, w, key)], means[(s, w, key)] = m_s[w][0], mu_s[w]
    for w in sorted({w for _, w in runs}):
        fig = plt.figure(figsize=(2.1 * len(structures) + 1.4, 2.75 * len(keys) + 0.9), layout="constrained")
        gs = fig.add_gridspec(len(keys), len(structures), wspace=0.02, hspace=0.06)
        for i, (key, _, label) in enumerate(keys):
            row_vals = [v for s in structures if (s, w, key) in maps
                        for v, _ in maps[(s, w, key)].values() if np.isfinite(v)]
            vmin, vmax = (float(np.min(row_vals)), float(np.max(row_vals))) if row_vals else (-5.0, 5.0)
            cmap, norm = zero_anchored_cmap(vmin, vmax, row_vals)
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
                vals = maps[(s, w, key)]
                mean = means[(s, w, key)]
                wafer(ax, vals, mean, norm, scale=BLOCK_SCALE, fontsize=BLOCK_FONT, grid=False,
                      fmt="+.1f", show_raw=True, color_raw=True, cmap=cmap)
                if not np.isfinite(mean):
                    mtxt = "no data"
                else:
                    m_clean = 0.0 if abs(round(mean)) == 0 else mean
                    mtxt = f"mean = {m_clean:.0f} nm".replace("-", "−")
                ax.text(0.5, -0.02, mtxt, transform=ax.transAxes, ha="center", va="top", fontsize=TEXT, color=INK)
            row_axes[0].text(-0.06, 0.5, f"Δ{label}", transform=row_axes[0].transAxes, rotation=90,
                             ha="right", va="center", fontsize=TEXT + 1)
            colorbar_minmax(fig, row_axes, cmap, norm, vmin, vmax, f"Δ{label} (nm)", n_rows=1,
                            fraction=0.01, signed=True)
        fig.suptitle(f"W{w}", fontsize=TEXT + 16, fontweight="bold")
        fig.savefig(config.root_out("figures", f"wafer_W{w}.png"), dpi=300, bbox_inches="tight",
                    pad_inches=0.06)
        plt.close(fig)


def wafers_main() -> None:
    """Optional step `wafers` (run through wafers.py): one figure per wafer (wafer_W<n>.png)."""
    plt.rcParams.update(STYLE)
    wafer_figures(read_all(), config.find_runs())
    print(f"wafers: figures in {config.ROOT_OUT / 'figures'}")


def main() -> None:
    rows = read_all()
    runs = config.find_runs()
    plt.rcParams.update(STYLE)
    table = []
    for s in config.STRUCTURES:
        rs = [r for r in rows if r["structure"] == s]
        if rs:
            figure(s, rs, runs, table)
    with open(config.root_out("wafermap_by_chip.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print(f"wafermap: {len(table)} chip values; figures in {config.ROOT_OUT / 'figures'}")
