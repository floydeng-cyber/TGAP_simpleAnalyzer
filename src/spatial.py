"""Step 6: figures of how Width and Gap vary across the wafer and across a chip's 6x6 cell matrix.

Reads OUT/metrics.csv (one row per structure, with its chip and grid cell) and the Wafer_coordinate in the
cond.txt of every image it names. Writes to OUT:
  spatial_by_cell.csv        mean and SD of Width and Gap at every cell of the chip's 6x6 grid
  figures/spatial_cells.png  Width and Gap at every cell: pre-etch, post-etch, and the change
  figures/spatial_wafer.png  chip means at the chip's position on the wafer: pre- and post-etch
  figures/spatial_trend.png  Width per grid column and Gap per grid row, one line per chip position

Why these three: a cell's Width is set by its column and its Gap by its row, so a 6x6 map keeps both design
axes instead of averaging one away. Gap also falls as the vertical trace widens (the trace grows into the gap),
which a row-only mean shows up as scatter rather than as the trend it is. The chip's position on the wafer adds
only a small offset on top of that, so it needs a panel at wafer scale rather than another grid axis, and the
per-chip lines then show that the trend is the same everywhere.
"""

import csv
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

import config  # noqa: E402
from summarize import NOTE, POST, STYLE  # noqa: E402  (same look as the other figures)

GRID = config.GRID
WAFER_MM = 100.0  # from the .msr (wafer_size 100000000 nm), which also gives the 8.0 x 6.5 mm chip pitch
CENTRE = (100.0, 100.0)  # wafer centre in wafer coordinates, mm
HALO = 12.0  # how far from a chip's square its value label sits, mm
INK = "#1a1a1a"  # frame, text, and markers that do not encode a value
FLAT = "#a8a8a8"  # chip positions other than the centred one
PRE_LABEL, POST_LABEL = "Pre-etch", "Post-etch"


# ---------------------------------------------------------------- data


def ok_rows(rows) -> list[dict]:
    """Structures whose mask could be measured before and after etch."""
    return [r for r in rows if r["pre_ok"] == "True" and r["post_ok"] == "True"]


def sep_rows(ok) -> list[dict]:
    """Structures whose two traces are separate before and after etch, so they have a Gap."""
    return [r for r in ok if r["pre_connected"] == "False" and r["post_connected"] == "False"]


def num(x) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def mean(values) -> float:
    v = np.asarray([x for x in values if np.isfinite(x)])
    return float(v.mean()) if len(v) else float("nan")


def sd(values) -> float:
    v = np.asarray([x for x in values if np.isfinite(x)])
    return float(v.std(ddof=1)) if len(v) > 1 else float("nan")


def by_cell(rows, key) -> tuple[np.ndarray, np.ndarray]:
    """Mean of one column at every cell of the 6x6 grid, and how many structures it averages.

    The arrays are indexed [row-1, col-1], so they can be drawn exactly as the cells are laid out on the chip.
    """
    got = {}
    for r in rows:
        got.setdefault((int(r["grid_row"]), int(r["grid_col"])), []).append(num(r[key]))
    m, n = np.full((6, 6), np.nan), np.zeros((6, 6), int)
    for (row, col), v in got.items():
        v = [x for x in v if np.isfinite(x)]
        m[row - 1, col - 1], n[row - 1, col - 1] = (np.mean(v) if v else np.nan), len(v)
    return m, n


def by_chip(rows, key) -> dict[str, float]:
    """Mean of one column for each chip, which is one position on the wafer."""
    return {c: mean(num(r[key]) for r in rows if r["chip"] == c) for c in sorted({r["chip"] for r in rows})}


def wafer_positions(rows) -> dict[str, tuple[float, float]]:
    """Chip -> its position on the wafer in mm, from the Wafer_coordinate of the images it was measured on.

    The pre- and post-etch runs put the same chip a fraction of a mm apart, so the two are averaged.
    """
    got = {}
    for r in rows:
        for kind in ("pre", "post"):
            name = r.get(f"{kind}_image", "")
            cond = config.IMAGES[kind] / f"{name}.tif_cnd" / "cond.txt"
            if not name or not cond.exists():
                continue
            m = re.search(r"Wafer_coordinate\s+(\d+) um, (\d+) um", cond.read_text(errors="replace"))
            if m:
                got.setdefault(r["chip"], []).append(tuple(float(v) / 1000 for v in m.groups()))
    return {chip: (float(np.mean([p[0] for p in ps])), float(np.mean([p[1] for p in ps])))
            for chip, ps in got.items()}


def die_lattice(pos: dict[str, tuple[float, float]]) -> tuple[float, float, float, float]:
    """(x0, y0, pitch_x, pitch_y) of the die grid, fitted to the chip indices and their wafer positions."""
    xs, ys = {}, {}
    for chip, (x, y) in pos.items():
        i, j = (int(v) for v in chip.split(","))
        xs[i], ys[j] = x, y
    try:
        px, x0 = np.polyfit(list(xs), list(xs.values()), 1)
        py, y0 = np.polyfit(list(ys), list(ys.values()), 1)
    except (TypeError, np.linalg.LinAlgError):  # a single column or row of chips: fall back to 8 x 6.5 mm
        return CENTRE[0], CENTRE[1], 8.0, 6.5
    return float(x0), float(y0), float(px), float(py)


# ---------------------------------------------------------------- drawing


def limits(values) -> tuple[float, float]:
    """Colour limits that leave a little room around the finite values."""
    v = np.asarray([x for x in np.ravel(list(values)) if np.isfinite(x)], float)
    lo, hi = float(v.min()), float(v.max())
    pad = 0.04 * (hi - lo) or 1.0
    return lo - pad, hi + pad


def letter(ax, tag) -> None:
    ax.text(-0.02, 1.04, tag, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="right")


def wafer_panel(ax, chips, pos, values, cmap, norm, title, tag, lattice) -> None:
    """The pre- to post-etch change at each measured chip, at its true position on the wafer.

    The wafer and the chips are drawn to the sizes the .msr gives: a 100 mm wafer tiled with 8.0 x 6.5 mm
    chips, so the five measured chips sit at 64 % of the wafer radius. Colour carries the value; the number sits
    beside its chip, since a chip is about 20 pt wide at this scale.
    """
    x0, y0, px, py = lattice
    px, py = abs(px), abs(py)
    disc = Circle(CENTRE, WAFER_MM / 2, facecolor="#ffffff", edgecolor="#9c9c9c", linewidth=0.8,
                  linestyle=(0, (4, 3)), zorder=1)
    ax.add_patch(disc)
    for i in range(-8, 9):  # the chip array on the wafer, measured or not
        for j in range(-10, 11):
            cx, cy = x0 + px * i, y0 + py * j
            if np.hypot(cx - CENTRE[0], cy - CENTRE[1]) < WAFER_MM / 2:
                cell = Rectangle((cx - px / 2, cy - py / 2), px, py, facecolor="#f7f7f7", edgecolor="#c8c8c8",
                                 linewidth=0.4, zorder=1)
                ax.add_patch(cell)
                cell.set_clip_path(disc)
    for c, v in zip(chips, values):
        x, y = pos[c]
        ax.add_patch(Rectangle((x - px / 2, y - py / 2), px, py, facecolor=cmap(norm(v)), edgecolor=INK,
                               linewidth=0.7, zorder=3))
        out = np.array([x - CENTRE[0], y - CENTRE[1]], float)
        out = out / np.linalg.norm(out) if np.linalg.norm(out) > HALO / 2 else np.array([0.0, 1.0])
        ha = "center" if abs(out[0]) < 0.4 else ("left" if out[0] > 0 else "right")
        va = "center" if abs(out[1]) < 0.4 else ("bottom" if out[1] > 0 else "top")
        label = f"{v:+.0f}".replace("-", "\u2212") if np.isfinite(v) else "\u2013"
        ax.text(x + out[0] * HALO, y + out[1] * HALO, label, ha=ha, va=va, fontsize=7.5, zorder=4)
    ax.set_xlim(CENTRE[0] - WAFER_MM / 2 - 6, CENTRE[0] + WAFER_MM / 2 + 6)
    ax.set_ylim(CENTRE[1] - WAFER_MM / 2 - 6, CENTRE[1] + WAFER_MM / 2 + 6)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    ax.set_title(title, loc="left", pad=6)
    letter(ax, tag)


def figure_wafer(rows) -> None:
    """How much Width and Gap change through etch at each measured chip position."""
    ok, sep = ok_rows(rows), sep_rows(rows)
    pos = wafer_positions(rows)
    measured = {r["chip"] for r in ok}
    chips = [c for c in sorted(pos) if c in measured]
    lat = die_lattice({c: pos[c] for c in chips})
    panels = ((0, "d_width", ok, "Width change", "Reds", "a"),
              (1, "d_gap", sep, "Gap change", "Blues_r", "b"))
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 4.2), layout="constrained")
    for col, key, rows_, title, cmap_name, tag in panels:
        vals = np.array([by_chip(rows_, key)[c] for c in chips])
        norm = Normalize(float(vals.min()), float(vals.max()))
        cmap = plt.get_cmap(cmap_name)
        wafer_panel(axs[col], chips, pos, vals, cmap, norm, f"{title} (post \u2212 pre)", tag, lat)
        cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axs[col], location="bottom", fraction=0.05,
                          pad=0.02, shrink=0.55, aspect=18)
        cb.ax.tick_params(labelsize=7, length=2, width=0.6)
        cb.locator = MaxNLocator(nbins=4)
        cb.set_label("nm", fontsize=7.5, labelpad=2)
    fig.savefig(config.out("figures", "spatial_wafer.png"), dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def chip_direction(chip, pos) -> str:
    """Where a chip sits on the wafer, as a word: centre, north, east, south, west."""
    dx, dy = pos[chip][0] - CENTRE[0], pos[chip][1] - CENTRE[1]
    if np.hypot(dx, dy) < 5:
        return "centre"
    ang = np.degrees(np.arctan2(dy, dx)) % 360
    return min(((90, "north"), (0, "east"), (270, "south"), (180, "west")),
               key=lambda d: abs(((ang - d[0] + 180) % 360) - 180))[1]


def figure_chips(rows) -> None:
    """Each chip's 6x6 change map, laid out as the chips sit on the wafer: a centre and four directions."""
    ok, sep = ok_rows(rows), sep_rows(rows)
    pos = wafer_positions(rows)
    measured = {r["chip"] for r in ok}
    at = {}
    for c in sorted(pos):
        if c in measured:
            at[chip_direction(c, pos)] = c
    cross = {"north": (0, 1), "west": (1, 0), "centre": (1, 1), "east": (1, 2), "south": (2, 1)}
    groups = (("Width change (nm)", "d_width", ok, "Reds", 0), ("Gap change (nm)", "d_gap", sep, "Blues_r", 4))
    fig, axs = plt.subplots(3, 7, figsize=(8.4, 3.7), layout="constrained",
                            gridspec_kw={"width_ratios": [1, 1, 1, 0.35, 1, 1, 1]})
    for ax in axs.ravel():
        ax.set_visible(False)
    for label, key, data, cmap_name, base in groups:
        cells = {d: by_cell([r for r in data if r["chip"] == at[d]], key) for d in at}
        vmin = min(np.nanmin(m) for m, _ in cells.values())
        vmax = max(np.nanmax(m) for m, _ in cells.values())
        cmap = plt.get_cmap(cmap_name)
        used = []
        for d, (r, c) in cross.items():
            ax = axs[r, base + c]
            ax.set_visible(True)
            used.append(ax)
            m, n = cells[d]
            ax.imshow(m, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper", extent=(0.5, 6.5, 6.5, 0.5))
            ax.set_facecolor("#f2f2f2")  # shows through where a cell has nothing to draw
            for i in range(6):
                for j in range(6):
                    v = m[i, j]
                    if not np.isfinite(v):  # a neck, or a cell the mask could not measure
                        ax.add_patch(Rectangle((j + 0.5, i + 0.5), 1, 1, facecolor="none", hatch="////",
                                               edgecolor="#c0c0c0", linewidth=0, zorder=2))
                        continue
                    dark = sum(cmap((v - vmin) / (vmax - vmin))[:3]) / 3 < 0.55
                    ax.text(j + 1, i + 1, f"{v:.0f}", ha="center", va="center", fontsize=5.4,
                            color="white" if dark else INK, zorder=3)
            ax.set_xlim(0.5, 6.5)
            ax.set_ylim(6.5, 0.5)
            ax.set_aspect("equal")
            for side in ("top", "right", "bottom", "left"):
                ax.spines[side].set_linewidth(0.5)
                ax.spines[side].set_color("#9c9c9c")
            ax.set_xticks([])
            ax.set_yticks([])
            if d == "south":  # one tile per cross carries the axes, so the 6x6 cells can be read
                ax.set_xticks(GRID)
                ax.tick_params(axis="x", labelsize=6, length=2, width=0.5)
                ax.set_xlabel("column", fontsize=6.5, labelpad=1)
            if d == "west":
                ax.set_yticks(GRID)
                ax.tick_params(axis="y", labelsize=6, length=2, width=0.5)
                ax.set_ylabel("row", fontsize=6.5, labelpad=1)
            if d == "north":
                ax.set_title(label, fontsize=8, pad=6)
        cb = fig.colorbar(ScalarMappable(norm=Normalize(vmin, vmax), cmap=cmap), ax=used, location="bottom",
                          fraction=0.07, pad=0.03, shrink=0.78, aspect=22)
        cb.ax.tick_params(labelsize=6.5, length=2, width=0.5)
        cb.locator = MaxNLocator(nbins=4)
        cb.set_label("nm", fontsize=7, labelpad=1)
    fig.savefig(config.out("figures", "spatial_chips.png"), dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


# ---------------------------------------------------------------- table and report


def write_table(rows) -> None:
    """Mean and SD at every cell of the 6x6 grid: the numbers behind the figures."""
    ok, sep = ok_rows(rows), sep_rows(rows)
    fields = ["grid_row", "grid_col"]
    for k in ("pre_width", "post_width", "d_width", "pre_gap", "post_gap", "d_gap"):
        fields += [f"{k}_mean", f"{k}_sd"]
    fields += ["n_width", "n_gap", "n_neck_pre", "n_neck_post"]
    out = []
    for row in GRID:
        for col in GRID:
            rs = [r for r in ok if (int(r["grid_row"]), int(r["grid_col"])) == (row, col)]
            ss = [r for r in sep if (int(r["grid_row"]), int(r["grid_col"])) == (row, col)]
            rec = {"grid_row": row, "grid_col": col, "n_width": len(rs), "n_gap": len(ss),
                   "n_neck_pre": sum(r["pre_connected"] == "True" for r in rs),
                   "n_neck_post": sum(r["post_connected"] == "True" for r in rs)}
            for k in ("pre_width", "post_width", "d_width"):
                rec[f"{k}_mean"], rec[f"{k}_sd"] = mean(num(r[k]) for r in rs), sd(num(r[k]) for r in rs)
            for k in ("pre_gap", "post_gap", "d_gap"):
                rec[f"{k}_mean"], rec[f"{k}_sd"] = mean(num(r[k]) for r in ss), sd(num(r[k]) for r in ss)
            out.append(rec)
    with open(config.out("spatial_by_cell.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows([{k: ("" if isinstance(v, float) and not np.isfinite(v) else
                          f"{v:.1f}" if isinstance(v, float) else v) for k, v in r.items()} for r in out])


def report(rows) -> None:
    """What the figures show, as lines: the cell trend, the wafer-position offset, the Gap/Width coupling."""
    ok, sep = ok_rows(rows), sep_rows(rows)
    pos = wafer_positions(rows)
    w_col = [mean(num(r["post_width"]) for r in ok if int(r["grid_col"]) == c) for c in GRID]
    g_row = [mean(num(r["post_gap"]) for r in sep if int(r["grid_row"]) == rw) for rw in GRID]
    g_col = [mean(num(r["post_gap"]) for r in sep if int(r["grid_col"]) == c) for c in GRID]
    print(f"spatial: post-etch Width rises {w_col[0]:.0f} -> {w_col[-1]:.0f} nm along the columns, "
          f"Gap {g_row[0]:.0f} -> {g_row[-1]:.0f} nm along the rows")
    print(f"spatial: post-etch Gap also falls {g_col[0]:.0f} -> {g_col[-1]:.0f} nm along the columns, "
          f"as the vertical trace widens into it")
    if len(pos) > 1:
        centre = min(pos, key=lambda c: np.hypot(pos[c][0] - CENTRE[0], pos[c][1] - CENTRE[1]))
        for name, data, key in (("post-etch Width", ok, "post_width"), ("post-etch Gap", sep, "post_gap"),
                                ("Width change", ok, "d_width"), ("Gap change", sep, "d_gap")):
            per = by_chip(data, key)
            edge = [per[x] for x in per if x != centre]
            print(f"spatial: {name}: centred chip {per.get(centre, np.nan):.0f} nm, edge chips {mean(edge):.0f} "
                  f"± {sd(edge):.0f} nm (difference {per.get(centre, np.nan) - mean(edge):+.0f} nm)")


def main() -> None:
    rows = list(csv.DictReader(open(config.OUT / "metrics.csv")))
    plt.rcParams.update(STYLE)
    figure_wafer(rows)
    figure_chips(rows)
    write_table(rows)
    report(rows)
