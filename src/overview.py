"""Step 6 (all runs): figures across structures and wafers, from ROOT_OUT/metrics_all.csv.

Writes to ROOT_OUT/figures:
  overview_yield.png      share of sites with a Width / a Gap before and after etch, per structure and wafer
  overview_agreement.png  our Width and Gap against Hitachi's: pre-etch for every structure, post-etch for TGAP;
                          the held-out wafer (never used for training) drawn apart
  overview_change.png     the change through etch (post - pre) of Width and Gap, per wafer, one panel per structure
  overview_transfer.png   post-etch Width against pre-etch Width, one panel per structure, wafers coloured

Panels share the look of the per-run figures (summarize.STYLE). Every panel states how many sites it draws.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import config  # noqa: E402
from collect import gap_ok, num, read_all, width_ok  # noqa: E402
from measure import HAS_GAP, line_width  # noqa: E402
from summarize import NOTE, POST, PRE, REF, STYLE  # noqa: E402

INK = "#1a1a1a"
TRAIN_PT = "#8c8c8c"  # sites on the wafers the U-Net was trained on
HELD_PT = "#2c5d8f"  # sites on the held-out wafer
GAP_STRUCTURES = [s for s in config.STRUCTURES if HAS_GAP[s]]


def save(fig, name):
    fig.savefig(config.root_out("results", "figures", name), dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def tag(ax, text):
    ax.text(0, 1.03, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=8.5)


def note(ax, text, loc="lower right"):
    x, ha = (0.97, "right") if "right" in loc else (0.03, "left")
    y, va = (0.04, "bottom") if "lower" in loc else (0.96, "top")
    ax.text(x, y, text.replace("-", "−"), transform=ax.transAxes, ha=ha, va=va, fontsize=6.5, color=NOTE,
            linespacing=1.35)


# ---------------------------------------------------------------- yield


def figure_yield(rows):
    wafers = config.WAFERS
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.2), layout="constrained")
    for ax, (title, ok, structures) in zip(axs, (("Sites with a Width (pre and post)", width_ok, config.STRUCTURES),
                                                 ("Sites with an open Gap (pre and post)", gap_ok, GAP_STRUCTURES))):
        m = np.full((len(structures), len(wafers)), np.nan)
        for i, s in enumerate(structures):
            for j, w in enumerate(wafers):
                rs = [r for r in rows if r["structure"] == s and int(r["wafer"]) == w]
                if rs:
                    m[i, j] = sum(ok(r) for r in rs) / len(rs)
        im = ax.imshow(m, cmap="Greys", vmin=0, vmax=1, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                if np.isfinite(m[i, j]):
                    ax.text(j, i, f"{100 * m[i, j]:.0f}", ha="center", va="center", fontsize=6.5,
                            color="white" if m[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(wafers)), [f"W{w}" for w in wafers])
        ax.set_yticks(range(len(structures)), structures)
        ax.tick_params(length=0)
        tag(ax, title + " (%)")
    cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02)
    cb.ax.tick_params(labelsize=7)
    save(fig, "overview_yield.png")


# ---------------------------------------------------------------- agreement with Hitachi


def agreement_panel(ax, rows, kind, key, title):
    held = config.HOLDOUT_WAFER
    ours, theirs, wf = [], [], []
    for r in rows:
        if r[f"{kind}_ok"] != "True" or (key == "gap" and r[f"{kind}_connected"] != "False") \
                or (key == "width" and not line_width(r["structure"], r[f"{kind}_merged"])):
            continue
        a, b = num(r[f"{kind}_{key}"]), num(r[f"hitachi_{kind}_{key}"])
        if np.isfinite(a) and np.isfinite(b) and b > 0:
            ours.append(a), theirs.append(b), wf.append(int(r["wafer"]))
    ours, theirs, wf = np.array(ours), np.array(theirs), np.array(wf)
    tag(ax, title)
    if len(ours) < 3:
        ax.text(0.5, 0.5, "no Hitachi values", transform=ax.transAxes, ha="center", va="center", color=NOTE, fontsize=7)
        ax.set_xticks([]), ax.set_yticks([])
        return
    lo, hi = np.percentile(np.r_[ours, theirs], [0.5, 99.5])
    pad = 0.06 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    ax.plot([lo, hi], [lo, hi], **REF)
    for sel, color, z in ((wf != held, TRAIN_PT, 2), (wf == held, HELD_PT, 3)):
        ax.scatter(theirs[sel], ours[sel], s=3, facecolors="none", edgecolors=color, linewidths=0.4, zorder=z,
                   rasterized=True)
    d = ours - theirs
    h = wf == held
    txt = f"all: {d.mean():+.1f} ± {d.std(ddof=1):.1f} nm, n = {len(d)}"
    if h.sum() > 2:
        txt += f"\nW{held}: {d[h].mean():+.1f} ± {d[h].std(ddof=1):.1f} nm, n = {h.sum()}"
    note(ax, txt)
    ax.set_xlim(lo, hi), ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=6.5)


def figure_agreement(rows):
    panels = [(s, "pre", "width", f"{s}  pre-etch Width") for s in config.STRUCTURES]
    panels += [(s, "pre", "gap", f"{s}  pre-etch Gap") for s in GAP_STRUCTURES]
    panels += [("TGAP", "post", "width", "TGAP  post-etch Width"), ("TGAP", "post", "gap", "TGAP  post-etch Gap")]
    fig, axs = plt.subplots(4, 4, figsize=(9.6, 10.4), layout="constrained")
    for ax, (s, kind, key, title) in zip(axs.ravel(), panels):
        agreement_panel(ax, [r for r in rows if r["structure"] == s], kind, key, title)
    for ax in axs.ravel()[len(panels):]:
        ax.set_visible(False)
    fig.supxlabel("Hitachi CD-SEM (nm)", fontsize=9)
    fig.supylabel("Measured here (nm)", fontsize=9)
    handles = [plt.Line2D([], [], marker="o", ls="", mfc="none", mec=c, ms=4, label=t)
               for c, t in ((TRAIN_PT, f"Wafers used in training"), (HELD_PT, f"W{config.HOLDOUT_WAFER}, held out"))]
    handles.append(plt.Line2D([], [], **REF, label="Same as Hitachi"))
    fig.legend(handles=handles, loc="outside upper center", ncol=3, fontsize=8, frameon=False)
    save(fig, "overview_agreement.png")


# ---------------------------------------------------------------- change through etch


def change_panel(ax, rows, key, ok, title):
    rng = np.random.default_rng(0)
    tag(ax, title)
    n = 0
    for w in config.WAFERS:
        v = np.array([num(r[f"d_{key}"]) for r in rows if int(r["wafer"]) == w and ok(r)])
        v = v[np.isfinite(v)]
        if not len(v):
            continue
        n += len(v)
        ax.scatter(w + rng.uniform(-0.28, 0.28, len(v)), v, s=2, color="#b8b8b8", linewidths=0, zorder=1,
                   rasterized=True)
        ax.errorbar(w, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, color=POST["color"], marker="s", ms=3.5,
                    mfc="white", mew=0.8, elinewidth=0.8, capsize=2, zorder=3)
    ax.axhline(0, color=INK, lw=0.5, zorder=0)
    ax.set_xticks(config.WAFERS, [str(w) for w in config.WAFERS])
    ax.set_xlim(0.4, 9.6)
    ax.tick_params(labelsize=6.5)
    note(ax, f"n = {n}", loc="upper right")


def figure_change(rows):
    fig, axs = plt.subplots(2, 8, figsize=(13.5, 4.6), layout="constrained", sharex=True)
    for i, s in enumerate(config.STRUCTURES):
        rs = [r for r in rows if r["structure"] == s]
        change_panel(axs[0, i], rs, "width", width_ok, f"{s}  ΔWidth")
        if HAS_GAP[s]:
            change_panel(axs[1, i], rs, "gap", gap_ok, f"{s}  ΔGap")
        else:
            axs[1, i].set_visible(False)
    axs[0, 0].set_ylabel("post − pre (nm)")
    axs[1, 0].set_ylabel("post − pre (nm)")
    fig.supxlabel("Wafer", fontsize=9)
    fig.suptitle("Change through etch per site (grey) and per wafer (mean ± 1 SD)", fontsize=9)
    save(fig, "overview_change.png")


# ---------------------------------------------------------------- pre -> post


def figure_transfer(rows):
    fig, axs = plt.subplots(2, 4, figsize=(10.4, 5.6), layout="constrained")
    cmap = plt.get_cmap("viridis")
    for ax, s in zip(axs.ravel(), config.STRUCTURES):
        rs = [r for r in rows if r["structure"] == s and width_ok(r)]
        x = np.array([num(r["pre_width"]) for r in rs])
        y = np.array([num(r["post_width"]) for r in rs])
        wf = np.array([int(r["wafer"]) for r in rs])
        tag(ax, f"{s}  Width")
        if not len(x):
            continue
        lo, hi = np.percentile(np.r_[x, y], [0.5, 99.5])
        ax.plot([lo, hi], [lo, hi], **REF)
        ax.scatter(x, y, c=wf, cmap=cmap, vmin=1, vmax=9, s=2.5, linewidths=0, rasterized=True)
        note(ax, f"n = {len(x)}")
        ax.tick_params(labelsize=6.5)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(1, 9))
    cb = fig.colorbar(sm, ax=axs, fraction=0.02, pad=0.01, ticks=config.WAFERS)
    cb.set_label("Wafer", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.supxlabel(f"{PRE['label']} Width (nm)", fontsize=9)
    fig.supylabel(f"{POST['label']} Width (nm)", fontsize=9)
    save(fig, "overview_transfer.png")


def main() -> None:
    rows = read_all()
    plt.rcParams.update(STYLE)
    figure_yield(rows)
    figure_agreement(rows)
    figure_change(rows)
    figure_transfer(rows)
    print(f"overview: figures in {config.ROOT_OUT / 'results' / 'figures'}")
