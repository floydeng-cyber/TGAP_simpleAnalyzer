"""Plot the raw OES spectra in 03_PlasmaEtchOES_9waferProcess_Etch.

Every .txt outside `log files/` is one SpectraSuite spectrum (3648 points, 195-909 nm). Files are grouped by
name without the trailing index (e.g. `w01_04_HBrArEtch`), one group per process step. For each group:
  raw/<group>.npz       t (s from the group's first spectrum), wl (nm), counts (n_spectra x 3648), files
  raw_plots/<group>.png time-wavelength map, all spectra overlaid, total and line intensities over time
and raw_plots/etch_W1-W9.png compares the nine etch steps.

Run: etchAnalyzer/.venv/bin/python -I etchAnalyzer/src/oes_plot.py [--force]
"""

import re
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

PROJECT = Path(__file__).resolve().parent.parent.parent
DATA = PROJECT / "03_PlasmaEtchOES_9waferProcess_Etch"
OUT = PROJECT / "analysisOutput" / "oes"
SATURATION = 65535 * 0.95  # USB4000 is 16-bit; 5 averaged spectra stay below the ceiling
LINES = {"Ar 750.4": 750.4, "Ar 811.5": 811.5, "H 656.3": 656.3, "O 777.2": 777.2}  # candidate lines, nm


def read_spectrum(path):
    text = path.read_text(errors="replace")
    date = re.search(r"^Date: (.+)$", text, re.M).group(1)
    date = datetime.strptime(re.sub(r" [A-Z]{3} ", " ", date), "%a %b %d %H:%M:%S %Y")
    body = text.split(">>>>>Begin Processed Spectral Data<<<<<")[1].split(">>>>>End")[0]
    xy = np.fromstring(body, sep=" ").reshape(-1, 2)
    return date, xy[:, 0], xy[:, 1]


def groups():
    found = {}
    for f in sorted(DATA.rglob("*.txt")):
        if "log files" in f.parts:
            continue
        m = re.match(r"(.+?)(\d+)$", f.stem)
        key = f"{f.relative_to(DATA).parts[0]}__{m.group(1)}"
        found.setdefault(key, []).append((int(m.group(2)), f))
    return {k: [f for _, f in sorted(v)] for k, v in found.items()}


def load(key, files, force):
    cache = OUT / "raw" / f"{key}.npz"
    if cache.exists() and not force:
        z = np.load(cache)
        return z["t"], z["wl"], z["counts"]
    dates, rows, wl = [], [], None
    for f in files:
        d, w, c = read_spectrum(f)
        if wl is None:
            wl = w
        elif len(w) != len(wl) or np.abs(w - wl).max() > 1e-6:
            raise ValueError(f"{f}: wavelength grid differs")
        dates.append(d)
        rows.append(c)
    t = np.array([(d - dates[0]).total_seconds() for d in dates])
    counts = np.vstack(rows).astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, t=t, wl=wl, counts=counts, files=[f.name for f in files])
    return t, wl, counts


def line_intensity(wl, counts, centre, half=1.0):
    sel = np.abs(wl - centre) <= half
    return counts[:, sel].sum(axis=1)


def time_map(ax, t, wl, counts, vmax):
    """Time-wavelength map on the real clock, so gaps in the recording show as gaps. The clock has 1 s
    resolution and spectra come every 1-2 s, so equal stamps are spread evenly within their second."""
    t = t.astype(float).copy()
    for s in np.unique(t):
        same = np.flatnonzero(t == s)
        t[same] += np.arange(len(same)) / len(same)
    rows = np.clip(counts, 10, None)
    gaps = np.flatnonzero(np.diff(t) > 3)  # a gap in the recording: a blank row across it
    t = np.insert(t, gaps + 1, (t[gaps] + t[gaps + 1]) / 2)
    rows = np.insert(rows, gaps + 1, np.nan, axis=0)
    return ax.pcolormesh(wl, t, rows, shading="nearest", cmap="inferno",
                         norm=LogNorm(vmin=10, vmax=vmax), rasterized=True)


def plot_group(key, t, wl, counts):
    title = key.replace("__", " / ")
    sat = (counts >= SATURATION).any(axis=1)
    fig, ax = plt.subplots(3, 1, figsize=(12, 13), gridspec_kw={"height_ratios": [3, 2, 2]})

    vmax = np.percentile(counts, 99.9)
    im = time_map(ax[0], t, wl, counts, max(vmax, 11))
    fig.colorbar(im, ax=ax[0], label="counts")
    ax[0].set(xlabel="wavelength (nm)", ylabel="time (s)", title=f"{title}: {len(t)} spectra, {t[-1]:.0f} s")

    colours = plt.cm.viridis(np.linspace(0, 1, len(t)))
    for c, row in zip(colours, counts):
        ax[1].plot(wl, row, color=c, lw=0.3, alpha=0.5)
    ax[1].axhline(65535, color="r", ls=":", lw=1)
    ax[1].set(xlabel="wavelength (nm)", ylabel="counts", xlim=(wl[0], wl[-1]),
              title="all spectra (colour = time, early purple to late yellow; red = 16-bit ceiling)")

    total = counts.sum(axis=1)
    ax[2].plot(t, total / total.max(), "k", lw=1.5, label="total")
    for name, centre in LINES.items():
        y = line_intensity(wl, counts, centre)
        ax[2].plot(t, y / max(y.max(), 1), lw=1, label=name)
    if sat.any():
        ax[2].plot(t[sat], np.full(sat.sum(), 1.03), "r|", ms=6, label=f"saturated ({sat.sum()})")
    ax[2].set(xlabel="time (s)", ylabel="normalised intensity", title="total and line intensities")
    ax[2].legend(fontsize=8, ncol=3)
    fig.tight_layout()
    path = OUT / "raw_plots" / f"{key}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return sat.sum()


def plot_etch_compare(data):
    etch = {k: v for k, v in data.items() if re.search(r"run02_9Wafers__w0\d_04_HBrArEtch", k)}
    keys = sorted(etch)
    fig, ax = plt.subplots(4, 3, figsize=(16, 17), gridspec_kw={"height_ratios": [1, 1, 1, 1.2]})
    vmax = max(np.percentile(c, 99.9) for _, _, c in etch.values())
    for a, k in zip(ax[:3].ravel(), keys):
        t, wl, c = etch[k]
        time_map(a, t, wl, c, vmax)
        a.set_title(f"W{k.split('__w0')[1][0]}", fontsize=11)
        a.set(xlabel="nm", ylabel="s")
    big = fig.add_subplot(4, 1, 4)
    for a in ax[3]:
        a.remove()
    for k in keys:
        t, wl, c = etch[k]
        on = c.sum(axis=1) > 0.5 * c.sum(axis=1).max()  # plasma-on spectra
        big.plot(wl, c[on].mean(axis=0), lw=0.7, label=f"W{k.split('__w0')[1][0]}")
    big.set(xlabel="wavelength (nm)", ylabel="mean counts, plasma on", xlim=(wl[0], wl[-1]),
            title="mean etch spectrum per wafer (shared log colour scale above)")
    big.legend(ncol=9, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "raw_plots" / "etch_W1-W9.png", dpi=110)
    plt.close(fig)


def main():
    force = "--force" in sys.argv
    data = {}
    for key, files in groups().items():
        t, wl, counts = load(key, files, force)
        data[key] = (t, wl, counts)
        n_sat = plot_group(key, t, wl, counts)
        gaps = np.diff(t)
        print(f"{key:55s} n={len(t):5d} {t[-1]:7.0f} s  step {np.median(gaps):.1f} s (max {gaps.max():.0f})  "
              f"max {counts.max():8.0f}  saturated {n_sat}")
    plot_etch_compare(data)
    print(f"figures: {OUT / 'raw_plots'}")


if __name__ == "__main__":
    main()
