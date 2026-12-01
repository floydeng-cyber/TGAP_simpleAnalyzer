"""Used by step 4: the critical dimensions (Width, Gap) of a footprint mask, for each structure.

The mask is the structure's footprint: everything inside the outer edge of its bright edge band. The structures
are raised lines (Hitachi's recipes call them "Line"), so the footprint's edge is the bottom of the sidewalls,
where the paper this work follows measures (Lau et al., IEEE TSM 38(3), 2025, Sec. V-A). Pre-etch the band is a
thin ring and its outer half-height is that bottom; post-etch the band is tens of nm wide and the bottom is its
foot (labels.post_foot, and labels.tcl_middle_line for TCL), where Hitachi's post-etch TGAP values also sit.
All lengths in nm.

Each structure has one recipe; what Width and Gap are follows the layouts of the paper's Fig. 2:
  - TGAP, DTGAP, TTGAP: 1, 2 or 3 horizontal traces (H) enter from the left; a vertical trace (V) on the right.
      Width: V's median width over its straight part (away from its ends and from where H meets it);
      Gap:   from each H's tip to V's facing edge, along H's centre line, averaged over the H traces.
  - UL:    a tongue enters from the top into a U. Rotated a quarter turn, it is a TGAP whose V is the U's
           bottom and whose H is the tongue: Width is the tongue's width, Gap from its tip to the U's bottom.
  - ETE, TETE: 1 or 3 pairs of horizontal lines enter from the left and right edges, tip to tip.
      Width: the lines' median width over their straight parts; Gap: tip to tip along each pair's centre line,
      averaged over the pairs.
  - FLG:   a group of vertical lines; the central one runs to the top edge. Width: the central line's median
           width over the top quarter of the image, above the other lines' tips. No Gap (none in the layout).
  - TCL:   three nested L-shaped lines, the corner at the bottom left. Width: the MIDDLE line's (line 2's) median
           width over the upper part of its vertical leg (where Hitachi measures). It is found counting from the
           inside: line 3 borders the inner open area (always in view pre-etch), line 2 is the one before it; in
           grid columns 5-6 line 1 is out of view, only lines 2 and 3 show, and line 2 is still the second from
           the right. No Gap.

Where the narrowest designs (grid column 1) are not resolved, neighbouring lines merge into one block. Such a
site is flagged "merged"; for ETE, TETE and TCL its Width is then a block's, not a line's, and is left out.
A Gap closed by a neck is 0 and flagged "connected"; the summaries leave those out, as the paper does.
A UL tongue joined to the U only at its sides (by residue lumps, W2/W3 post-etch) is not connected, and its tip
cannot be trusted either: the site is not measured. A Gap at or below 0 that is not a neck means V was found in
the wrong place (e.g. an image showing only a line end): not measured.
"""

import cv2
import numpy as np
from scipy import ndimage as ndi

RECIPES = {  # structure: (handler, how many traces the layout has, quarter turns to the canonical orientation)
    "TGAP": ("tgap", 1, 0), "DTGAP": ("tgap", 2, 0), "TTGAP": ("tgap", 3, 0),
    "UL": ("ul", 1, 1),
    "ETE": ("ete", 1, 0), "TETE": ("ete", 3, 0),
    "FLG": ("flg", 3, 0), "TCL": ("tcl", 2, 0),
}
HAS_GAP = {s: RECIPES[s][0] in ("tgap", "ul", "ete") for s in RECIPES}
# where merged, the Width of these is a block's (several lines read as one), not a line's: kept in the tables with
# the merged flag, left out of every statistic and figure (collect.width_ok, line_width)
BLOCK_IF_MERGED = {"ETE", "TETE", "TCL"}


def line_width(structure: str, merged) -> bool:
    """Whether a measured Width is a line's (not a merged block's)."""
    return not (structure in BLOCK_IF_MERGED and str(merged) == "True")

MIN_SAMPLES = 20  # rows or columns a width needs

# Geometry the last successful measurement used (which rows/columns its Width and Gap came from), for sidewall.py.
# Filled by tgap, ete, flg and tcl on success only; the caller clears it before measuring. Nothing here changes a result.
PROBE: dict = {}


def runs(line: np.ndarray, min_len: int = 1) -> list[tuple[int, int]]:
    """(start, stop) of each run of True in a 1-D bool array; stop is exclusive."""
    d = np.diff(np.concatenate([[0], line.astype(np.int8), [0]]))
    starts, stops = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return [(int(a), int(b)) for a, b in zip(starts, stops) if b - a >= min_len]


def run_at(line: np.ndarray, at: float) -> tuple[int, int] | None:
    """The run of True containing index `at`, or the nearest one."""
    rs = runs(line)
    if not rs:
        return None
    return min(rs, key=lambda r: 0 if r[0] <= at < r[1] else min(abs(r[0] - at), abs(r[1] - 1 - at)))


def edge_runs(line: np.ndarray) -> list[tuple[int, int]]:
    """Runs (>= 4 px) where traces cross an image edge, without slivers: a run beside one over 4 times longer
    (within 6 px) is a sliver of that trace's ragged post-etch rim, not a trace of its own."""
    rs = runs(line, min_len=4)
    return [r for r in rs if not any(s[1] - s[0] > 4 * (r[1] - r[0]) and max(r[0] - s[1], s[0] - r[1]) <= 6
                                     for s in rs)]


def piece_at(labels: np.ndarray) -> int:
    """The piece (connected-component label) most of a run of labels belongs to, ignoring the background (a fused
    band of a hollow block has its hole in the middle)."""
    fg = labels[labels > 0]
    return int(np.bincount(fg).argmax()) if len(fg) else 0


def bad(why: str) -> dict:
    return {"ok": False, "why": why}


def centre_line(comp: np.ndarray, r0: int, r1: int, x_lo: int, x_hi: int) -> int:
    """Row of a horizontal trace's centre line: median of its top/bottom midpoints over columns x_lo..x_hi,
    within rows r0..r1 widened by half the band."""
    h = comp.shape[0]
    pad = (r1 - r0) // 2 + 2
    sub = comp[max(0, r0 - pad):min(h, r1 + pad)]
    mids = []
    for x in range(max(0, x_lo), max(x_lo + 1, x_hi)):
        ys = np.flatnonzero(sub[:, x])
        if len(ys):
            mids.append((ys[0] + ys[-1] + 1) / 2 + max(0, r0 - pad))
    return int(round(np.median(mids))) if mids else (r0 + r1) // 2


def full_centre(comp: np.ndarray, x_tip: int, fallback: int) -> int:
    """Row of a horizontal trace's centre line from the columns where it has its full thickness (the larger of
    its median thickness and its thickness just behind the tip). Post-etch the mask can leave out one side of a
    trace near the image edge (DTGAP/TTGAP col 2, W6-W9), where centre_line looks."""
    sub = comp[:, 5:max(6, x_tip)]
    has = sub.any(axis=0)
    if has.sum() < 80:
        return fallback
    top = np.argmax(sub, axis=0).astype(float)
    bot = (sub.shape[0] - np.argmax(sub[::-1], axis=0)).astype(float)
    ext = np.where(has, bot - top, np.nan)
    ref = max(np.nanmedian(ext), np.nanmedian(ext[-60:-40]))
    full = np.abs(ext - ref) <= 0.1 * ref
    return int(round(np.median(((top + bot) / 2)[full]))) if full.sum() >= 10 else fallback


def ul_enter(m: np.ndarray) -> np.ndarray:
    """UL pre-etch, 2.7 um field (grid col 2): the tongue (rotated to enter from the left) ends inside the image,
    so the recipe would find no trace at the edge. Its rounded far end is cut off, and the rest moved to the edge.
    Left as it is when the tongue already enters at full width, or for a merged block (col 1: too few columns
    show arm, tongue, arm)."""
    w = m.shape[1]
    cols = np.flatnonzero(m.any(axis=0))
    if not len(cols) or cols[0] + 30 >= w:
        return m
    x0 = int(cols[0])
    thick = lambda x: max((b - a for a, b in runs(m[:, x])), default=0)  # noqa: E731
    ref = np.median([thick(x) for x in range(x0 + 30, min(w, x0 + 70))])
    if x0 <= 1 and thick(1) >= 0.9 * ref:
        return m
    cap = next((x for x in range(x0, min(w, x0 + 60)) if thick(x) >= 0.9 * ref), x0)
    if cap <= 1 or sum(len(runs(m[:, x], min_len=4)) >= 3 for x in range(cap, w)) < 40:
        return m
    return np.pad(m[:, cap - 1:], ((0, 0), (0, cap - 1)))


def thickness(comp: np.ndarray, yc: int, xs) -> list[int]:
    """Vertical width of a horizontal trace at each column in xs: the run through (or nearest) its centre row."""
    out = []
    for x in xs:
        r = run_at(comp[:, x], yc)
        if r is not None and r[0] <= yc + 3 and r[1] > yc - 3:
            out.append(r[1] - r[0])
    return out


def tongue_past_residue(mask: np.ndarray, piece: np.ndarray, r0: int, r1: int, v_left: int, nm: float) -> dict:
    """UL tongue joined to the U's arm by a residue lump at its side (post-etch, mostly W3) while the centre line
    is open. Width: the tongue's thickness behind its tip over the columns the lump does not thicken (rows whose
    thickness is over 8 px from the median are dropped, as for V); Gap: tip to the U's bottom along the centre line,
    if the first thing past the tip is the U's bottom and the three lines are resolved. Otherwise the site is not measured."""
    why = bad("tongue joined to U by residue")
    yc = (r0 + r1) // 2
    rs = runs(mask[yc])
    tip = next((b for a, b in rs if a <= 5), 0)
    v_at = next((a for a, b in rs if a >= tip + 2), None)
    if not tip or v_at is None or v_at < v_left - 10:
        return why
    # the tip must be a clean tip: on the rows across the tongue's middle half the tip and the U's bottom sit where
    # they do on the centre line (a lump or the mask's spill at the tip moves them from row to row)
    for y in range(r0 + (r1 - r0) // 4, r1 - (r1 - r0) // 4, max(1, (r1 - r0) // 8)):
        ry = runs(mask[y])
        t = next((b for a, b in ry if a <= 5), 0)
        u = next((a for a, b in ry if a >= t + 2), None)
        if u is None or not tip - 0.25 * (r1 - r0) - 5 <= t <= tip + 4 or abs(u - v_at) > 10:  # a round tip recedes off-centre
            return why
    if sum(len(runs(mask[:, x], min_len=4)) >= 3 for x in range(mask.shape[1])) < 120:
        return why  # arm, tongue and arm seldom apart: a merged block (col 1), where the tongue has no tip of its own
    thick = np.array(thickness(piece, yc, range(5, max(6, tip - max(r1 - r0, 15)))))
    thick = thick[np.abs(thick - np.median(thick)) <= 8] if len(thick) else thick
    if len(thick) < max(5, MIN_SAMPLES // 4):
        return why
    return {"ok": True, "why": "", "connected": False, "merged": False, "width": float(np.median(thick)) * nm,
            "gap": float(v_at - tip) * nm}


# ---------------------------------------------------------------- T-gaps (and the U-line, turned)


def tgap(mask: np.ndarray, nm: float, n_traces: int, tongue: bool = False) -> dict:
    h, w = mask.shape
    # V: the widest run of columns whose longest vertical run is over half the longest one (total fill would
    # also count the H traces, which in TTGAP can fill more of a column than V does)
    col_run = np.array([max((b - a for a, b in runs(mask[:, x])), default=0) for x in range(w)])
    vcols = np.flatnonzero(col_run > 0.5 * col_run.max())
    if len(vcols) == 0:
        return bad("no vertical trace")
    vrun = max(np.split(vcols, np.flatnonzero(np.diff(vcols) > 1) + 1), key=len)
    vrun_orig_start = int(vrun[0])  # save before widening (for tongue measurement)
    # widen it over V's edge columns, where a notch can break the run but the column is still mostly filled
    col_fill = mask.sum(axis=0)
    # UL: the columns through the U's arms and the tongue can be over half full too (post-etch, where they are
    # thick); widening into them put V's centre in the tongue, which then read as joined to V. There a V edge
    # column must be nearly full.
    full = (0.8 if tongue else 0.5) * col_fill[vrun].max()
    a, b = int(vrun[0]), int(vrun[-1])
    while a > 0 and col_fill[a - 1] > full:
        a -= 1
    while b < w - 1 and col_fill[b + 1] > full:
        b += 1
    vrun = np.arange(a, b + 1)
    vc = (vrun[0] + vrun[-1]) // 2
    vrows = np.flatnonzero(mask[:, vc])
    bands = edge_runs(mask[:, 1])  # the H traces, where they enter at the left edge
    if len(vrows) < (0.15 if tongue else 0.3) * h or not bands:
        return bad("missing trace")
    top, bot = int(vrows[0]), int(vrows[-1]) + 1
    _, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    v_id = lab[(top + bot) // 2, vc]
    band_id = lambda b: piece_at(lab[b[0]:b[1], 1])  # noqa: E731
    if tongue:  # the tongue is the band facing the U's middle; others are the U's arms (and slivers or haze
        # pieces, which are much thinner than the tongue)
        wmax = max(b[1] - b[0] for b in bands)
        bands = [b for b in bands if b[1] - b[0] >= 0.5 * wmax]
        bands = [min(bands, key=lambda b: abs((b[0] + b[1]) / 2 - (top + bot) / 2))]
    else:
        # consecutive edge runs of one piece (not V) are one trace: a hollow or notched block crosses the edge
        # as two rims (TTGAP/DTGAP col 1), and would otherwise count as two traces
        fused = []
        for b in bands:
            if fused and band_id(b) == band_id(fused[-1]) and band_id(b) not in (0, v_id):
                fused[-1] = (fused[-1][0], b[1])
            else:
                fused.append(b)
        bands = fused
    merged = len(bands) < n_traces

    # --- Width of V: rows of its straight part, away from its ends and from the junctions with the H traces
    lo, hi = top + int(0.12 * (bot - top)), bot - int(0.12 * (bot - top))
    near_h = np.zeros(h, bool)
    for i, (r0, r1) in enumerate(bands):
        # 10 rows beside each trace, fewer where the next trace is close (TTGAP W9 col 3: 20-30 px apart post-etch,
        # where 10 on each side left no row of V); rows with anything attached to V are dropped below anyway
        above = r0 - bands[i - 1][1] if i > 0 else 40
        below = bands[i + 1][0] - r1 if i + 1 < len(bands) else 40
        near_h[max(0, r0 - min(10, max(2, above // 4))):min(h, r1 + min(10, max(2, below // 4)))] = True
    # probe a few px left of V's own left edge (its median over rows away from H; vrun[0] can sit inside a
    # sloped edge's partly filled columns, where the probe would read V itself as a junction)
    lefts = [a + int(np.argmax(mask[y, a:int(vrun[-1]) + 1])) for y in range(lo, hi) if not near_h[y]
             for a in [max(0, int(vrun[0]) - 30)] if mask[y, a:int(vrun[-1]) + 1].any()]
    vl = int(np.median(lefts)) if lefts else int(vrun[0])
    probe = mask[:, max(0, vl - 10):max(1, vl - 4)].any(axis=1)  # clear of the edge's few-px roughness
    junction = ndi.binary_dilation(probe & ndi.binary_dilation(near_h, iterations=80), iterations=15) | near_h
    c0, c1 = max(0, int(vrun[0]) - 80), min(w, int(vrun[-1]) + 80)
    # V's width on each row is the run through its centre column, not the span of everything near it (debris,
    # residue or an H trace beside V on a counted row would add to the span); rows whose edges stand out from
    # V's median edges by over 8 px carry something attached to V there and are left out
    spans = []
    for y in range(lo, hi):
        if not junction[y] and mask[y, vc]:
            spans.append(run_at(mask[y, c0:c1], vc - c0))
    if spans:
        sl, sr = np.median([s[0] for s in spans]), np.median([s[1] for s in spans])
        spans = [s for s in spans if abs(s[0] - sl) <= 8 and abs(s[1] - sr) <= 8]
    if not tongue and spans and np.mean([c0 + s[1] >= w - 1 for s in spans]) > 0.5:
        # V's run reaches the right image edge on most rows: V is cut by the field, or the mask has taken in the
        # open area beside it (TTGAP col 6 post-etch); either way its width is not V's
        return bad("vertical trace at image border")
    v_widths = [s[1] - s[0] for s in spans]
    v_left = [c0 + s[0] for s in spans]
    stub = False
    if not tongue and len(v_widths) < MIN_SAMPLES:
        if n_traces > 1 and merged:
            # post-etch row 1: the traces are bridged to V and the mask fills the pocket between them, so the
            # block takes V's columns; one piece reaching well above or below the band is V joined to the
            # traces: connected (Width unknown: only the fillet rows are left)
            piece = lab == band_id(bands[0])
            r0, r1 = bands[0][0], bands[-1][1]
            tall = piece[:max(0, r0 - 40)].any(axis=0) | piece[min(h, r1 + 40):].any(axis=0)
            if piece.any() and runs(tall, min_len=MIN_SAMPLES):
                return {"ok": True, "why": "", "connected": True, "merged": True, "width": np.nan, "gap": 0.0}
        if n_traces > 1 and v_id and {band_id(b) for b in bands} == {v_id}:
            # the same where the bands stay one piece with V: bridged to V through the pockets (the piece reaches past
            # the bands, which V does), or one band as tall as the image (the mask fills the pockets and the open left
            # side). The traces alone, with no V in the mask, are one piece too and stay unmeasured
            r0, r1 = bands[0][0], bands[-1][1]
            tall = (lab == v_id)[:max(0, r0 - 15)].any(axis=0) | (lab == v_id)[min(h, r1 + 15):].any(axis=0)
            if (len(bands) > 1 and runs(tall, min_len=MIN_SAMPLES)) or r1 - r0 >= 0.9 * h:
                return {"ok": True, "why": "", "connected": True, "merged": merged, "width": np.nan, "gap": 0.0}
        # V shrunk to a short stub (print failure, post-etch col 1): only its rows beside H are left, no clean rows for a
        # Width, but its edge facing H is clear. Only for H merged into one block (col 1); the stub is the piece(s) apart
        # from H (the "V" found above can be H's own block, wider than the stub); without one the site stays unmeasured
        ids = {band_id(b) for b in bands}
        cands = [i for i in np.unique(lab[lab > 0]) if i not in ids and (lab == i).sum() >= 2000] if n_traces > 1 and merged else []
        sy, sx = np.nonzero(np.isin(lab, cands))
        if not cands or not 0.2 * h <= np.ptp(sy) <= 0.8 * h:  # a stub: a full-height V with no clean rows is not one
            return bad("vertical trace too short")
        v_id = cands[0]
        lab[np.isin(lab, cands)] = v_id  # a stub in two halves is one piece
        vrun = np.arange(sx.min(), sx.max() + 1)
        stub = True

    # --- Gap: each H trace's tip to V; an H trace and V are one piece where a neck joins them
    gaps, joined, h_widths, probe_h = [], 0, [], []
    for r0, r1 in bands:
        h_id = band_id((r0, r1))
        if h_id == 0:
            return bad("missing trace")
        hmask = lab == h_id
        if h_id == v_id and tongue:
            # UL: residue lumps can sit between the tongue's sides and the U's arms and join the two pieces while
            # the tongue's tip is still clear of the U's bottom (W2/W3 post-etch). Joined means joined along the
            # tongue's middle. Joined only at the sides, the residue (and the mask's spill around it) leaves no
            # trustworthy tip, so the site is not measured rather than read as connected.
            mid = range(r0 + (r1 - r0) // 3, r1 - (r1 - r0) // 3)
            if max(next((b for a, b in runs(mask[y]) if a <= 5), 0) for y in mid) < vrun[0] - 2:
                return tongue_past_residue(mask, lab == v_id, r0, r1, int(vrun[0]), nm)
            joined += 1
            continue
        if h_id == v_id:
            if n_traces == 1:
                # TGAP post-etch (W3/W4/W7): thin residue webs from the tip's corners to V join the two pieces
                # while the gap along the centre line is open; as for UL, joined means joined along H's middle
                # (not tested on DTGAP/TTGAP, whose real necks can be hollow at the tip's centre)
                mid = range(r0 + (r1 - r0) // 3, r1 - (r1 - r0) // 3)
                if max(next((b for a, b in runs(mask[y]) if a <= 5), 0) for y in mid) < vrun[0] - 2:
                    return bad("joined by residue")
            joined += 1
            continue
        band_rows = np.zeros(h, bool)
        band_rows[max(0, r0 - (r1 - r0)):min(h, r1 + (r1 - r0))] = True
        hb = hmask & band_rows[:, None]
        x_tip = int(np.flatnonzero(hb.any(axis=0))[-1]) + 1
        # another piece on H's rows between its tip and V: H is broken, so its tip is not real
        between = np.zeros_like(mask)
        between[max(0, r0 - 5):min(h, r1 + 5), x_tip:max(x_tip, int(vrun[0]) - 2)] = True
        others = [i for i in np.unique(lab[between & mask & ~hmask]) if i not in (0, v_id) and (lab == i).sum() >= 50]
        if others:
            return bad("broken horizontal trace")
        yc = centre_line(hb, r0, r1, 5, x_tip // 2)
        if not tongue and not (merged and len(bands) == 1):
            yc = full_centre(hb, x_tip, yc)
        # one band holding all the traces (merged, narrowest designs): its tip is notched between the traces
        # (DTGAP) or led by the middle one (TTGAP); Hitachi's Gap there is the block's closest approach to V, so
        # take the gap on every row of the band's middle 80 % and keep a robust minimum, not the centre row
        rows = range(r0 + (r1 - r0) // 10, r1 - (r1 - r0) // 10) \
            if merged and len(bands) == 1 and n_traces > 1 and not tongue else [yc]
        row_gaps = []
        for y in rows:
            xs = np.flatnonzero(hb[y])
            if not len(xs):
                continue
            tip = xs[-1] + 1
            vxs = np.flatnonzero(lab[y, tip:] == v_id)
            if stub and not len(vxs):  # a stub does not reach every row of H
                continue
            v_at = tip + vxs[0] if len(vxs) else (float(np.median(v_left)) if v_left else np.nan)
            row_gaps.append(float(v_at - tip) * nm)
        if not row_gaps:
            return bad("vertical trace too short" if stub else "missing trace")
        if stub and len(row_gaps) < 0.3 * len(rows):  # a stub beside only a corner of H: not facing it
            return bad("vertical trace too short")
        gaps.append(float(np.percentile(row_gaps, 5)) if len(row_gaps) > 1 else row_gaps[0])
        xs = np.flatnonzero(hb[yc])
        tip_x = xs[-1] + 1 if len(xs) else x_tip
        thick = thickness(hb, yc, range(5, max(6, tip_x - max(r1 - r0, 15))))
        h_widths += thick
        probe_h.append({"comp": hb, "yc": yc, "tip": tip_x, "cols": range(5, max(6, tip_x - max(r1 - r0, 15))),
                        "band": (r0, r1)})
    connected = joined > 0
    if not connected and min(gaps) <= 0:  # a tip at or past V: V was found in the wrong place
        return bad("tip beyond vertical trace")
    gap = 0.0 if connected else float(np.mean(gaps))
    if tongue:
        if connected:  # the tongue runs into the U: measure its width down to where the neck flares out
            r0, r1 = bands[0]
            hb = lab == v_id
            yc = (r0 + r1) // 2
            # Use vrun_orig_start (not widened vrun[0]) to find where the tongue enters the U
            x_end = max(6, vrun_orig_start - 2 * max(r1 - r0, 15))
            h_widths = thickness(hb, yc, range(5, x_end))
            probe_h = [{"comp": hb, "yc": yc, "tip": None, "cols": range(5, x_end), "band": (r0, r1)}]
        if len(h_widths) < max(5, MIN_SAMPLES // 4):  # tongue can be much shorter when thick (post-etch)
            return bad("tongue too short")
        width = float(np.median(h_widths)) * nm
    else:
        width = np.nan if stub else float(np.median(v_widths)) * nm
    PROBE.clear()
    PROBE.update({"h": probe_h, "merged": merged, "connected": connected, "bands": bands})
    return {"ok": True, "why": "", "connected": connected, "merged": merged, "width": width, "gap": gap}


# ---------------------------------------------------------------- end-to-end lines


def ete(mask: np.ndarray, nm: float, n_pairs: int, block: bool = False) -> dict:
    h, w = mask.shape
    left, right = edge_runs(mask[:, 1]), edge_runs(mask[:, w - 2])
    if not left or not right:
        return bad("missing line")
    _, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)

    def fuse(rs, x):  # consecutive edge runs of one piece are one line (a hollow col-1 block crosses as two rims)
        out = []
        for r in rs:
            if out and piece_at(lab[r[0]:r[1], x]) == piece_at(lab[out[-1][0]:out[-1][1], x]):
                out[-1] = (out[-1][0], r[1])
            else:
                out.append(r)
        return out

    left, right = fuse(left, 1), fuse(right, w - 2)
    pairs = []
    for lb in left:  # each left line with the right line it faces (most shared rows)
        overlap = [(min(lb[1], rb[1]) - max(lb[0], rb[0]), rb) for rb in right]
        ov, rb = max(overlap)
        if ov > 0:
            pairs.append((lb, rb))
    if not pairs:
        return bad("lines do not face each other")
    if n_pairs == 1 and len(pairs) > 1:  # ETE: one line pair in the layout; more is a fragmented mask
        return bad("line split")
    # merged: fewer pairs than the layout has, or several left lines facing one right line (a merged block whose
    # left end is notched reads as several lines on that side only)
    merged = len(pairs) < n_pairs or len({rb for _, rb in pairs}) < len(pairs)
    piece = lambda b, x: piece_at(lab[b[0]:b[1], x])  # noqa: E731
    groups = [(lb, rb, {piece(lb, 1)}, {piece(rb, w - 2)}) for lb, rb in pairs]
    if block:
        # a ragged block's mask comes in pieces (col 1: halves, slivers), each a run at the edge: all the runs that
        # face one another are one line, its pieces taken together
        linked = []
        for i, lb in enumerate(left):
            for j, rb in enumerate(right):
                if min(lb[1], rb[1]) > max(lb[0], rb[0]):
                    hit = [g for g in linked if i in g[0] or j in g[1]]
                    linked = [g for g in linked if g not in hit]
                    linked.append(({i}.union(*(g[0] for g in hit)), {j}.union(*(g[1] for g in hit))))
        groups = []
        for li, ri in sorted(linked, key=lambda g: min(left[i][0] for i in g[0])):
            lbs, rbs = [left[i] for i in li], [right[j] for j in ri]
            groups.append(((min(b[0] for b in lbs), max(b[1] for b in lbs)), (min(b[0] for b in rbs), max(b[1] for b in rbs)),
                           {piece(b, 1) for b in lbs} - {0}, {piece(b, w - 2) for b in rbs} - {0}))
        merged = len(groups) < n_pairs
    gaps, joined, widths = [], 0, []
    wlines, tips = [], []  # geometry for sidewall.py: (comp, centre row, columns) of each line in Width; (left, right, row) of each gap
    for lb, rb, lids, rids in groups:
        if not lids or not rids:
            return bad("missing line")
        r0, r1 = min(lb[0], rb[0]), max(lb[1], rb[1])
        band_rows = np.zeros(h, bool)
        band_rows[max(0, r0 - (r1 - r0) // 2):min(h, r1 + (r1 - r0) // 2)] = True
        if lids & rids:
            joined += 1
            comp = np.isin(lab, list(lids)) & band_rows[:, None]
            yc = centre_line(comp, r0, r1, 5, w // 4)
            if 0 < r0 and r1 < h:  # not cut by the top or bottom image edge (see below)
                cols = list(range(5, w // 4)) + list(range(3 * w // 4, w - 5))
                widths += thickness(comp, yc, cols)
                wlines.append((comp, yc, cols))
            continue
        lm, rm = np.isin(lab, list(lids)) & band_rows[:, None], np.isin(lab, list(rids)) & band_rows[:, None]
        if block:  # the holes of a ragged mask would cut a line's thickness short
            lm, rm = ndi.binary_fill_holes(lm), ndi.binary_fill_holes(rm)
        lx = int(np.flatnonzero(lm.any(axis=0))[-1]) + 1
        rx = int(np.flatnonzero(rm.any(axis=0))[0])
        yl = centre_line(lm, *lb, 5, lx // 2)
        yr = centre_line(rm, *rb, (max(rx, lx) + w) // 2, w - 5)
        yc = (yl + yr) // 2
        # a line cut by the top or bottom image edge (TETE col 5-6: the outer lines) is only part of a line:
        # its thickness is not a Width (its tip, and so the Gap, is still whole)
        cut_l, cut_r = not (0 < lb[0] and lb[1] < h), not (0 < rb[0] and rb[1] < h)
        # Margin for rounded tip: use a reasonable fraction of the width, not the full band height
        margin = max(min(lb[1] - lb[0], rb[1] - rb[0]) // 2, 15)
        if rx <= lx:
            # ragged tips overlap in columns while the pieces stay apart: the facing tips touch, the mask leaving a
            # seam of 2-3 px between them (post-etch, TETE col 5-6); one row that close among the middle half of the
            # rows is a neck. Otherwise a slanted slit: its width on the centre row, if both lines are there
            mid = [y for y in range(max(lb[0], rb[0]), min(lb[1], rb[1])) if lm[y].any() and rm[y].any()]
            mid = mid[len(mid) // 4:len(mid) - len(mid) // 4]
            seam = [int(np.flatnonzero(rm[y])[0]) - int(np.flatnonzero(lm[y])[-1]) - 1 for y in mid]
            if seam and min(seam) <= 4:
                joined += 1
                if not cut_l:
                    widths += thickness(lm, yl, range(5, max(6, lx - margin)))
                    wlines.append((lm, yl, range(5, max(6, lx - margin))))
                if not cut_r:
                    widths += thickness(rm, yr, range(min(w - 6, rx + margin), w - 5))
                    wlines.append((rm, yr, range(min(w - 6, rx + margin), w - 5)))
                continue
            xl, xr = np.flatnonzero(lm[yc]), np.flatnonzero(rm[yc])
            if not len(xl) or not len(xr) or xr[0] <= xl[-1]:
                return bad("lines overlap")
        else:
            between = np.zeros_like(mask)
            between[r0:r1, lx:rx] = True
            if [i for i in np.unique(lab[between & mask]) if i not in (0, *lids, *rids) and (lab == i).sum() >= 50]:
                return ete(mask, nm, n_pairs, True) if n_pairs > 1 and not block else bad("broken line")
            xl, xr = np.flatnonzero(lm[yc]), np.flatnonzero(rm[yc])
        tip_l = xl[-1] + 1 if len(xl) else lx
        tip_r = xr[0] if len(xr) else rx
        gaps.append(float(tip_r - tip_l) * nm)
        tips.append((lm, rm, yc))
        if not cut_l:
            widths += thickness(lm, yl, range(5, max(6, tip_l - margin)))
            wlines.append((lm, yl, range(5, max(6, tip_l - margin))))
        if not cut_r:
            widths += thickness(rm, yr, range(min(w - 6, tip_r + margin), w - 5))
            wlines.append((rm, yr, range(min(w - 6, tip_r + margin), w - 5)))
    connected = joined > 0
    if len(widths) < max(5, MIN_SAMPLES // 4):  # relaxed: thick merged blocks have fewer samples
        if not merged:
            return bad("lines too short")
        width = np.nan  # a merged block cut by the image edges: no Width (left out anyway), its Gap still holds
    else:
        # Output width even when merged (it's a block width, but still useful for tracking changes)
        width = float(np.median(widths)) * nm
    PROBE.clear()
    PROBE.update({"lines": wlines, "tips": tips, "merged": merged, "connected": connected})
    return {"ok": True, "why": "", "connected": connected, "merged": merged, "width": width,
            "gap": 0.0 if connected else float(np.mean(gaps))}


# ---------------------------------------------------------------- line groups


def track_down(mask: np.ndarray, y0: int, y1: int, pick) -> list[int]:
    """Widths of one vertical line from row y0 to y1: `pick` chooses its run on row y0, then each row takes the
    run that overlaps the previous one."""
    widths, prev, track = [], None, []
    for y in range(y0, y1):
        rs = runs(mask[y], min_len=2)
        if prev is None:
            prev = pick(rs) if rs else None
            if prev is None:
                continue
        else:
            nxt = [r for r in rs if r[0] < prev[1] and r[1] > prev[0]]
            if not nxt:
                break
            prev = max(nxt, key=lambda r: min(r[1], prev[1]) - max(r[0], prev[0]))
        widths.append(prev[1] - prev[0])
        track.append((y, prev))
    PROBE["track"] = track
    return widths


def flg(mask: np.ndarray, nm: float, n_lines: int) -> dict:
    h, w = mask.shape
    inner = lambda rs: [r for r in rs if r[0] > 1 and r[1] < w - 1]  # noqa: E731
    pick = lambda rs: min(inner(rs), key=lambda r: abs((r[0] + r[1]) / 2 - w / 2)) if inner(rs) else None  # noqa: E731
    y0 = int(0.03 * h)
    widths = track_down(mask, y0, int(0.25 * h), pick)
    # the central line runs to the top edge: if it ends inside the window (line-end pullback, a collapsed tip),
    # the track starts lower and measures the rounded tip, not the line
    if len(widths) < MIN_SAMPLES or not inner(runs(mask[y0], min_len=2)):
        return bad("no central line")
    # lines are counted lower down on a column-filled copy (every FLG line runs off the bottom edge): a merged
    # block's mask can be a hollow shell whose ragged inside would add runs
    filled = np.maximum.accumulate(mask, axis=0)
    n_low = np.median([len(runs(filled[y], min_len=3)) for y in range(int(0.55 * h), int(0.65 * h))])
    return {"ok": True, "why": "", "connected": False, "merged": bool(n_low < n_lines),
            "width": float(np.median(widths)) * nm, "gap": np.nan}


def tcl(mask: np.ndarray, nm: float, n_lines: int, post: bool = False) -> dict:
    h, w = mask.shape
    inner = lambda rs: [r for r in rs if r[0] > 1 and r[1] < w - 1]  # noqa: E731

    def pick(rs):
        """Line 2, counted from the inside: the second run from the right (the last is line 3, which borders the
        inner open area; a run cut by the left edge is line 1 or 2 and counts). A single run is a merged block (or,
        post-etch, the stripe labels.segment_tcl_post draws over line 2)."""
        rs = [r for r in rs if r[1] - r[0] >= 10]
        if post:
            return rs[0] if len(rs) == 1 else None
        return rs[-2] if len(rs) >= 2 else (rs[0] if rs else None)

    y0, y1 = int(0.05 * h), int(0.35 * h)
    widths = track_down(mask, y0, y1, pick)
    if len(widths) < MIN_SAMPLES:
        return bad("no middle line")
    # resolved lines are separate on nearly every row above the corners; a merged block with holes or slits in
    # its mask is split on some rows only (the median count would call it resolved)
    sep = np.mean([len(inner(runs(mask[y], min_len=3))) >= n_lines for y in range(y0, int(0.25 * h))])
    # post-etch the mask holds line 2 alone (labels.segment_tcl_post), which finds no line in a merged block
    merged = False if post else bool(sep < 0.95)
    # Output width even when merged (it's a block width, not a line width, but still useful)
    return {"ok": True, "why": "", "connected": False, "merged": merged,
            "width": float(np.median(widths)) * nm, "gap": np.nan}


# ---------------------------------------------------------------- entry point


def measure(mask: np.ndarray, structure: str, nm_per_px: float, post: bool = False) -> dict:
    """{"ok", "why", "connected", "merged", "width", "gap"} of one footprint mask (bool, 512x512); post: a
    post-etch mask (only TCL's are made differently)."""
    handler, n, turns = RECIPES[structure]
    m = np.ascontiguousarray(np.rot90(mask.astype(bool), turns))
    try:
        if handler == "tgap":
            return tgap(m, nm_per_px, n)
        if handler == "ul":
            return tgap(m if post else ul_enter(m), nm_per_px, n, tongue=True)
        if handler == "ete":
            return ete(m, nm_per_px, n)
        if handler == "flg":
            return flg(m, nm_per_px, n)
        return tcl(m, nm_per_px, n, post)
    except (ValueError, IndexError) as e:  # an empty or degenerate mask
        return bad(f"measure failed: {type(e).__name__}")
