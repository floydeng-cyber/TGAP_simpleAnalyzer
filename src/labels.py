"""Step 2 (all runs): labels for the U-Net, from several segmentations, each checked before it is kept.

Every segmentation gives the structure's footprint: everything inside the outer edge of its bright edge band.
  - pre-etch (resist): a dark inside with a thin bright edge, on a lighter background;
  - post-etch (Si):    a thick bright rim around an inside about as dark as the background.
Three sources can label an image:
  - "classical": the outer edge where the smoothed intensity rises out of the background (pre-etch) or crosses
    halfway to the edge band's bright level (post-etch); holes filled after mirror-padding, so that a trace
    leaving the image still closes into a ring. It counts the dark haze that lies between close pre-etch lines
    as resist, which joins neighbouring lines in DTGAP, TTGAP and TETE.
  - "rings" (pre-etch): the thin bright edge rings themselves (a ridge filter), and what they enclose. Haze has
    no ring, so close lines stay apart. Lines that run off the image on two sides cannot be closed by the
    mirrored fill; their insides are added where they are as dark as resist.
  - "unet": the current U-Net, its post-etch masks completed and retried as analyze.py does (complete_post,
    retry_post). The first
    round uses unet.SEED_MODEL, trained on TGAP Wafer 1 alone: it fills the background between close lines it
    has not seen, so post-etch it labels only TCL; later rounds use the model trained on every structure.
For each structure and kind the sources are tried in the order ORDER gives (chosen on Wafers 1 and 5, centre
chip, against Hitachi's values); the first whose mask passes QC labels the image.

A mask passes QC when
  - the structure's recipe (measure.py) can measure it;
  - its lines are not merged, except in grid column 1, where the narrowest designs really do merge;
  - pre-etch, where Hitachi measured the site: its Width is within max(15 nm, 8 %) of Hitachi's, and its Gap
    (where open) within max(25 nm, 10 %).
Post-etch there is no Hitachi value for most structures; instead the mask must be plausible against Hitachi's
pre-etch values of the same site: Width above the pre-etch Width, Gap not more than 50 nm above the pre-etch Gap.

A random third of every run's pairs is labelled, both images. HOLDOUT_WAFER is labelled too, but only to measure the
U-Net on (train.py leaves it out), so that Hitachi's values on it stay an independent check.

Writes ROOT_OUT/labels/<structure>/W<n>/{pre,post}/<image>.png (0/255), ROOT_OUT/labels/labels_qc.csv and
ROOT_OUT/labels/sheet_<structure>.png (accepted labels, for checking by eye).
"""

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import tifffile
from scipy import ndimage as ndi

import config
from measure import HAS_GAP, measure

PAD = 512


def robust_background(img: np.ndarray) -> tuple[float, float]:
    """Median and robust sigma of the background, re-estimated from pixels within 3 sigma until stable."""
    v = img.astype(np.float32).ravel()
    med, sig = float(np.median(v)), float(np.std(v))
    for _ in range(10):
        sel = v[np.abs(v - med) < 3 * sig]
        new_med = float(np.median(sel))
        new_sig = 1.4826 * float(np.median(np.abs(sel - new_med)))
        if abs(new_med - med) < 0.1 and abs(new_sig - sig) < 0.1:
            break
        med, sig = new_med, max(new_sig, 1e-3)
    return med, sig


MAX_HOLE_THICKNESS = 140  # px; a trace's inside is thinner than this, the background between traces is not


def fill_mirrored(mask: np.ndarray) -> np.ndarray:
    """Fills the insides of traces. Where a neck joins the traces, the mirrored copies can also close off
    the background in a corner; such holes are thick (a large circle fits inside) and are left unfilled.
    A trace's inside stays thin even where, through a neck, it runs on into the other trace's inside."""
    padded = np.pad(mask, PAD, mode="symmetric")
    filled = ndi.binary_fill_holes(padded)[PAD:-PAD, PAD:-PAD]
    holes = filled & ~mask
    n, lab = cv2.connectedComponents(holes.astype(np.uint8), connectivity=4)
    if n <= 1:
        return mask
    # thickness of each hole: twice its largest inscribed radius (image borders count as open, not walls)
    dist = cv2.distanceTransform(np.pad(holes, 1, constant_values=1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    thick = ndi.maximum(dist, lab, index=np.arange(n)) * 2
    ok = np.asarray(thick) < MAX_HOLE_THICKNESS
    ok[0] = False
    return mask | ok[lab]


def keep_large(mask: np.ndarray, min_area: int) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[lab]


def segment(img: np.ndarray, kind: str) -> np.ndarray:
    """Footprint mask (bool) of the structures in a 512x512 uint8 SEM image; kind is "pre" or "post"."""
    f = img.astype(np.float32)
    bg, sig = robust_background(img)
    if kind == "post":
        sm = cv2.GaussianBlur(f, (0, 0), 2.0)
        rim = np.percentile(sm, 98)
        edge = sm > bg + 0.5 * (rim - bg)
        edge = keep_large(edge, 2000)  # drop particles
        edge = cv2.morphologyEx(edge.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
        mask = fill_mirrored(edge)
    else:
        den8 = cv2.fastNlMeansDenoising(img, None, h=25, templateWindowSize=7, searchWindowSize=21)
        # flatten the slow background shading (a dark haze around traces, gradients across the field),
        # estimated from background pixels only: anything 3 sigma from the background, widened, is left out
        d = den8.astype(np.float32)
        bg0, sig0 = robust_background(den8)
        bgpx = (np.abs(d - bg0) < 3 * sig0).astype(np.uint8)
        bgpx = cv2.erode(bgpx, np.ones((9, 9), np.uint8)).astype(np.float32)
        num = cv2.GaussianBlur(d * bgpx, (0, 0), 30)
        den_w = cv2.GaussianBlur(bgpx, (0, 0), 30)
        shading = num / np.maximum(den_w, 1e-3)
        den = d - shading + 128
        bg, sig = robust_background(np.clip(den, 0, 255).astype(np.uint8))
        sm = cv2.GaussianBlur(den, (0, 0), 1.0)
        top = np.percentile(sm, 99.5)
        # The two edges of a trace differ a lot in brightness (the lower edge of a horizontal trace is
        # often dim), so the bar is set by the noise, not by the brightest edge: 4 sigma above the
        # background, i.e. where the edge rises out of the noise.
        edge = sm > bg + max(4 * sig, 0.15 * (top - bg))
        dark_sm = cv2.GaussianBlur(den, (0, 0), 2.0)
        dark_level = np.percentile(dark_sm, 1)
        inside = dark_sm < bg - 0.5 * (bg - dark_level)
        inside = keep_large(inside, 150)
        # bright edge pieces count only where they touch a dark inside (keeps out bright specks)
        near = cv2.dilate(inside.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        n, lab = cv2.connectedComponents(edge.astype(np.uint8), connectivity=8)
        touching = np.zeros(n, bool)
        touching[np.unique(lab[near & edge])] = True
        touching[0] = False
        body = inside | touching[lab]
        body = cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
        mask = fill_mirrored(body)
    mask = keep_large(mask, 1500)
    mask = ndi.binary_fill_holes(mask)
    mask = cv2.medianBlur(mask.astype(np.uint8) * 255, 5) > 0
    return mask



def flatten(den8: np.ndarray) -> np.ndarray:
    """The denoised image with its slow shading (a dark haze around traces, gradients across the field) taken
    out, estimated from background pixels only."""
    d = den8.astype(np.float32)
    bg0, sig0 = robust_background(den8)
    bgpx = (np.abs(d - bg0) < 3 * sig0).astype(np.uint8)
    bgpx = cv2.erode(bgpx, np.ones((9, 9), np.uint8)).astype(np.float32)
    shading = cv2.GaussianBlur(d * bgpx, (0, 0), 30) / np.maximum(cv2.GaussianBlur(bgpx, (0, 0), 30), 1e-3)
    return d - shading + 128


RING_K = 3.0  # an edge ring: ridge response this many robust SDs above the median
RESIST_DEPTH = 0.45  # a region between rings is resist where it is this far from the background to the darkest 1 %


def segment_rings(img: np.ndarray) -> np.ndarray:
    """Footprint mask of a pre-etch image from the thin bright edge rings around each line."""
    den8 = cv2.fastNlMeansDenoising(img, None, h=25, templateWindowSize=7, searchWindowSize=21)
    d = den8.astype(np.float32)
    den = flatten(den8)
    bg, _ = robust_background(np.clip(den, 0, 255).astype(np.uint8))
    dark = cv2.GaussianBlur(den, (0, 0), 2.0)
    dark_level = np.percentile(dark, 1)
    ridge = cv2.GaussianBlur(d, (0, 0), 1.0) - cv2.GaussianBlur(d, (0, 0), 5.0)
    med = np.median(ridge)
    sig = 1.4826 * np.median(np.abs(ridge - med))
    ring = keep_large(ridge > med + RING_K * sig, 150)
    ring = cv2.morphologyEx(ring.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    mask = fill_mirrored(ring)
    n, lab = cv2.connectedComponents((~mask).astype(np.uint8), connectivity=4)
    if n > 1:
        meds = np.asarray(ndi.median(dark, lab, index=np.arange(1, n)))
        area = np.bincount(lab.ravel(), minlength=n)[1:]
        depth = (bg - meds) / max(bg - dark_level, 1e-3)
        fill = np.concatenate([[False], (depth > RESIST_DEPTH) & (area < 0.5 * mask.size)])
        mask = mask | fill[lab]
    mask = keep_large(mask, 1500)
    mask = ndi.binary_fill_holes(mask)
    return cv2.medianBlur(mask.astype(np.uint8) * 255, 5) > 0


POST_FILL_K = 4.0  # robust SDs from the background's brightness or texture that make a left-out region structure


def post_fill(mask: np.ndarray, img: np.ndarray) -> np.ndarray:
    """Post-etch: fills the regions the U-Net left out whose look differs from the background.

    The post-etch background is dark and smooth. On some wafers the tops of the lines are grainy and lighter, and
    the U-Net leaves patches of them out; a line that runs off two edges of the image (FLG's central line, TCL)
    cannot be closed by the mirrored fill either. A region left out is structure when its median brightness or
    texture (local SD, 9 px) is POST_FILL_K robust SDs from the background's (the largest region left out).

    A line top lies between the line's edges, so the region must also have mask on both sides of it, along its
    rows or along its columns, for at least half of its pixels. The open field beyond a trace that stops at the
    image edge has mask on one side only: it is lighter than the narrow dark gaps between traces (the largest
    region) and was taken for structure (TTGAP col 6 on W1, W5, W7: V's mask ran on to the image border).
    """
    f = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 2.0)
    raw = img.astype(np.float32)
    mu = cv2.blur(raw, (9, 9))
    tex = np.sqrt(np.maximum(cv2.blur(raw * raw, (9, 9)) - mu * mu, 0))
    n, lab = cv2.connectedComponents((~mask).astype(np.uint8), connectivity=4)
    if n <= 2:
        return mask
    area = np.bincount(lab.ravel(), minlength=n)
    area[0] = 0
    bg = int(np.argmax(area))
    core = cv2.erode((lab == bg).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    stats = []
    for v in (f[core], tex[core]):
        m = np.median(v)
        stats.append((m, 1.4826 * np.median(np.abs(v - m)) + 1e-3))
    (bm, bs), (tm, ts) = stats
    out = mask.copy()
    side = lambda m, axis: np.maximum.accumulate(m, axis=axis)  # noqa: E731
    enclosed = (side(mask, 1) & side(mask[:, ::-1], 1)[:, ::-1]) | (side(mask, 0) & side(mask[::-1], 0)[::-1])
    for i in range(1, n):
        if i == bg or area[i] > 0.3 * mask.size:
            continue
        c = lab == i
        if enclosed[c].mean() < 0.5:
            continue
        ce = cv2.erode(c.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        ce = ce if ce.sum() >= 30 else c
        if abs(np.median(f[ce]) - bm) > POST_FILL_K * bs or np.median(tex[ce]) > tm + POST_FILL_K * ts:
            out |= c
    return out


REFILL = {"UL"}  # structures whose post-etch masks also go through post_refill (checked on these only)


def complete_post(mask: np.ndarray, img: np.ndarray, structure: str) -> np.ndarray:
    """A post-etch U-Net mask completed: insides of traces, left-out regions, and (REFILL) left-out line tops.
    (TCL's is replaced in retry_post.)"""
    if structure == "TCL":
        return mask
    mask = post_fill(fill_mirrored(mask), img)
    return fill_each(post_refill(mask, img) if structure in REFILL else mask)


def fill_each(mask: np.ndarray) -> np.ndarray:
    """Each line's own holes filled (mirrored at the image edges, as fill_mirrored); a footprint has none. The
    background between two lines is no single line's hole and stays open, even where the mirrored fill of the
    whole mask would close it."""
    n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    out = mask.copy()
    for i in range(1, n):
        comp = lab == i
        if comp.sum() >= 500:
            out |= fill_mirrored(comp)
    return out


LINE_TOP_THICK = 32  # px: thinnest left-out line top fill_lines adds (largest inscribed circle)
RETRY = {"TETE", "TTGAP"}  # structures whose failed or merged post-etch measurements are retried with fill_lines


def fill_lines(mask: np.ndarray, img: np.ndarray) -> np.ndarray:
    """Post-etch: completes lines whose tops the U-Net left out, and each line's own holes.

    TETE on Wafers 6-9: the U-Net keeps the lines' outer edge bands but leaves out their grainy tops and the
    dark stripe along their middle, so at the image edge three lines read as two bands and the site reads as
    merged. Left-out pixels over halfway from the background to the tops (as in post_refill), in pieces at least
    LINE_TOP_THICK thick that touch exactly one line (a piece touching two would bridge the gap between them), are
    added; then every line's holes are filled on their own, mirrored at the image edges (the dark stripe; the
    gap between two lines is no line's hole and stays open).

    On masks that are already complete it can take in the grey halo outside the edges (Wafers 1, 2, 4), so it
    is used only as a retry, where the plain mask fails (see retry_post).
    """
    f = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 3.0)
    out = ~mask
    core = cv2.erode(out.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    if core.sum() < 1000:
        return mask
    hist, edges = np.histogram(f[core], bins=128)
    hs = ndi.uniform_filter1d(hist.astype(float), 5)
    i = j = int(np.argmax(hs))
    while j > 0 and hs[j] > hs[i] / 2:
        j -= 1
    bg, sig = edges[i], (edges[i] - edges[j]) / 1.1774 + 1e-3
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (REFILL_THICK + 1, REFILL_THICK + 1))
    tops = cv2.morphologyEx((out & (f > bg + POST_FILL_K * sig)).astype(np.uint8), cv2.MORPH_OPEN, disk) > 0
    if tops.sum() < 200:
        return mask
    thr = 0.5 * (bg + np.median(f[tops]))
    fine = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.5)
    cand = cv2.morphologyEx((out & (f > thr) & (fine > thr)).astype(np.uint8), cv2.MORPH_OPEN, disk) > 0
    n, lab = cv2.connectedComponents(cand.astype(np.uint8), connectivity=4)
    _, mlab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    area = np.bincount(lab.ravel(), minlength=n)
    m = mask.copy()
    for i in range(1, n):
        if area[i] < 500:
            continue
        piece = lab == i
        if cv2.distanceTransform(piece.astype(np.uint8), cv2.DIST_L2, 5).max() * 2 < LINE_TOP_THICK:
            continue  # the grey halo outside an edge (20-30 px on Wafer 3), not a line's top (34 px and more)
        ring = cv2.dilate(piece.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & mask
        if len(np.unique(mlab[ring])) == 1:
            m |= piece
    return fill_each(m)


def retry_post(mask: np.ndarray, img: np.ndarray, structure: str, nm_per_px: float, grid_col) -> tuple:
    """(mask, measurement) of a completed post-etch mask. For RETRY structures, a site that fails or reads as
    merged where the design is resolved (grid column > 1) is measured again on fill_lines(mask); the retry is
    kept only if it measures, unmerged. Sites that measure on the plain mask are never changed. TCL's mask is
    replaced by segment_tcl_post (the U-Net cannot tell its lines from its spaces post-etch). The final mask's
    edge is then moved to the band's foot (post_foot)."""
    if structure == "TCL":
        mask = segment_tcl_post(img, grid_col, nm_per_px)
    a = measure(mask, structure, nm_per_px, post=True)
    if structure in RETRY and int(grid_col) > 1 and (a["ok"] is not True or a["merged"]):
        m2 = fill_lines(mask, img)
        b = measure(m2, structure, nm_per_px, post=True)
        if b["ok"] is True and not b["merged"]:
            mask = m2
    if structure != "TCL":  # TCL's edges are placed at the foot by tcl_middle_line
        mask = post_foot(mask, img)
    return mask, measure(mask, structure, nm_per_px, post=True)


REFILL_THICK = 16  # px: the line tops post_refill adds are at least this thick; the halo beside an edge is thinner


def post_refill(mask: np.ndarray, img: np.ndarray) -> np.ndarray:
    """Post-etch: adds line tops the U-Net left out where they open onto the background, so post_fill's
    region test cannot reach them (UL on Wafers 6-9: the grainy tops of the U and the tongue, joined to the gap
    between them).

    The background's level and noise come from its histogram peak (left half-width, so the darker gaps and the
    lighter halo do not widen it). Pixels clearly above it, in thick pieces, are line top; their median is the
    tops' level. A pixel is then added where it is over halfway from the background to the tops, both on a
    3 px blur (smooth over the grain) and on a 1.5 px blur (keeps gaps only a few pixels wide, where post-etch
    lines nearly touch), and lies in a piece at least REFILL_THICK thick (an opening drops the halo along the
    outer edges). Small holes left inside a line (dark pits on the tops) are closed. A mask with nothing left
    out is returned unchanged.
    """
    f = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 3.0)
    out = ~mask
    core = cv2.erode(out.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    if core.sum() < 1000:
        return mask
    hist, edges = np.histogram(f[core], bins=128)
    hs = ndi.uniform_filter1d(hist.astype(float), 5)
    i = j = int(np.argmax(hs))
    while j > 0 and hs[j] > hs[i] / 2:
        j -= 1
    bg, sig = edges[i], (edges[i] - edges[j]) / 1.1774 + 1e-3
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (REFILL_THICK + 1, REFILL_THICK + 1))
    tops = cv2.morphologyEx((out & (f > bg + POST_FILL_K * sig)).astype(np.uint8), cv2.MORPH_OPEN, disk) > 0
    if tops.sum() < 200:
        return mask
    thr = 0.5 * (bg + np.median(f[tops]))
    fine = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.5)
    cand = cv2.morphologyEx((out & (f > thr) & (fine > thr)).astype(np.uint8), cv2.MORPH_OPEN, disk) > 0
    n, lab = cv2.connectedComponents(cand.astype(np.uint8), connectivity=4)
    keep = np.bincount(lab.ravel(), minlength=n) >= 500
    keep[0] = False
    m = mask | keep[lab]
    holes = ndi.binary_fill_holes(m) & ~m
    n, lab = cv2.connectedComponents(holes.astype(np.uint8), connectivity=4)
    small = np.bincount(lab.ravel(), minlength=n) < 400
    small[0] = False
    return m | small[lab]


FOOT = 0.15  # post-etch edge: background + this fraction of the way up to the bright band's peak
FOOT_REACH = 12  # px: the furthest the edge moves out
FOOT_GUARD = 0.35  # growth ends at the first ring that rises again after falling below this fraction of the band
GAP_FLOOR = 0.75  # in a gap, the base moves this fraction of the way from the background down to the gap's floor
GAP_ZONE = 50  # px: a gap is where the distances to the nearest two pieces add up to less than this
GAP_NECK = 8  # px: ... and within this much of the gap's narrowest crossing nearby


def _grow(mask, f, fs, bg, base, split, guard):
    """mask plus the pixels within FOOT_REACH that are above base + FOOT of the way to the band's peak, connected
    to it (see post_foot)."""
    dist_out, (iy, ix) = ndi.distance_transform_edt(~mask, return_indices=True)
    band = mask & (ndi.distance_transform_edt(mask) <= 25)
    pk = ndi.grey_dilation(np.where(band, f, 0), size=(51, 51))[iy, ix]  # the band's peak, at the nearest edge
    cand = ~mask & ~split & (f > base + FOOT * (pk - base)) & (dist_out <= FOOT_REACH) & (pk > base)
    if guard:
        ring = np.rint(dist_out).astype(int)
        ok, keep, prev = np.ones(mask.shape, bool), np.zeros(mask.shape, bool), None
        for d in range(1, FOOT_REACH + 1):
            r = (ring == d) & ~mask
            den = cv2.blur(r.astype(np.float32), (31, 31), borderType=cv2.BORDER_REFLECT)
            n = (cv2.blur(np.where(r, fs, 0).astype(np.float32), (31, 31), borderType=cv2.BORDER_REFLECT)
                 / np.maximum(den, 1e-6) - base) / np.maximum(pk - base, 1e-3)
            have = den * 961 >= 3
            if prev is not None:
                ok &= ~(have & (n < FOOT_GUARD) & (n > prev))
            keep |= r & ok & have
            prev = n if prev is None else np.where(have, n, prev)
        cand &= keep
    return ndi.binary_propagation(mask, mask=mask | cand)


def _split(mask):
    """The boundaries between the zones nearest to each piece of mask, 3 px wide."""
    _, (iy, ix) = ndi.distance_transform_edt(~mask, return_indices=True)
    lab, _ = ndi.label(mask, structure=np.ones((3, 3)))
    owner = lab[iy, ix]
    split = np.zeros(mask.shape, bool)
    split[:, 1:] |= owner[:, 1:] != owner[:, :-1]
    split[1:, :] |= owner[1:, :] != owner[:-1, :]
    return ndi.binary_dilation(split) & ~mask


def post_foot(mask: np.ndarray, img: np.ndarray) -> np.ndarray:
    """A post-etch footprint with its edge moved out from the bright band's half-height to the band's foot.

    Post-etch the sidewall shows as a band tens of nm wide; its half-height lies part-way up the sidewall, its foot
    at the sidewall's bottom, which is where the footprint's edge is meant to be (measure.py) and where Hitachi's
    post-etch TGAP values sit. Pixels outside the mask are added, up to FOOT_REACH px out, where a 2.5 px blur is
    above base + FOOT of the way to the band's peak:
      - the peak is the band's (its maximum within 25 px of the edge, over a 51 px window), read at the nearest
        edge pixel, so it does not fall off with distance from the mask (a shorter-ranged peak let the threshold
        slide down the faint skirt outside the band on W2/W3/W8: Width +12 to +25 nm against Hitachi);
      - the base is the background (median beyond 30 px), and growth ends at the first 1 px ring (averaged
        along the edge over 31 px, on a 1 px blur) that rises again after falling below FOOT_GUARD of the band:
        a faint halo or residue skirt beyond a dark trough (W1-W3, W8; residue veils around TGAP row-1 junctions)
        is not the sidewall, though the 2.5 px blur fills in the trough;
      - then a second pass grows into gaps between pieces (GAP_ZONE, near their narrowest crossing: GAP_NECK)
        with the base moved GAP_FLOOR of the way down to the gap's own floor, with the same guard, and fills the
        pinholes it leaves: a narrow gap is darker than the open field, so measured from the open field the edge
        stopped up the slope (narrow TGAP gaps +15 to +45 nm against Hitachi; now within about +5 to +13).
    Each piece grows only into the pixels nearer to it than to any other piece, with a gap kept where two such
    zones meet, so no growth joins two pieces. The added rim is opened (2 px) and the result closed (1 px) to
    keep the edge as smooth as the U-Net's. Pre-etch the band is a thin ring and the two levels lie within 1-3 nm,
    so pre-etch masks are left as they are."""
    disk = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)).astype(bool)  # noqa: E731
    f = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 2.5)
    fs = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.0)
    dist_out = ndi.distance_transform_edt(~mask)
    far = dist_out > 30
    bg = float(np.median(f[far])) if far.sum() > 1000 else float(np.percentile(f, 20))
    split = _split(mask)
    grown = _grow(mask, f, fs, bg, bg, split, guard=True)
    added = ndi.binary_opening((grown & ~mask) | (ndi.binary_dilation(mask, disk(1)) & grown), disk(2)) & ~mask
    out = (ndi.binary_closing(mask | added, disk(1)) & ~split) | mask
    # second pass, in the gaps between pieces, from the gap's own floor
    lab, n = ndi.label(out, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel())
    big = [i for i in range(1, n + 1) if sizes[i] >= 400]
    if len(big) < 2:
        return out
    ds = np.sort(np.stack([ndi.distance_transform_edt(lab != i) for i in big]), axis=0)
    ssum = ds[0] + ds[1]  # the width of the gap through each pixel, between the two pieces nearest to it
    # the gap, near its narrowest part (within GAP_NECK px of the narrowest crossing nearby): a tip and what it faces,
    # not the side of a trace further along
    between = (ssum < GAP_ZONE) & (ssum <= ndi.grey_erosion(ssum, size=(41, 41)) + GAP_NECK) & ~out
    d2 = ndi.distance_transform_edt(~out)
    ero = ndi.grey_erosion(f, size=(15, 15))
    open_field = d2 > 45
    # a 15 px minimum reads below the true floor by the noise; the same minimum over the open field gives the bias
    bias = bg - float(np.median(ero[open_field])) if open_field.sum() > 500 else 0.0
    floor = ndi.grey_erosion(np.where(between, f, np.inf), size=(15, 15)) + bias
    base = np.where(between & np.isfinite(floor), np.minimum(bg, bg - GAP_FLOOR * (bg - floor)), bg)
    split2 = _split(out)
    grown2 = _grow(out, f, fs, bg, base, split2 | ~(between | out), guard=True)
    new = (out | ndi.binary_opening(grown2 & ~out, disk(1))) & ~(split2 & ~out)
    holes = ndi.binary_fill_holes(new) & ~new  # pinholes the threshold leaves in the added gap fill
    hl, hn = ndi.label(holes)
    small = np.bincount(hl.ravel(), minlength=hn + 1) < 150
    small[0] = False
    new |= small[hl] & between
    return (ndi.binary_closing(new, disk(1)) & ~(split2 & ~out)) | out


TCL_FLOOR_W = 0.75  # how far a foot's base moves from the open area's level down to the space's floor
TCL_BANDS = ((0.02, 0.06), (0.06, 0.10))  # two row bands whose median profiles cross the vertical legs, above every corner
TCL_STRIPE = (0.0, 0.40)  # rows the middle line's stripe is drawn over (measure.tcl reads 5-35 %)
TCL_PITCH_NM = {2: 398, 3: 496, 4: 597, 5: 695, 6: 800}  # line + space, by grid column (pre-etch masks; the etch keeps the pitch)
TCL_SPACE_TOL = 0.055  # a space's floor is within this fraction of the profile's range of the lowest valley
TCL_TOP_GAP = 0.07  # line tops (W1, W4-W9) lie this fraction of the profile's range above the spaces' floor; W2-W3's do not
TCL_BAND_TOL = 8  # px: the two bands' edges agree within this (an arc or a tilt would pull them apart)


def _tcl_valleys(p: np.ndarray) -> list[int]:
    """Valleys of a profile (prominence 15 % of its range; a minimum at the image edge counts), without those inside
    a bright band (above 40 % of the range)."""
    from scipy.signal import find_peaks
    span, lo = float(np.percentile(p, 99) - np.percentile(p, 1)), float(np.percentile(p, 1))
    v, _ = find_peaks(-np.r_[p.max(), p, p.max()], prominence=0.15 * span)
    return [int(x) - 1 for x in v if 0 <= x - 1 < len(p) and p[x - 1] < lo + 0.4 * span]


def _tcl_features(p: np.ndarray) -> tuple[list, bool, bool]:
    """(features, left, right): the profile's bright features as [first, last] peak positions (close peaks of like
    height with a shallow dip between them are one), and whether a wide band stands beside an open area on the
    left / right.

    From outside to inside a post-etch profile reads: open area | line 1's wide outer band | line 1's inner rim |
    space S_a | line 2's outer rim | line 2's inner rim | space S_b | line 3's outer rim | line 3's wide inner band |
    inner open area: six features (a line's rims may merge into one hump, W5-W9). The outer and the inner band are
    higher than the rims and have 15 px or more of flat open area beyond them (`left`, `right`)."""
    from scipy.signal import find_peaks
    span = float(np.percentile(p, 99) - np.percentile(p, 1))
    pk, _ = find_peaks(np.r_[p[0], p, p[-1]], prominence=0.2 * span)
    g = []
    for k in (int(x) - 1 for x in pk):
        j = g[-1][1] if g else -1
        if g and k - j < 40 and abs(p[j] - p[k]) < 0.15 * span and p[j:k].min() > min(p[j], p[k]) - 0.35 * span:
            g[-1][1] = k
        else:
            g.append([k, k])
    if len(g) < 4:
        return g, False, False
    rim = float(np.median([float(p[a:b + 1].max()) for a, b in g[1:-1]]))

    def band(q, first, top):  # a band higher than the rims, with 15 px of flat open area before it
        lo = float(q[:first + 1].min())
        k = int(np.argmax(q[:first + 1] > lo + 0.25 * (q[first] - lo)))
        return top >= rim + 0.15 * span and k >= 15 and np.ptp(q[:k]) <= 0.3 * span

    left = band(p, g[0][0], float(p[g[0][0]:g[0][1] + 1].max()))
    right = band(p[::-1], len(p) - 1 - g[-1][1], float(p[g[-1][0]:g[-1][1] + 1].max()))
    return g, left, right


def _tcl_line2(p: np.ndarray, grid_col: int, nm_per_px: float) -> tuple[tuple[float, float] | None, str]:
    """((outer, inner) edge of TCL's middle line on a profile across the vertical legs (left = outside), how) or
    (None, why).

    Line 2 is the line between the two spaces S_a (lines 1 | 2) and S_b (2 | 3), wherever it lies in the image
    (in columns 5-6 line 1 is often out of view, or its outer band; only the two spaces are needed). A space's
    floor is the darkest level of the profile (46-50 grey levels on every wafer); what tells the spaces from the
    lines' tops differs between wafers:
      - "depth" (W1, W4-W9: a line's top is higher than the spaces: W1 59-64, W5 60-84, W7 about 100): exactly two
        valleys within TCL_SPACE_TOL of the lowest, and no other valley within TCL_TOP_GAP of it, are the spaces.
        A valley within 8 px of the image edge counts only if its floor is flat there (the dark space beside
        the image edge: W1 col 6). Where the count below is complete (both bands in view and six features) it
        must agree, or the site fails. Counted from one side only it is not used to overrule depth: W5-W9 merge a
        line's rims into one hump, which shifts the count (on W6 and W9 it was the count that was wrong where
        the two disagreed).
      - "count" (W2, W3: the tops are as dark as the spaces, depth would take a top for a space): the spaces are
        found counting the six bright features from a wide band beside an open area, from the outside or the
        inside (_tcl_features; five or six features, since the outer or the inner band may be cut). With both
        bands in view there must be six.
    Fewer than two spaces in view (the outer space is cut off in many columns 5-6 images) is not measured.
    Each edge is the line's foot on the space's side, as post_foot places other structures' edges: FOOT of the way
    up to that rim's peak from a base that is TCL_FLOOR_W of the way from the open area's level down to the space's
    own floor (a space is darker than the open area and its lower sidewall is shadowed; from the open area's level
    the edge stopped higher up the slope), found going out from the rim's peak. The open area's level is a flat
    end of the profile, or 27 % of its range above its floor where none is in view (the edge moves by less than
    2 grey levels with it)."""
    span, lo = float(np.percentile(p, 99) - np.percentile(p, 1)), float(np.percentile(p, 1))
    def floor_in_view(x):  # a valley within 8 px of the image edge counts only if its floor is flat (12 px or more)
        if 8 <= x < len(p) - 8:
            return True
        a = b = x
        while a > 0 and p[a - 1] <= p[x] + 0.04 * span:
            a -= 1
        while b < len(p) - 1 and p[b + 1] <= p[x] + 0.04 * span:
            b += 1
        return b - a + 1 >= 12

    v = [x for x in _tcl_valleys(p) if floor_in_view(x)]
    g, left, right = _tcl_features(p)
    low_at = lambda a, b: a + int(np.argmin(p[a:b + 1]))  # noqa: E731
    # where the spaces lie by count: S_a after the second feature from the outside, S_b before the second from the
    # inside (true whether or not the rims merge); the other space's place depends on whether they do (rim-like, the
    # six features all there, which dark tops mean)
    ia = (g[1][1], g[2][0]) if left else None
    ib = (g[-3][1], g[-2][0]) if right else None
    xa = xb = None
    how = ""
    if len(v) >= 2:
        low = min(p[x] for x in v)
        deep = [x for x in v if p[x] <= low + TCL_SPACE_TOL * span]
        near = [x for x in v if x not in deep and p[x] < low + TCL_TOP_GAP * span]  # too close to tell from a space
        if low <= lo + 0.08 * span:
            if len(deep) == 2 and not near:
                xa, xb = deep
                how = "depth"
                if left and right and len(g) == 6:
                    if abs(low_at(*ia) - xa) > 12 or abs(low_at(*ib) - xb) > 12:
                        return None, "depth and count differ"
                    how = "depth+count"
            elif len(g) >= 5 and (left or right):  # dark tops (W2, W3): the six features are all there: count
                if left:
                    xa, xb = low_at(*ia), low_at(g[3][1], g[4][0])
                else:
                    xa, xb = low_at(g[-5][1], g[-4][0]), low_at(*ib)
                how = "count"
                if left and right and len(g) != 6:
                    return None, "count not six features"
    if xa is None:
        return None, "spaces not found"
    pitch = TCL_PITCH_NM.get(int(grid_col), 600) / nm_per_px
    if not 0.5 * pitch <= xb - xa <= 1.5 * pitch:
        return None, "spacing"
    mid = (xa + xb) // 2
    pl, pr = float(p[xa:mid].max()), float(p[mid:xb + 1].max())  # the rims' peaks
    if min(pl, pr) < lo + 0.35 * span:
        return None, "no rims"
    flat = [float(np.median(t)) for t in (p[:30], p[-30:]) if np.ptp(t) <= 0.12 * span and t.mean() > lo + 0.15 * span]
    o = float(np.mean(flat)) if flat else lo + 0.27 * span

    def foot(x, pk):
        base = o - TCL_FLOOR_W * (o - p[x]) if p[x] < o else o
        return base + FOOT * (pk - base)

    fa, fb = foot(xa, pl), foot(xb, pr)
    ka, kb = xa + int(np.argmax(p[xa:mid])), mid + int(np.argmax(p[mid:xb + 1]))  # the rims' peaks
    i = ka - int(np.argmax(p[xa:ka + 1][::-1] < fa)) + 1  # first rise through the foot, going out from the rim's peak
    j = kb + int(np.argmax(p[kb:xb + 1] < fb)) - 1
    left = i - 1 + (fa - p[i - 1]) / (p[i] - p[i - 1]) if p[i] != p[i - 1] else float(i)
    right = j + (p[j] - fb) / (p[j] - p[j + 1]) if j + 1 < len(p) and p[j] != p[j + 1] else float(j)
    return ((left, right), how) if right - left >= 20 else (None, "degenerate")


def tcl_middle_line(img: np.ndarray, grid_col, nm_per_px: float = 3.90625) -> tuple[tuple[float, float] | None, str]:
    """((outer, inner) edge, how) of TCL's middle line on a post-etch image, or (None, why): _tcl_line2 on the
    median profile of each of two row bands (TCL_BANDS, 2-10 % of the rows, above every corner), which must agree
    within TCL_BAND_TOL px; the edges are their means. Grid column 1 (a merged block) is not measured."""
    h = img.shape[0]
    f = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.5)
    out = []
    for a, b in TCL_BANDS:
        p = ndi.gaussian_filter1d(np.median(f[int(a * h):int(b * h)], axis=0), 1.5)
        e, how = _tcl_line2(p, grid_col, nm_per_px)
        if e is None:
            return None, how
        out.append(e)
    if max(abs(out[0][0] - out[1][0]), abs(out[0][1] - out[1][1])) > TCL_BAND_TOL:
        return None, "row bands differ"
    return (float(np.mean([e[0] for e in out])), float(np.mean([e[1] for e in out]))), how


def segment_tcl_post(img: np.ndarray, grid_col, nm_per_px: float = 3.90625) -> np.ndarray:
    """TCL post-etch footprint of the middle line (line 2), as a stripe over the vertical legs (TCL_STRIPE rows).

    The U-Net fills the whole field post-etch (the nested lines and spaces look alike to it), so TCL's
    post-etch mask comes from the profile instead: tcl_middle_line's edges. Grid column 1 is a merged block
    (pre-etch, nearly always; post-etch only the block's two open-side bands show) and is left empty, as is any
    image where the line is not found."""
    h, w = img.shape
    m = np.zeros(img.shape, bool)
    if int(grid_col) == 1:
        return m
    e, _ = tcl_middle_line(img, grid_col, nm_per_px)
    if e is not None:
        a, b = int(round(e[0])), int(round(e[1]))
        m[int(TCL_STRIPE[0] * h):int(TCL_STRIPE[1] * h), max(a, 0):min(b, w)] = True
    return m


# ---------------------------------------------------------------- sources and QC

ORDER = {  # (structure, kind) -> label sources, best first
    **{(s, "pre"): ["rings", "classical", "unet"] for s in ("TGAP", "DTGAP", "TTGAP", "UL", "TETE")},
    ("ETE", "pre"): ["classical", "rings", "unet"],
    ("FLG", "pre"): ["unet", "rings"],
    ("TCL", "pre"): ["unet"],
    # post-etch, the TGAP-only seed U-Net fills the background between close lines (UL, TTGAP, TETE) and is used
    # only for TCL, where the classical rule fails; a U-Net trained on every structure is used for all
    **{(s, "post"): ["classical", "unet"] for s in config.STRUCTURES},
    ("TCL", "post"): ["unet"],
}
SEED_ONLY_POST = {"TCL"}  # post-etch structures the seed U-Net may label
W_TOL = (15.0, 0.08)  # nm, fraction of Hitachi's value: the larger applies
G_TOL = (25.0, 0.10)
# Post-etch labels must be plausible: the bottom of an etched line is wider than the resist line it came from
# (every structure measured reliably so far grows by 100-270 nm), and its Gap does not open up. A U-Net mask that
# leaves a line's inside out measures only the sidewall band (about 115 nm), below the pre-etch Width.
POST_MIN_GROWTH = 0.0  # nm
POST_MAX_GAP_GROWTH = 50.0  # nm
EVERY = 3  # a third of the pairs is labelled
SHOW = 24  # labels per kind on each sheet


def num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def qc(a: dict, structure: str, kind: str, row: dict) -> str:
    """Why a mask cannot be a label, or "" when it can."""
    if not a["ok"]:
        return a["why"]
    if a["merged"] and int(row["grid_col"]) > 1:
        return "merged lines"
    if kind == "post":  # plausible against Hitachi's pre-etch values of the same site
        hw, hg = num(row["hitachi_pre_width"]), num(row["hitachi_pre_gap"])
        if np.isfinite(hw) and np.isfinite(a["width"]) and a["width"] < hw + POST_MIN_GROWTH:
            return "post Width not above pre"
        if HAS_GAP[structure] and not a["connected"] and np.isfinite(hg) and hg > 0 and a["gap"] > hg + POST_MAX_GAP_GROWTH:
            return "post Gap above pre"
    if kind == "pre":
        hw, hg = num(row["hitachi_pre_width"]), num(row["hitachi_pre_gap"])
        if not np.isfinite(hw):
            return "no Hitachi width"
        if not np.isfinite(a["width"]) or abs(a["width"] - hw) > max(W_TOL[0], W_TOL[1] * hw):
            return "width off Hitachi"
        if HAS_GAP[structure] and not a["connected"] and np.isfinite(hg) and hg > 0                 and abs(a["gap"] - hg) > max(G_TOL[0], G_TOL[1] * hg):
            return "gap off Hitachi"
    return ""


def label_path(structure, wafer, kind, name) -> Path:
    return config.root_out(".work", "labels", structure, f"W{wafer}", kind, f"{name}.png")


def _classical(job) -> dict:
    """Tries the sources that need no U-Net, in order, until one passes QC."""
    rec = job["rec"]
    img = tifffile.imread(Path(job["folder"]) / f"{rec['image']}.tif")
    tried = []
    for src in ORDER[(rec["structure"], rec["kind"])]:
        if src == "unet":
            break
        mask = segment(img, rec["kind"]) if src == "classical" else segment_rings(img)
        a = measure(mask, rec["structure"], float(rec["nm_per_px"]))
        why = qc(a, rec["structure"], rec["kind"], job["row"])
        tried.append(f"{src}: {why or 'ok'}")
        if not why:
            cv2.imwrite(str(label_path(rec["structure"], rec["wafer"], rec["kind"], rec["image"])), mask.astype(np.uint8) * 255)
            return {**rec, "source": src, "ok": True, "why": "", "width": a["width"], "gap": a["gap"], "tried": "; ".join(tried)}
    return {**rec, "source": "", "ok": False, "why": tried[-1].split(": ", 1)[1] if tried else "", "width": "", "gap": "",
            "tried": "; ".join(tried)}


def jobs() -> list[dict]:
    out = []
    runs = config.find_runs()
    for (s, w), folders in runs.items():
        config.set_run(s, w, runs)
        pairs = list(csv.DictReader(open(config.OUT / "work/pairs.csv")))
        # a random third, the same each time (every third row would keep only grid columns 1 and 4)
        rng = np.random.default_rng(config.STRUCTURES.index(s) * 100 + w)
        pick = sorted(rng.choice(len(pairs), size=len(pairs) // EVERY, replace=False))
        for row in (pairs[i] for i in pick):
            for kind in ("pre", "post"):
                if not row[f"{kind}_image"]:
                    continue
                rec = {"structure": s, "wafer": w, "kind": kind, "image": row[f"{kind}_image"], "chip": row["chip"],
                       "grid_col": row["grid_col"], "grid_row": row["grid_row"], "nm_per_px": row[f"{kind}_nm_per_px"],
                       "folder": str(folders[kind])}
                out.append({"rec": rec, "folder": str(folders[kind]), "row": row})
    return out


COLS = ["structure", "wafer", "kind", "image", "chip", "grid_col", "grid_row", "nm_per_px", "folder",
        "source", "ok", "why", "width", "gap", "tried"]


def sheet(structure: str, rows: list[dict]) -> None:
    """Accepted labels of one structure, outlined on their images: the first SHOW of each kind, spread over
    wafers and cells."""
    tiles = []
    for kind, color in (("pre", (0, 255, 0)), ("post", (255, 0, 255))):
        ok = [r for r in rows if r["structure"] == structure and r["kind"] == kind and r["ok"]]
        for r in ok[:: max(1, len(ok) // SHOW)][:SHOW]:
            img = tifffile.imread(Path(r["folder"]) / f"{r['image']}.tif")
            m = cv2.imread(str(label_path(structure, r["wafer"], kind, r["image"])), cv2.IMREAD_GRAYSCALE) > 0
            rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(rgb, cnts, -1, color, 2)
            rgb = cv2.resize(rgb, (170, 170), interpolation=cv2.INTER_AREA)
            cv2.putText(rgb, f"{kind} W{r['wafer']} c{r['grid_col']}r{r['grid_row']} {r['source']}", (2, 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 255, 255), 1, cv2.LINE_AA)
            tiles.append(cv2.copyMakeBorder(rgb, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    if not tiles:
        return
    tiles += [np.full_like(tiles[0], 255)] * ((-len(tiles)) % 8)
    cv2.imwrite(str(config.root_out(".work", "labels", f"sheet_{structure}.png")),
                np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]))


def main() -> None:
    import unet  # torch is loaded only here, so that the worker processes stay light

    todo = jobs()
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_classical, todo, chunksize=16))
    model_file = unet.model_path() if unet.model_path().exists() else unet.SEED_MODEL
    model, _ = unet.load(model_file)
    seed = model_file == unet.SEED_MODEL
    for i, (job, r) in enumerate(zip(todo, rows)):
        if r["ok"] or "unet" not in ORDER[(r["structure"], r["kind"])]:
            continue
        if seed and r["kind"] == "post" and r["structure"] not in SEED_ONLY_POST:
            continue
        img = tifffile.imread(Path(job["folder"]) / f"{r['image']}.tif")
        mask = unet.predict(model, img)
        if r["kind"] == "post":  # completed and retried as analyze.py does
            mask, a = retry_post(complete_post(mask, img, r["structure"]), img, r["structure"],
                                 float(r["nm_per_px"]), r["grid_col"])
        else:
            a = measure(mask, r["structure"], float(r["nm_per_px"]))
        why = qc(a, r["structure"], r["kind"], job["row"])
        r["tried"] = "; ".join([x for x in [r["tried"], f"unet: {why or 'ok'}"] if x])
        if not why:
            cv2.imwrite(str(label_path(r["structure"], r["wafer"], r["kind"], r["image"])), mask.astype(np.uint8) * 255)
            r.update(source="unet", ok=True, why="", width=a["width"], gap=a["gap"])
        else:
            r["why"] = why
    with open(config.root_out(".work", "labels", "labels_qc.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"labels: U-Net source {Path(model_file).relative_to(config.PROJECT)}")
    for s in config.STRUCTURES:
        for kind in ("pre", "post"):
            k = [r for r in rows if r["structure"] == s and r["kind"] == kind]
            src = {}
            for r in k:
                if r["ok"]:
                    src[r["source"]] = src.get(r["source"], 0) + 1
            fails = {}
            for r in k:
                if not r["ok"]:
                    fails[r["why"]] = fails.get(r["why"], 0) + 1
            print(f"labels: {s} {kind}: {sum(r['ok'] for r in k)}/{len(k)} pass {src}; failures {fails}")
        sheet(s, rows)


def read_qc() -> list[dict]:
    return list(csv.DictReader(open(config.ROOT_OUT / ".work/labels/labels_qc.csv")))
