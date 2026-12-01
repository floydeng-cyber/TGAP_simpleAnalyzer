"""Step 4 (per run): segments every pre/post pair with the U-Net and measures its critical dimensions.

What Width and Gap are for each structure is set out in measure.py. Each image is measured at its own scale
(its cond.txt's field of view).

Post-etch masks are completed in two ways the U-Net needs help with: insides closed only by mirroring the
image (fill_mirrored, as for the labels), and grainy line tops it leaves out (post_fill; for UL also post_refill).

Writes to OUT (the run's folder):
  work/masks/{pre,post}/<image>.png  U-Net footprint masks
  metrics.csv                        one row per site: pre and post Width and Gap, their changes, Hitachi's values
  check/chip_0_0.png                 the centre chip's sites: pre + outline (green) | post + outline (magenta)
"""

import csv

import cv2
import numpy as np
import tifffile

import config
import unet
from labels import complete_post, retry_post
from measure import measure
from pairs import PAIR_COLS, read_pairs

GREEN, MAGENTA = (0, 255, 0), (255, 0, 255)
CHECK_CHIP = "0,0"
COLS = PAIR_COLS + ["pre_ok", "pre_why", "pre_connected", "pre_merged", "post_ok", "post_why", "post_connected",
                    "post_merged", "pre_width", "post_width", "d_width", "pre_gap", "post_gap", "d_gap"]

_model = None


def model():
    global _model
    if _model is None:
        _model = unet.load()
    return _model


def outlines(img, masks_colors):
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    for m, color in masks_colors:
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, cnts, -1, color, 1)
    return rgb


def labelled(tile, text):
    tile = cv2.copyMakeBorder(tile, 16, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(tile, text, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
    return tile


def grid(tiles, ncols):
    tiles = tiles + [np.full_like(tiles[0], 255)] * ((-len(tiles)) % ncols)
    return np.vstack([np.hstack(tiles[i:i + ncols]) for i in range(0, len(tiles), ncols)])


def save_rgb(path, rgb):
    cv2.imwrite(str(config.out(path)), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def fmt(v):
    return "" if isinstance(v, float) and not np.isfinite(v) else v


def site_record(net, r: dict) -> tuple[dict, dict, dict]:
    """Masks and Width/Gap of one pre/post pair."""
    rec = {k: r[k] for k in PAIR_COLS}
    imgs, masks = {}, {}
    for kind in ("pre", "post"):
        name = r[f"{kind}_image"]
        img = tifffile.imread(config.image(kind, name))
        mask = unet.predict(net, img)
        if kind == "post":
            mask, a = retry_post(complete_post(mask, img, config.STRUCTURE), img, config.STRUCTURE,
                                 float(r["post_nm_per_px"]), r["grid_col"])
        else:
            a = measure(mask, config.STRUCTURE, float(r["pre_nm_per_px"]))
        cv2.imwrite(str(config.out("work/masks", kind, f"{name}.png")), mask.astype(np.uint8) * 255)
        rec.update({f"{kind}_{k}": fmt(a.get(k, "")) for k in ("ok", "why", "connected", "merged", "width", "gap")})
        imgs[kind], masks[kind] = img, mask
    if rec["pre_ok"] and rec["post_ok"]:
        for k in ("width", "gap"):
            a, b = rec[f"pre_{k}"], rec[f"post_{k}"]
            rec[f"d_{k}"] = b - a if a != "" and b != "" else ""
    return rec, imgs, masks


def main() -> None:
    net, ck = model()
    pairs = [r for r in read_pairs() if r["post_image"]]
    rows, tiles = [], []
    for r in pairs:
        rec, imgs, masks = site_record(net, r)
        rows.append(rec)
        if r["chip"] == CHECK_CHIP:
            two = [outlines(imgs["pre"], [(masks["pre"], GREEN)]), outlines(imgs["post"], [(masks["post"], MAGENTA)])]
            tile = np.hstack([cv2.resize(t, (200, 200), interpolation=cv2.INTER_AREA) for t in two])
            text = (f"c{r['grid_col']} r{r['grid_row']} W {rec['pre_width'] or '-':.4}>{rec['post_width'] or '-':.4} "
                    f"G {rec['pre_gap'] if rec['pre_gap'] != '' else '-':.4}>{rec['post_gap'] if rec['post_gap'] != '' else '-':.4}")
            tiles.append(((int(r["grid_row"]), int(r["grid_col"])), labelled(tile, text)))
    with open(config.out("metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    if tiles:
        save_rgb(f"check/chip_{CHECK_CHIP.replace(',', '_')}.png", grid([t for _, t in sorted(tiles, key=lambda x: x[0])], 6))
    print(f"analyze {config.STRUCTURE} W{config.WAFER}: U-Net step {ck['step']}; {len(rows)} pairs; measurable pre "
          f"{sum(r['pre_ok'] is True for r in rows)}, post {sum(r['post_ok'] is True for r in rows)}", flush=True)
