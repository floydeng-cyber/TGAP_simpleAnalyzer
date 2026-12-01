"""Step 4b (per run): measures every post-etch image of a run, paired or not.

Pre-etch images cover 5 chips per wafer, post-etch images 17 (45 on TGAP Wafer 1): the centre 3x3 block, the
four diagonals at (+-3, +-3) and the four arms at (+-4, 0) and (0, +-5). The change through etch can only be
mapped on the 5 shared chips; the post-etch critical dimensions themselves can be mapped on all of them, which
shows the shape of the etch across the wafer much better.

Masks already made are reused (those of the paired sites are made by `analyze`); under run.py --force only those
written by this process are, and every other image is segmented again the same way (U-Net, then the post-etch
completion of labels.complete_post and labels.retry_post).

Writes OUT/post_all.csv: one row per post-etch image.
"""

import csv

import cv2
import tifffile

import config
import unet
from analyze import model
from labels import complete_post, retry_post
from measure import measure
from pairs import read_sites

COLS = ["structure", "wafer", "chip", "grid_col", "grid_row", "image", "nm_per_px",
        "ok", "why", "connected", "merged", "width", "gap"]


def main() -> None:
    net, _ = model()
    rows = []
    for s in read_sites():
        if s["kind"] != "post":
            continue
        path = config.OUT / "work/masks/post" / f"{s['image']}.png"
        if path.exists() and (not config.FORCE or path.stat().st_mtime >= config.STARTED):  # made by analyze
            mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) > 0
            a = measure(mask, config.STRUCTURE, float(s["nm_per_px"]), post=True)
        else:
            img = tifffile.imread(config.image("post", s["image"]))
            mask, a = retry_post(complete_post(unet.predict(net, img), img, config.STRUCTURE), img, config.STRUCTURE,
                                 float(s["nm_per_px"]), s["grid_col"])
            cv2.imwrite(str(config.out("work/masks/post", f"{s['image']}.png")), mask.astype("uint8") * 255)
        rows.append({"structure": config.STRUCTURE, "wafer": config.WAFER, "chip": s["chip"],
                     "grid_col": s["grid_col"], "grid_row": s["grid_row"], "image": s["image"],
                     "nm_per_px": s["nm_per_px"],
                     **{k: a.get(k, "") for k in ("ok", "why", "connected", "merged", "width", "gap")}})
    with open(config.out("post_all.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"postmap {config.STRUCTURE} W{config.WAFER}: {len(rows)} post-etch images, "
          f"{len({r['chip'] for r in rows})} chips, measurable {sum(r['ok'] is True for r in rows)}", flush=True)
