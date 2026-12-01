"""Step 1 (per run): indexes the images by structure, then pairs each pre-etch structure with its post-etch image
and Hitachi's results.

A site is (chip, grid_col, grid_row): the chip number and the cell on the chip's 6x6 grid of test structures,
read from each image's cond.txt (chip coordinates in um, 50 um pitch). Columns and rows are numbered 1-6 from
the run's smallest coordinate; the 1 um jitter some runs have between rows rounds away.

Pairs are matched by site, not by file name: in these runs the same file name names different structures.
Hitachi's values are matched by site too, through the chip coordinate their .msr gives each result.

Each image's scale (nm per pixel) comes from the Field_Size in its cond.txt: most fields are 2.0 um, but some
runs were imaged at 2.0-2.05 um and some at 2.7 um.

Writes OUT/work/sites.csv (every image's site) and OUT/work/pairs.csv.
"""

import csv
import re
from collections import defaultdict

import config

SITE_COLS = ["kind", "image", "chip", "cx", "cy", "grid_col", "grid_row", "nm_per_px"]
PAIR_COLS = ["structure", "wafer", "chip", "grid_col", "grid_row", "pre_image", "post_image",
             "pre_nm_per_px", "post_nm_per_px",
             "hitachi_pre_width", "hitachi_pre_gap", "hitachi_post_width", "hitachi_post_gap"]


def read_cond(path) -> dict | None:
    text = path.read_text(errors="replace")
    chip = re.search(r"Chip_number\s+(\S+)", text)
    xy = re.search(r"Chip_coordinate\s+(-?\d+) um, (-?\d+) um", text)
    field = re.search(r"Field_Size\s+([\d.]+)", text)
    if not (chip and xy and field):
        return None
    return {"chip": chip.group(1), "cx": int(xy.group(1)), "cy": int(xy.group(2)),
            "nm_per_px": float(field.group(1)) * 1000 / config.PX}


def index_sites() -> list[dict]:
    """Every -02MS.tif of both runs with its chip, chip coordinate (um), grid cell and scale."""
    sites = []
    for kind, folder in config.IMAGES.items():
        run = []
        for cond in sorted(folder.glob("*-02MS.tif_cnd/cond.txt")):
            name = cond.parent.name[: -len(".tif_cnd")]
            c = read_cond(cond)
            if c is None or not config.image(kind, name).exists():
                continue
            if c["nm_per_px"] > 10:  # a few stray overview images (13.5 um field): not a measurement
                continue
            run.append({"kind": kind, "image": name, **c})
        x0, y0 = min(s["cx"] for s in run), min(s["cy"] for s in run)
        for s in run:
            s["grid_col"] = round((s["cx"] - x0) / config.CELL_PITCH_UM) + 1
            s["grid_row"] = round((s["cy"] - y0) / config.CELL_PITCH_UM) + 1
        sites += run
    with open(config.out("work/sites.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SITE_COLS)
        w.writeheader()
        w.writerows(sites)
    return [{k: str(v) for k, v in s.items()} for s in sites]


def read_sites() -> list[dict]:
    return list(csv.DictReader(open(config.OUT / "work/sites.csv")))


def read_msr(path) -> dict[tuple[str, int, int], dict]:
    """(chip, cx um, cy um) -> Hitachi's {"width", "gap"} at that site.

    A site's results share its chip coordinate (nm in the .msr). Width is the first "Width" result whose object
    is a Line (its Mean', nm); Gap is the "Gap" result, whose header's last field is the value in 0.1 nm
    (1883.0 -> 188.3 nm in Results.xlsx; "*" where Hitachi could not measure). Other results (Space, Pitch)
    are left out.
    """
    out: dict[tuple[str, int, int], dict] = {}
    if path is None:
        return out
    text = path.read_text(errors="replace")
    for b in re.split(r"\n\s*\$result ", text)[1:]:
        head = b.split("\n", 1)[0].split()
        try:
            cx, cy = (round(int(v) / 1000) for v in head[4].split(","))
        except (IndexError, ValueError):
            continue
        site = out.setdefault((head[3], cx, cy), {"width": "", "gap": ""})
        kind = re.search(r"Measurement\s*:\s*(\w+)", b)
        obj = re.search(r"Object\s*:\s*(\S*)", b)
        kind, obj = (kind.group(1) if kind else ""), (obj.group(1) if obj else "")
        if kind == "Width" and obj == "Line" and site["width"] == "":
            mean = re.search(r":\s*Mean'\s*:\s*([\d.]+) nm", b)
            site["width"] = float(mean.group(1)) if mean else ""
        elif kind == "Gap" and site["gap"] == "":
            site["gap"] = "" if head[-1] == "*" else float(head[-1]) / 10
    return out


def hitachi_at(msr: dict, chip: str, cx: int, cy: int) -> dict:
    """Hitachi's values at a site, allowing the 1-2 um by which runs place the same site apart."""
    for dx in (0, -1, 1, -2, 2):
        for dy in (0, -1, 1, -2, 2):
            if (chip, cx + dx, cy + dy) in msr:
                return msr[(chip, cx + dx, cy + dy)]
    return {"width": "", "gap": ""}


def main() -> None:
    sites = index_sites()
    post_at = defaultdict(list)
    for s in sites:
        if s["kind"] == "post":
            post_at[(s["chip"], s["grid_col"], s["grid_row"])].append(s)
    msr = {k: read_msr(config.MSR[k]) for k in ("pre", "post")}

    rows = []
    for s in sorted((s for s in sites if s["kind"] == "pre"),
                    key=lambda s: (s["chip"], int(s["grid_row"]), int(s["grid_col"]))):
        match = post_at.get((s["chip"], s["grid_col"], s["grid_row"]), [])
        p = match[0] if len(match) == 1 else None
        h_pre = hitachi_at(msr["pre"], s["chip"], int(s["cx"]), int(s["cy"]))
        h_post = hitachi_at(msr["post"], p["chip"], int(p["cx"]), int(p["cy"])) if p else {"width": "", "gap": ""}
        rows.append({"structure": config.STRUCTURE, "wafer": config.WAFER, "chip": s["chip"],
                     "grid_col": int(s["grid_col"]), "grid_row": int(s["grid_row"]),
                     "pre_image": s["image"], "post_image": p["image"] if p else "",
                     "pre_nm_per_px": s["nm_per_px"], "post_nm_per_px": p["nm_per_px"] if p else "",
                     "hitachi_pre_width": h_pre["width"], "hitachi_pre_gap": h_pre["gap"],
                     "hitachi_post_width": h_post["width"], "hitachi_post_gap": h_post["gap"]})
    with open(config.out("work/pairs.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=PAIR_COLS)
        wr.writeheader()
        wr.writerows(rows)
    n = lambda k: sum(r[k] != "" for r in rows)  # noqa: E731
    print(f"pairs {config.STRUCTURE} W{config.WAFER}: images pre {sum(s['kind'] == 'pre' for s in sites)}, "
          f"post {sum(s['kind'] == 'post' for s in sites)}; {n('post_image')}/{len(rows)} paired; Hitachi "
          f"pre W/G {n('hitachi_pre_width')}/{n('hitachi_pre_gap')}, post W/G {n('hitachi_post_width')}/{n('hitachi_post_gap')}")


def read_pairs() -> list[dict]:
    return list(csv.DictReader(open(config.OUT / "work/pairs.csv")))
