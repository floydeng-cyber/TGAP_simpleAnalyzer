"""Hitachi CD-SEM's own measurement recipe and value for every measurement image, read from text files only.

Each measurement image <name>-01MS.jpg has a folder <name>-01MS.jpg_cnd/ with AMP (the recipe the CD-SEM ran:
edge-detection method, thresholds, smoothing, sum lines, what was measured) and cond.txt (chip, chip coordinate,
field, measurement cursor, error comment, score, and in !Cursor_inf the value Hitachi measured, e.g. "306.72 nm";
an empty string means no value). Some images also have a -02MS.tif, the raw image etchAnalyzer segments.

What was measured (width or gap) is read from AMP, not from the file name: measurement 0 (meas_kind 1) is a
width, measurement 4 (meas_kind 13, in ETE pre-etch also 14) a gap (the odd/even rule of TGAP's M numbers does not hold everywhere).

A site is (chip, grid_col, grid_row) as in pairs.py: the grid cell comes from the chip coordinate, counted from
the run's smallest coordinate (of its -02MS.tif sites, as pairs.py does; of all its images if it has none), so a
width image and a gap image of the same site get the same cell and match the rows of metrics_all.csv.

Writes ROOT_OUT/.work/hitachi/hitachi_recipe.csv (one row per measurement JPG).
"""

import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves the script's folder off sys.path

import config  # noqa: E402

AMP_KEYS = ["method", "l_threshold", "r_threshold", "l_direction", "r_direction", "l_edge_no", "r_edge_no",
            "l_base_line", "l_base_area", "r_base_line", "r_base_area", "smoothing", "differential", "sum_lines",
            "sum_lines2", "sum_lines_point", "meas_point", "search_area", "design_rule", "object", "measurement",
            "meas_kind", "output_data", "inverse", "method2", "xy_direction", "cursor_type", "gap_shape1",
            "gap_shape2"]
COLS = (["structure", "wafer", "kind", "image", "has_tif", "chip", "grid_col", "grid_row", "quantity", "value_nm",
         "error", "score", "cursor_x", "cursor_y", "cursor_inf", "field_um"] + AMP_KEYS)
QUANTITY = {"0": "width", "4": "gap"}  # AMP measurement -> what was measured (meas_kind 1 / 13, or 14 for some gaps)


def read_amp(path) -> dict[str, str]:
    out = {}
    for line in path.read_text(errors="replace").splitlines():
        m = re.match(r"(\w+)\s*:\s*(.*?)\s*$", line)
        if m and not m[1].endswith("_dif"):
            out[m[1]] = m[2]
    return out


def read_cnd(path) -> dict:
    """The fields of one cond.txt this step uses ("" where absent)."""
    text = path.read_text(errors="replace")

    def get(pattern):
        m = re.search(pattern, text, re.M)
        return m.group(1) if m else ""

    xy = re.search(r"Chip_coordinate\s+(-?\d+) um, (-?\d+) um", text)
    cur = re.search(r"Measurment_cursor\s+(\d+) pixel, (\d+) pixel", text)
    inf = get(r"^!Cursor_inf\s+(.*?)\s*$")
    val = re.search(r'"(-?[\d.]+) nm"', inf)
    return {"chip": get(r"Chip_number\s+(\S+)"), "cx": int(xy[1]) if xy else None, "cy": int(xy[2]) if xy else None,
            "field_um": get(r"Field_Size\s+([\d.]+)"), "cursor_x": cur[1] if cur else "", "cursor_y": cur[2] if cur else "",
            "error": get(r'^Comment1\s+"(.*)"\s*$'), "score": get(r"^Score\s+(\d+)"), "cursor_inf": inf,
            "value_nm": val[1] if val else ""}


def run_rows(structure: str, wafer: int, kind: str, folder) -> list[dict]:
    rows = []
    for cnd in sorted(folder.glob("*-01MS.jpg_cnd")):
        name = cnd.name[: -len(".jpg_cnd")]
        if not (cnd / "cond.txt").exists():
            continue
        r = {"structure": structure, "wafer": wafer, "kind": kind, "image": name,
             "has_tif": int((folder / f"{name[:-len('01MS')]}02MS.tif").exists()), **read_cnd(cnd / "cond.txt")}
        amp = read_amp(cnd / "AMP") if (cnd / "AMP").exists() else {}
        r.update({k: amp.get(k, "") for k in AMP_KEYS})
        r["quantity"] = QUANTITY.get(amp.get("measurement"), "")
        rows.append(r)
    # grid cells: counted from the smallest coordinate, as pairs.index_sites does (its -02MS.tif sites)
    ok = [r for r in rows if r["cx"] is not None and float(r["field_um"] or 0) * 1000 / config.PX <= 10]
    ref = [r for r in ok if r["has_tif"]] or ok
    if ref:
        x0, y0 = min(r["cx"] for r in ref), min(r["cy"] for r in ref)
        for r in ok:
            r["grid_col"] = round((r["cx"] - x0) / config.CELL_PITCH_UM) + 1
            r["grid_row"] = round((r["cy"] - y0) / config.CELL_PITCH_UM) + 1
    return rows


def main() -> None:
    runs = config.find_runs()
    rows = []
    for (structure, wafer), folders in runs.items():
        for kind in ("pre", "post"):
            rows += run_rows(structure, wafer, kind, folders[kind])
        print(f"hitachi_recipe {structure} W{wafer}: {len(rows)} rows so far")
    with open(config.hitachi_work("hitachi_recipe.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"hitachi_recipe: {len(rows)} rows, {sum(r['value_nm'] != '' for r in rows)} with a value")


if __name__ == "__main__":
    main()
