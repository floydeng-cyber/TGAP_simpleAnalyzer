"""Export annotated contact sheets for confirmed and suspected segmentation/measurement errors.

Reads ROOT_OUT/results/metrics_all.csv and the saved pre/post images and U-Net masks, then writes:
  ROOT_OUT/results/error_review/error_sites.csv
  ROOT_OUT/results/error_review/confirmed_<STRUCTURE>_p<n>.png
  ROOT_OUT/results/error_review/suspected_<STRUCTURE>_p<n>.png

Each tile shows: Pre-etch SEM + green mask contour | Post-etch SEM + magenta mask contour,
with wafer, chip, cell, error reason, and measured vs Hitachi values (nm) in the header.

Usage:
  etchAnalyzer/.venv/bin/python -I etchAnalyzer/src/audit_errors.py          # default (caps repetitive FOV-cut reasons)
  etchAnalyzer/.venv/bin/python -I etchAnalyzer/src/audit_errors.py --all    # render every single confirmed site
"""

import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves script dir off sys.path

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import tifffile  # noqa: E402

import config  # noqa: E402
from measure import HAS_GAP, line_width  # noqa: E402

GREEN = (0, 220, 0)
MAGENTA = (230, 0, 230)
TILE_SZ = 240
HEADER_H = 40
NCOLS = 3
PER_PAGE = 18  # 3 x 6 grid: crisp and easy to scan

# Systematic high-volume reasons capped per wafer by default so sheets stay browsable
CAP_REASONS = {
    ("TCL", "post:no outer line"): 2,  # 2 per wafer (18 total across W1-W9)
    ("UL", "pre:missing trace"): 2,    # 2 per wafer (18 total across W1-W9)
}


def fnum(x) -> float | None:
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def fmt1(v: float | None) -> str:
    return "-" if v is None else f"{v:.0f}"


def classify(rows: list[dict]) -> list[dict]:
    """Tag confirmed failures and suspected errors (Hitachi discrepancy or within-wafer cell outlier)."""
    # Compute within-wafer cell medians for ΔWidth and ΔGap
    grp_dw, grp_dg = defaultdict(list), defaultdict(list)
    for r in rows:
        if r["pre_ok"] != "True" or r["post_ok"] != "True":
            continue
        k = (r["structure"], r["wafer"], r["grid_col"], r["grid_row"])
        dw, dg = fnum(r["d_width"]), fnum(r["d_gap"])
        if dw is not None and line_width(r["structure"], r["pre_merged"]) and line_width(r["structure"], r["post_merged"]):
            grp_dw[k].append(dw)
        if HAS_GAP[r["structure"]] and dg is not None and r["pre_connected"] == "False" and r["post_connected"] == "False":
            grp_dg[k].append(dg)
    med_dw = {k: statistics.median(v) for k, v in grp_dw.items() if len(v) >= 3}
    med_dg = {k: statistics.median(v) for k, v in grp_dg.items() if len(v) >= 3}

    flagged = []
    for r in rows:
        s = r["structure"]
        k = (s, r["wafer"], r["grid_col"], r["grid_row"])
        # 1. Confirmed failures
        creasons = []
        if r["pre_ok"] != "True":
            creasons.append(f"pre:{r['pre_why'] or 'fail'}")
        if r["post_ok"] != "True":
            creasons.append(f"post:{r['post_why'] or 'fail'}")
        if creasons:
            flagged.append({**r, "category": "confirmed", "reason": "; ".join(creasons), "severity": 9999.0})
            continue

        # 2. Suspected errors (measurable both times, but large discrepancy or outlier)
        sreasons = []
        sev = 0.0
        for kind, key, thr in (("pre", "width", 30.0), ("pre", "gap", 50.0),
                               ("post", "width", 30.0), ("post", "gap", 40.0)):
            if key == "gap" and (not HAS_GAP[s] or r[f"{kind}_connected"] != "False"):
                continue
            if key == "width" and not line_width(s, r[f"{kind}_merged"]):
                continue
            a, b = fnum(r[f"{kind}_{key}"]), fnum(r[f"hitachi_{kind}_{key}"])
            if a is not None and b is not None and b > 0 and abs(a - b) > thr:
                sreasons.append(f"hit_{kind}_{key[0].upper()}{a - b:+.0f}")
                sev = max(sev, abs(a - b))

        dw, dg = fnum(r["d_width"]), fnum(r["d_gap"])
        if dw is not None and k in med_dw and line_width(s, r["pre_merged"]) and line_width(s, r["post_merged"]):
            if abs(dw - med_dw[k]) > 45.0:
                sreasons.append(f"cell_dW{dw - med_dw[k]:+.0f}")
                sev = max(sev, abs(dw - med_dw[k]))
        if HAS_GAP[s] and dg is not None and k in med_dg and r["pre_connected"] == "False" and r["post_connected"] == "False":
            if abs(dg - med_dg[k]) > 60.0:
                sreasons.append(f"cell_dG{dg - med_dg[k]:+.0f}")
                sev = max(sev, abs(dg - med_dg[k]))

        if sreasons:
            flagged.append({**r, "category": "suspected", "reason": "; ".join(sreasons), "severity": sev})
    return flagged


def draw_contour(img: np.ndarray, mask: np.ndarray | None, color: tuple[int, int, int]) -> np.ndarray:
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else img.copy()
    if mask is not None:
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, cnts, -1, color, 2)
    return cv2.resize(rgb, (TILE_SZ, TILE_SZ), interpolation=cv2.INTER_AREA)


def make_tile(r: dict, runs: dict) -> np.ndarray:
    s, w = r["structure"], int(r["wafer"])
    config.set_run(s, w, runs)
    panels = []
    for kind, color, tag in (("pre", GREEN, "PRE"), ("post", MAGENTA, "POST")):
        name = r[f"{kind}_image"]
        img_p = config.image(kind, name)
        msk_p = config.OUT / "work/masks" / kind / f"{name}.png"
        if name and img_p.exists():
            img = tifffile.imread(img_p)
            mask = (cv2.imread(str(msk_p), cv2.IMREAD_GRAYSCALE) > 127) if msk_p.exists() else None
            pan = draw_contour(img, mask, color)
        else:
            pan = np.full((TILE_SZ, TILE_SZ, 3), 235, dtype=np.uint8)
        cv2.putText(pan, tag, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        panels.append(pan)
    body = np.hstack(panels)
    tile = cv2.copyMakeBorder(body, HEADER_H, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    line1 = f"W{w} ({r['chip']}) c{r['grid_col']}r{r['grid_row']} | {r['reason']}"
    pw, pow_, hw, hpo = fnum(r["pre_width"]), fnum(r["post_width"]), fnum(r["hitachi_pre_width"]), fnum(r["hitachi_post_width"])
    pg, pog, hg, hgo = fnum(r["pre_gap"]), fnum(r["post_gap"]), fnum(r["hitachi_pre_gap"]), fnum(r["hitachi_post_gap"])
    wtxt = f"W:{fmt1(pw)}->{fmt1(pow_)} (H:{fmt1(hw)}/{fmt1(hpo)})"
    gtxt = f"  G:{fmt1(pg)}->{fmt1(pog)} (H:{fmt1(hg)}/{fmt1(hgo)})" if HAS_GAP[s] else ""
    line2 = wtxt + gtxt
    c1 = (170, 20, 20) if r["category"] == "confirmed" else (20, 70, 150)
    cv2.putText(tile, line1[:62], (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, c1, 1, cv2.LINE_AA)
    cv2.putText(tile, line2[:68], (6, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (40, 40, 40), 1, cv2.LINE_AA)
    return tile


def save_sheet(tiles: list[np.ndarray], path: Path) -> None:
    if not tiles:
        return
    blank = np.full_like(tiles[0], 255)
    pad = (-len(tiles)) % NCOLS
    tiles = tiles + [blank] * pad
    rows = [np.hstack(tiles[i:i + NCOLS]) for i in range(0, len(tiles), NCOLS)]
    sheet = np.vstack(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="render every confirmed site without capping systematic FOV cuts")
    args = ap.parse_args()

    out_dir = config.ROOT_OUT / "results" / "error_review"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()

    runs = config.find_runs()
    rows = list(csv.DictReader(open(config.ROOT_OUT / "results" / "metrics_all.csv")))
    flagged = classify(rows)

    by_group: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in flagged:
        by_group[(r["category"], r["structure"])].append(r)

    csv_rows = []
    sheet_count = 0
    for cat in ("confirmed", "suspected"):
        for s in config.STRUCTURES:
            items = by_group.get((cat, s), [])
            if not items:
                continue
            if cat == "suspected":
                items.sort(key=lambda r: -r["severity"])
                to_render = items
            else:
                items.sort(key=lambda r: (r["reason"], int(r["wafer"]), r["chip"], int(r["grid_col"]), int(r["grid_row"])))
                if args.all:
                    to_render = items
                else:
                    seen_cap: dict[tuple[str, str], int] = defaultdict(int)
                    to_render = []
                    for r in items:
                        cap = CAP_REASONS.get((s, r["reason"]))
                        if cap is not None:
                            key = (r["reason"], r["wafer"])
                            if seen_cap[key] >= cap:
                                continue
                            seen_cap[key] += 1
                        to_render.append(r)

            rendered_map = {}
            for p_idx in range(0, len(to_render), PER_PAGE):
                chunk = to_render[p_idx:p_idx + PER_PAGE]
                page = p_idx // PER_PAGE + 1
                fname = f"{cat}_{s}_p{page}.png"
                tiles = [make_tile(r, runs) for r in chunk]
                save_sheet(tiles, out_dir / fname)
                sheet_count += 1
                for r in chunk:
                    rendered_map[(r["wafer"], r["chip"], r["grid_col"], r["grid_row"])] = fname

            for r in items:
                k = (r["wafer"], r["chip"], r["grid_col"], r["grid_row"])
                csv_rows.append({
                    "category": cat, "structure": s, "wafer": r["wafer"], "chip": r["chip"],
                    "grid_col": r["grid_col"], "grid_row": r["grid_row"], "reason": r["reason"],
                    "pre_width": r["pre_width"], "post_width": r["post_width"], "d_width": r["d_width"],
                    "pre_gap": r["pre_gap"], "post_gap": r["post_gap"], "d_gap": r["d_gap"],
                    "hitachi_pre_width": r["hitachi_pre_width"], "hitachi_post_width": r["hitachi_post_width"],
                    "hitachi_pre_gap": r["hitachi_pre_gap"], "hitachi_post_gap": r["hitachi_post_gap"],
                    "sheet": rendered_map.get(k, "(capped - use --all)"),
                })
            print(f"audit_errors: {cat:9s} {s:5s} total={len(items):4d}, rendered={len(to_render):4d}", flush=True)

    with open(out_dir / "error_sites.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        wr.writeheader()
        wr.writerows(csv_rows)
    print(f"audit_errors: wrote {sheet_count} sheets and {len(csv_rows)} rows to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
