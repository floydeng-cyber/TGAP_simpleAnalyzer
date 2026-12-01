"""Data extraction interface for etch analysis results.

Query critical dimensions by structure, wafer, chip position, and cell coordinates.

Usage:
    from extract import get_cd
    
    # Single measurement: TGAP, wafer 1, chip (0,0), cell row 4 col 4
    result = get_cd("TGAP", wafer=1, chip="0,0", row=4, col=4)
    # Returns: {"pre_width": 257.7, "post_width": 495.8, "d_width": 238.2,
    #           "pre_gap": 370.9, "post_gap": 265.5, "d_gap": -105.4, ...}
    
    # All cells of one chip
    results = get_cd("TGAP", wafer=1, chip="0,0")
    
    # All chips of one wafer  
    results = get_cd("TGAP", wafer=1)
    
    # Specific number of results
    results = get_cd("TGAP", wafer=1, limit=10)

Command line:
    python extract.py TGAP 1                      # all TGAP W1 data
    python extract.py TGAP 1 --chip "0,0"         # one chip
    python extract.py TGAP 1 --chip "0,0" --row 4 --col 4  # one cell
    python extract.py TGAP 1 --limit 5            # first 5 rows
    python extract.py TGAP 1 --fields d_width d_gap  # only these fields
"""

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves the script's folder off sys.path
from measure import line_width  # noqa: E402

# Default data path (relative to this file's grandparent)
DEFAULT_BASE = Path(__file__).resolve().parent.parent.parent / "analysisOutput" / "etch"


def _load_run(base: Path, structure: str, wafer: int) -> list[dict]:
    """Load metrics.csv for one structure/wafer."""
    csv_path = base / ".work" / structure.upper() / f"W{wafer}" / "metrics.csv"
    if not csv_path.exists():
        return []
    rows = []
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            # Normalize types
            for k in ["wafer", "grid_col", "grid_row"]:
                if k in r and r[k]:
                    try:
                        r[k] = int(r[k])
                    except ValueError:
                        pass
            for k in ["pre_width", "post_width", "d_width", "pre_gap", "post_gap", "d_gap",
                      "pre_nm_per_px", "post_nm_per_px",
                      "hitachi_pre_width", "hitachi_pre_gap", "hitachi_post_width", "hitachi_post_gap"]:
                if k in r and r[k]:
                    try:
                        r[k] = float(r[k])
                    except ValueError:
                        r[k] = None
                elif k in r:
                    r[k] = None
            rows.append(r)
    return rows


def get_cd(structure: str, wafer: int = None, chip: str = None, 
           row: int = None, col: int = None, 
           limit: int = None, ok_only: bool = False,
           base: str | Path = None) -> dict | list[dict]:
    """Get critical dimension measurements.
    
    Args:
        structure: Structure type (TGAP, DTGAP, TTGAP, UL, ETE, TETE, FLG, TCL)
        wafer: Wafer number 1-9 (None for all wafers)
        chip: Chip ID like "0,0", "-4,0" (None for all chips)
        row: Grid row 1-6 (None for all rows)
        col: Grid column 1-6 (None for all columns)
        limit: Max number of results (None for all)
        ok_only: Only return successfully measured sites
        base: Path to analysisOutput/etch (default: auto-detect)
        
    Returns:
        Single dict if row+col+chip+wafer all specified, else list of dicts.
        Each dict contains: structure, wafer, chip, grid_row, grid_col,
        pre_width, post_width, d_width, pre_gap, post_gap, d_gap, etc.
    """
    base = Path(base) if base else DEFAULT_BASE
    structure = structure.upper()
    
    # Determine which wafers to load
    if wafer is not None:
        wafers = [wafer]
    else:
        wafers = list(range(1, 10))
    
    # Load data
    rows = []
    for w in wafers:
        rows.extend(_load_run(base, structure, w))
    
    if not rows:
        return [] if (wafer is None or chip is None or row is None or col is None) else None
    
    # Filter
    if chip is not None:
        rows = [r for r in rows if r.get("chip") == chip]
    if row is not None:
        rows = [r for r in rows if r.get("grid_row") == row]
    if col is not None:
        rows = [r for r in rows if r.get("grid_col") == col]
    if ok_only:
        rows = [r for r in rows if r.get("pre_ok") == "True" and r.get("post_ok") == "True"]
    
    # Limit
    if limit is not None:
        rows = rows[:limit]
    
    # Return single dict if fully specified
    if wafer is not None and chip is not None and row is not None and col is not None:
        return rows[0] if rows else None
    
    return rows


def get_width(structure: str, wafer: int, chip: str = None, row: int = None, col: int = None,
              stage: str = "post", base: str | Path = None) -> float | list[float]:
    """Get width measurement(s).
    
    Args:
        structure, wafer, chip, row, col: See get_cd
        stage: "pre", "post", or "delta" (change)
        
    Returns:
        Single float if fully specified, else list of floats
    """
    key = {"pre": "pre_width", "post": "post_width", "delta": "d_width"}[stage]
    result = get_cd(structure, wafer, chip, row, col, ok_only=True, base=base)
    # a merged block's width is not a line's (ETE, TETE, TCL), as in the result tables (collect.width_ok)
    keep = lambda r: all(line_width(structure.upper(), r.get(f"{k}_merged"))  # noqa: E731
                         for k in ({"pre": ["pre"], "post": ["post"]}.get(stage, ["pre", "post"])))
    if isinstance(result, dict):
        return result.get(key) if keep(result) else None
    return [r.get(key) for r in result if r.get(key) is not None and keep(r)]


def get_gap(structure: str, wafer: int, chip: str = None, row: int = None, col: int = None,
            stage: str = "post", base: str | Path = None) -> float | list[float]:
    """Get gap measurement(s). See get_width for args."""
    key = {"pre": "pre_gap", "post": "post_gap", "delta": "d_gap"}[stage]
    result = get_cd(structure, wafer, chip, row, col, ok_only=True, base=base)
    # a Gap closed by a neck (connected, Gap 0) is left out, as in the result tables (collect.gap_ok)
    keep = lambda r: all(r.get(f"{k}_connected") == "False"  # noqa: E731
                         for k in ({"pre": ["pre"], "post": ["post"]}.get(stage, ["pre", "post"])))
    if isinstance(result, dict):
        return result.get(key) if keep(result) else None
    return [r.get(key) for r in result if r.get(key) is not None and keep(r)]


def main():
    parser = argparse.ArgumentParser(
        description="Extract critical dimension measurements",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python extract.py TGAP 1                        # all TGAP W1
  python extract.py TGAP 1 --chip "0,0"           # center chip
  python extract.py TGAP 1 --chip "0,0" -r 4 -c 4 # one cell
  python extract.py UL 3 --limit 10 --ok-only     # first 10 OK sites
  python extract.py TGAP 1 -f d_width d_gap       # only these fields
""")
    parser.add_argument("structure", help="Structure type (TGAP, UL, ETE, etc.)")
    parser.add_argument("wafer", type=int, nargs="?", help="Wafer number 1-9")
    parser.add_argument("--chip", "-C", help="Chip ID (e.g., '0,0', '-4,0')")
    parser.add_argument("--row", "-r", type=int, help="Grid row 1-6")
    parser.add_argument("--col", "-c", type=int, help="Grid column 1-6")
    parser.add_argument("--limit", "-n", type=int, help="Max number of results")
    parser.add_argument("--ok-only", action="store_true", help="Only successfully measured sites")
    parser.add_argument("--fields", "-f", nargs="+", help="Only output these fields")
    parser.add_argument("--base", help="Path to analysisOutput/etch")
    parser.add_argument("--json", "-j", action="store_true", help="Output as JSON")
    
    args = parser.parse_args()
    
    result = get_cd(
        args.structure, args.wafer, args.chip, args.row, args.col,
        args.limit, args.ok_only, args.base
    )
    
    if result is None:
        print("No data found", file=sys.stderr)
        sys.exit(1)
    
    # Normalize to list
    rows = [result] if isinstance(result, dict) else result
    if not rows:
        print("No data found", file=sys.stderr)
        sys.exit(1)
    
    # Filter fields
    if args.fields:
        # Always include identifiers
        keep = ["structure", "wafer", "chip", "grid_row", "grid_col"] + args.fields
        rows = [{k: r.get(k) for k in keep if k in r} for r in rows]
    
    # Output
    if args.json:
        import json
        print(json.dumps(rows if len(rows) > 1 else rows[0], indent=2, default=str))
    else:
        if rows:
            writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
