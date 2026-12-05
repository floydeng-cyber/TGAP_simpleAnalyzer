"""etchAnalyzer: pre- vs post-etch SEM comparison of every structure on every wafer.

Usage (from the folder holding etchAnalyzer, or anywhere):
  etchAnalyzer/.venv/bin/python -I etchAnalyzer/src/run.py                     # every step whose output is missing
  etchAnalyzer/.venv/bin/python -I etchAnalyzer/src/run.py analyze collect     # just these steps
  ... run.py analyze -s TGAP ETE -w 1 2                                        # these runs only
  ... run.py --force                                                           # every step, again
  ... run.py -o DIR                                                            # write under DIR instead

A run is one structure on one wafer. Steps, in order:
  pairs      per run   index the images, pair pre- with post-etch sites, attach Hitachi's values
  labels     all runs  labels for the U-Net, from several segmentations checked against Hitachi
  train      all runs  the U-Net (about 70 minutes on the CPU; skipped while ROOT_OUT/model/unet.pt exists)
  analyze    per run   U-Net masks and critical dimensions of every pair (about 1 minute a run on MPS)
  postmap    per run   every post-etch image measured, on all its chips (17 per wafer, not just the 5 paired)
  collect    all runs  one table of every site and a summary per run
  wafermap   all runs  the change through etch per chip on every wafer, one figure per structure
Optional steps (not run by default): hitachimap, overview, summarize, spatial, trends, compare_hitachi.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves the script's folder off sys.path

import config  # noqa: E402

STEPS = {  # step: (module, per run?, output that marks it done: under OUT for a per-run step, else ROOT_OUT)
    "pairs": ("pairs", True, "work/pairs.csv"),
    "labels": ("labels", False, ".work/labels/labels_qc.csv"),
    "train": ("train", False, ".work/model/unet.pt"),
    "analyze": ("analyze", True, "metrics.csv"),
    "postmap": ("postmap", True, "post_all.csv"),
    "collect": ("collect", False, "metrics_all.csv"),
    "overview": ("overview", False, "figures/overview_agreement.png"),
    "wafermap": ("wafermap", False, "wafermap_by_chip.csv"),
    "wafers": ("wafers", False, "figures/wafer_W1.png"),
    "hitachimap": ("hitachimap", False, "hitachi_cd.csv"),
    "summarize": ("summarize", True, "summary_by_grid.csv"),
    "spatial": ("spatial", True, "figures/spatial_wafer.png"),
    "trends": ("trends", False, "figures/trend_pre_post_width.png"),
    "compare_hitachi": ("compare_hitachi", False, "figures/compare_hitachi_summary.png"),
}
SUMMARIES = {"collect", "wafermap"}  # all-run steps redone when a per-run step has rewritten a run
DEFAULT = ["pairs", "labels", "train", "analyze", "postmap", "collect", "wafermap"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="*", help=f"steps to run: {', '.join(STEPS)} (default: the missing ones of "
                                             f"{', '.join(DEFAULT)}, in order)")
    ap.add_argument("-s", "--structures", nargs="+", choices=config.STRUCTURES, help="structures (default: all)")
    ap.add_argument("-w", "--wafers", nargs="+", type=int, choices=config.WAFERS, help="wafers (default: all)")
    ap.add_argument("--force", action="store_true", help="run the steps even if their outputs exist")
    ap.add_argument("-o", "--out", type=Path, help=f"output folder (default: {config.ROOT_OUT})")
    args = ap.parse_args()
    if unknown := [s for s in args.steps if s not in STEPS]:
        ap.error(f"unknown step(s): {', '.join(unknown)}")
    if args.out:
        config.ROOT_OUT = args.out.resolve()
    config.FORCE = args.force
    print(f"output: {config.ROOT_OUT}")
    runs = {k: v for k, v in config.find_runs().items()
            if (not args.structures or k[0] in args.structures) and (not args.wafers or k[1] in args.wafers)}
    print(f"runs: {len(runs)} ({len({s for s, _ in runs})} structures, {len({w for _, w in runs})} wafers)")
    chosen = args.steps or DEFAULT
    fresh = set()  # runs a per-run step has just rewritten: their later steps, and every all-run step, run again
    for step in STEPS:
        if step not in chosen:
            continue
        module, per_run, done = STEPS[step]
        mod = __import__(module)
        t0 = time.time()
        if per_run:
            ran = 0
            for s, w in runs:
                config.set_run(s, w, runs)
                if not args.steps and not args.force and (config.OUT / done).exists() and (s, w) not in fresh:
                    continue
                mod.main()
                fresh.add((s, w))
                ran += 1
            print(f"{step}: {ran} runs, {time.time() - t0:.0f} s" if ran else f"{step}: done already ({done})")
        else:
            if not args.steps and not args.force and (config.ROOT_OUT / done).exists() \
                    and not (fresh and step in SUMMARIES):
                print(f"{step}: done already ({done})")
                continue
            mod.main()
            print(f"{step}: {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
