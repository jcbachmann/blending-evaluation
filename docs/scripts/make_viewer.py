"""Run the simulator comparison and put the 3D viewer with its data into docs/_generated/extra/viewer, which the site serves at viewer/.

Runs every pattern, resolution and method of bmh_apps.simulator_comparison (see its README) into a fresh output directory and copies the
viewer page (index.html) and its findings (notes.json) next to the data, so that the viewer loads everything from paths relative to the
page. The detailed simulation runs every pattern with 1 m particles and the cone with 0.5 m particles (SITE_DETAILED_RUNS): the chevrons
with 0.5 m particles of the full comparison take 18 to 24 minutes each on 2 threads, longer than the site build may take. Usage, from the
repository root:

    uv run python docs/scripts/make_viewer.py --jobs 4                                    # everything on 4 cores
    uv run python docs/scripts/make_viewer.py --methods mathematical smooth cone formula  # quick, e.g. while writing the pages

Exits with 1 if any run fails or times out.
"""

import argparse
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path

from bmh_apps.simulator_comparison import run_comparison
from bmh_apps.simulator_comparison.scenarios import METHODS

DOCS = Path(__file__).resolve().parents[1]
OUT = DOCS / "_generated" / "extra" / "viewer"
VIEWER = Path(run_comparison.__file__).parent / "viewer"
SITE_DETAILED_RUNS = tuple((pattern, resolution) for pattern, resolution in run_comparison.DETAILED_RUNS if resolution == "mid" or pattern == "cone")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="cores to use: parallel runs, a detailed run takes two (default: all cores)")
    parser.add_argument("--timeout", type=float, default=1800.0, help="seconds after which a run is killed and counts as failed (default: 1800)")
    parser.add_argument("--methods", choices=list(METHODS), nargs="+", default=list(METHODS), help="methods to run (default: all)")
    parser.add_argument("--out", type=Path, default=OUT, help=f"output directory, emptied first (default: {OUT.relative_to(DOCS.parent)})")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    shutil.rmtree(args.out, ignore_errors=True)
    args.out.mkdir(parents=True)
    start = time.perf_counter()
    run_comparison.run_all(args.out, args.jobs, args.timeout, args.methods, SITE_DETAILED_RUNS)
    for name in ("index.html", "notes.json"):
        shutil.copy2(VIEWER / name, args.out / name)

    with open(args.out / "index.json") as file:
        index = json.load(file)
    expected = {"/".join(task) for task in run_comparison.tasks(args.methods, SITE_DETAILED_RUNS)}
    failed = sorted(key for key in expected if index["status"].get(key, {}).get("state") != "done")
    size = sum(f.stat().st_size for f in args.out.rglob("*") if f.is_file())
    print(f"{len(expected) - len(failed)} of {len(expected)} runs done in {time.perf_counter() - start:.0f} s, {size / 1e6:.0f} MB in {args.out}")
    if failed:
        print(f"failed or timed out: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
