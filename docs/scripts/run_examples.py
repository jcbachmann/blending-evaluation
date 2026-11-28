"""Run the code examples of the documentation site (docs/examples/*.py) and fail if any of them fails.

Every example is a standalone script that the pages include. It runs as a subprocess from the repository root with the non-interactive
matplotlib backend (MPLBACKEND=Agg) and the environment variable DOCS_FIGURES_DIR pointing to docs/_generated/figures, where examples save
the figures the pages show. What an example prints goes to docs/_generated/output/<example>.txt, which the pages include as its output, so
run this before building the site. Usage, from the repository root:

    uv run python docs/scripts/run_examples.py            # all examples
    uv run python docs/scripts/run_examples.py chevron    # only the examples whose file name contains one of the arguments

Exits with 1 if an example fails or takes longer than the timeout, 2 if no example matches.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]
EXAMPLES = DOCS / "examples"
FIGURES = DOCS / "_generated" / "figures"
OUTPUT = DOCS / "_generated" / "output"
REPOSITORY = DOCS.parent


def run(example: Path, timeout: float) -> tuple[bool, float, str, str]:
    """Run one example; returns whether it succeeded, its duration in seconds, what it printed (stdout) and its errors (stderr)."""
    environment = os.environ | {"MPLBACKEND": "Agg", "DOCS_FIGURES_DIR": str(FIGURES), "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    start = time.perf_counter()
    try:
        result = subprocess.run(  # noqa: S603 (the scripts of this repository)
            [sys.executable, str(example)],
            cwd=REPOSITORY,
            env=environment,
            capture_output=True,
            encoding="utf-8",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        output = (error.stdout or b"").decode("utf-8", "replace") if isinstance(error.stdout, bytes) else (error.stdout or "")
        return False, time.perf_counter() - start, output, f"timed out after {timeout:.0f} s"
    return result.returncode == 0, time.perf_counter() - start, result.stdout, result.stderr


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("names", nargs="*", help="run only the examples whose file name contains one of these")
    parser.add_argument("--timeout", type=float, default=300.0, help="seconds per example before it counts as failed (default: 300)")
    parser.add_argument("--quiet", action="store_true", help="print the output of failed examples only")
    args = parser.parse_args()

    examples = sorted(p for p in EXAMPLES.glob("*.py") if not args.names or any(name in p.name for name in args.names))
    if not examples:
        print(f"no examples in {EXAMPLES} match {args.names}", file=sys.stderr)
        return 2
    FIGURES.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    failed = []
    for example in examples:
        ok, duration, output, errors = run(example, args.timeout)
        (OUTPUT / f"{example.stem}.txt").write_text(output, encoding="utf-8")
        print(f"{'ok    ' if ok else 'FAILED'} {example.relative_to(REPOSITORY)} ({duration:.1f} s)", flush=True)
        shown = output + errors if not ok or not args.quiet else ""
        if shown.strip():
            print("    " + shown.rstrip().replace("\n", "\n    "), flush=True)
        if not ok:
            failed.append(example.name)

    print(f"\n{len(examples) - len(failed)} of {len(examples)} examples passed" + (f", failed: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
