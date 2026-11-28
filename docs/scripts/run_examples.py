"""Run the code examples of the documentation site (docs/examples/*.py) and fail if any of them fails.

Every example is a standalone script that the pages include. It runs as a subprocess from the repository root through a small bootstrap
that sets the non-interactive matplotlib backend and replaces plt.show with saving every open figure to docs/_generated/figures. An example
that shows figures runs twice, with the light and with the dark style of figure_style.py, and saves `<example>.png` and
`<example>-dark.png` (further figures of the same example as `<example>-2.png` and so on). What the first run prints goes to
docs/_generated/output/<example>.txt, which the pages include as its output, so run this before building the site. Usage, from the
repository root:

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

SCRIPTS = Path(__file__).resolve().parent
DOCS = SCRIPTS.parent
EXAMPLES = DOCS / "examples"
FIGURES = DOCS / "_generated" / "figures"
OUTPUT = DOCS / "_generated" / "output"
REPOSITORY = DOCS.parent

# Runs an example as __main__ in the light or the dark style, with a plt.show that saves the open figures instead of showing them
BOOTSTRAP = """
import runpy, sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

example, theme_name, scripts, figures = sys.argv[1:5]
sys.path[0] = scripts
import figure_style

sys.path[0] = str(Path(example).parent)  # as when the example runs as a script

theme = figure_style.THEMES[theme_name]
figure_style.style(theme)
shown = 0


def show(*args, **kwargs):
    global shown
    for number in plt.get_fignums():
        shown += 1
        name = Path(example).stem + ("" if shown == 1 else f"-{shown}")
        figure_style.save(plt.figure(number), Path(figures), name, theme)


plt.show = show
sys.argv = [example]
runpy.run_path(example, run_name="__main__")
"""


def run(example: Path, theme: str, timeout: float) -> tuple[bool, float, str, str]:
    """Run one example in a theme; returns whether it succeeded, its duration in seconds, what it printed (stdout) and its errors (stderr)."""
    environment = os.environ | {"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    start = time.perf_counter()
    try:
        result = subprocess.run(  # noqa: S603 (the scripts of this repository)
            [sys.executable, "-c", BOOTSTRAP, str(example), theme, str(SCRIPTS), str(FIGURES)],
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
        ok, duration, output, errors = run(example, "light", args.timeout)
        (OUTPUT / f"{example.stem}.txt").write_text(output, encoding="utf-8")
        if ok and "plt.show()" in example.read_text(encoding="utf-8"):
            ok, dark_duration, _, errors = run(example, "dark", args.timeout)  # the same figures in the dark style; the output is the same
            duration += dark_duration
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
