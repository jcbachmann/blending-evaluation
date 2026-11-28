# Contributing

## Development environment

The repository is a [uv](https://docs.astral.sh/uv/) workspace of the packages in `libraries/` and `apps/`. Python 3.12 or later and a
C++ compiler with CMake are needed, since `blending_simulator_lib` builds the Python bindings of the
[blending simulator](https://github.com/jcbachmann/blending-simulation).

```bash
uv sync --locked --all-extras --dev
```

This installs every package except `bmh_ml`, as continuous integration does; `uv sync --locked --all-packages --dev` adds `bmh_ml` with
TensorFlow (the tests that need TensorFlow are skipped without it).

## Checks

Continuous integration runs these for every pull request, the tests on Linux, Windows and macOS; run them before committing:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy libraries apps docs/scripts
uv run pytest
```

`uv run ruff check --fix .` and `uv run ruff format .` fix most findings. mypy checks every module; a `# type: ignore[<code>]` needs a
reason in a comment on the same line.

## Documentation

The site in `docs/` (Sphinx with MyST Markdown) is built and published on GitHub Pages by `.github/workflows/docs.yml`. Every code example
is a script in `docs/examples` that the build runs (formatted at 88 characters, the width of the site's code blocks, by
`docs/examples/ruff.toml`), and the figures and the data of the 3D viewer are generated, not committed;
[docs/README.md](docs/README.md) shows how to build the site locally. The repository publishes the site through GitHub Actions (Settings →
Pages → Source "GitHub Actions"): every push to `master` and every manual run of the workflow on `master` deploys the site it built.

## Commits and pull requests

* Keep `master` linear: rebase onto `master` instead of merging it into a branch.
* Write each commit message as one imperative line that says what the commit does, for example
  `Compare batch and single evaluations on the deterministic cone simulation`.
* Add or update tests with every change of behavior, and keep `uv.lock` in sync with the `pyproject.toml` files (`uv lock`).

## Releases

All packages share one version. A release commit sets it in every `pyproject.toml` and adds its section `## X (date)` with the changes
since the last release to [CHANGELOG.md](CHANGELOG.md) (`Bump versions to X`). Pushing the tag `vX` on it builds the wheels and source
distributions, publishes `bmh`, `bmh_jmetalpy_extensions` and `blending_simulator_lib` to PyPI and creates the GitHub release with that
section as its notes (`.github/workflows/release.yml`); without the section the workflow stops before publishing. The next commit sets the development version of the next patch release
(after `2026.2.1` comes `2026.2.2.dev0`).
