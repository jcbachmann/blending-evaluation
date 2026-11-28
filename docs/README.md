# Documentation site

The Markdown pages of the site published at https://jcbachmann.github.io/blending-evaluation/, built with Sphinx and MyST by
`.github/workflows/docs.yml`. To build it locally from the repository root:

```bash
uv sync --locked --all-extras --dev --group docs
uv run python docs/scripts/run_examples.py
uv run python docs/scripts/make_figures.py
uv run python docs/scripts/make_viewer.py
uv run sphinx-build -W --keep-going docs docs/_build/html
```

`run_examples.py` runs every example script of `docs/examples` (the pages include them, so they are tested), `make_figures.py` writes
the figures of the pages to `docs/_generated/figures`, `make_viewer.py` runs the simulator comparison and puts the 3D viewer with its data
into `docs/_generated/extra/viewer`, which the site serves at `viewer/`. Both directories are generated and git-ignored. The detailed
simulation takes most of the time (about 15 minutes on 4 cores for the viewer); while writing pages, `make_figures.py --no-detailed` and
`make_viewer.py --methods mathematical smooth cone formula fast hcp` leave it out, as the build of pull requests does. Open `docs/_build/html/index.html` through a local web server (`python -m http.server --directory docs/_build/html`), as the
viewer loads its data with requests that browsers block for `file://` pages.
