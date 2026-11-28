# Documentation site

The Markdown pages of the site published at https://jcbachmann.github.io/blending-evaluation/, built with Sphinx and MyST by
`.github/workflows/docs.yml`. To build it locally from the repository root:

```bash
uv sync --locked --all-extras --dev --group docs
uv run python docs/scripts/run_examples.py
uv run python docs/scripts/make_figures.py
uv run python docs/scripts/make_viewer.py
uv run sphinx-build -W docs docs/_build/html
```

`run_examples.py` runs every example script of `docs/examples` (the pages include them, so they are tested) and saves their figures,
`make_figures.py` writes the figures of the simulator pages to `docs/_generated/figures`, `make_viewer.py` runs the simulator comparison
and puts the 3D viewer with its data into `docs/_generated/extra/viewer`, which the site serves at `viewer/`. Both directories are
generated and git-ignored. The detailed simulation takes most of the time (about half an hour on 4 cores for the viewer); while writing
pages, `make_figures.py --no-detailed` and `make_viewer.py --no-detailed` leave it out, as the build of pull requests does. Open
`docs/_build/html/index.html` through a local web server (`python -m http.server --directory docs/_build/html`), as the viewer loads its
data with requests that browsers block for `file://` pages.

The workflow publishes the site with GitHub Actions, the source set under Settings → Pages → Source ("GitHub Actions"), on every push to
`master` and every manual run on `master`; pull requests only build it.
