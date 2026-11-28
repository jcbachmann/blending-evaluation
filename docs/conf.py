"""Sphinx configuration of the documentation site, built with `uv run sphinx-build docs docs/_build/html` (see docs/README.md)."""

from importlib import metadata
from pathlib import Path

project = "Blending Evaluation"
author = "Michael Cipold"
copyright = "2026, Michael Cipold"  # noqa: A001 (the name Sphinx expects)
try:
    release = metadata.version("bmh")
except metadata.PackageNotFoundError:
    release = "unknown"
version = release

extensions = [
    "myst_parser",
    "sphinx_copybutton",
    "sphinx.ext.mathjax",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "notfound.extension",
]
# `name` in docstrings refers to Python objects and links to them where they resolve
default_role = "py:obj"
autodoc_default_options = {"members": True, "show-inheritance": True}
autodoc_typehints = "description"
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "pandas": ("https://pandas.pydata.org/docs", None),
}
myst_enable_extensions = ["dollarmath", "colon_fence", "deflist", "attrs_inline"]
myst_heading_anchors = 3

exclude_patterns = ["_build", "_generated/extra", "scripts", "README.md"]

html_theme = "furo"
html_title = "Blending Evaluation"
# The canonical address of every page (<link rel="canonical">)
html_baseurl = "https://jcbachmann.github.io/blending-evaluation/"
# The 404 page of sphinx-notfound-page links its styles and the navigation absolutely, since GitHub Pages serves it at any missing path
notfound_urls_prefix = "/blending-evaluation/"
# Files copied to the root of the site as they are: the 3D comparison viewer and its data, written by docs/scripts/make_viewer.py (the
# docs workflow always runs it; a local build without it has no viewer)
html_extra_path = ["_generated/extra"] if (Path(__file__).parent / "_generated" / "extra").is_dir() else []
html_theme_options = {
    "source_repository": "https://github.com/jcbachmann/blending-evaluation/",
    "source_branch": "master",
    "source_directory": "docs/",
}
