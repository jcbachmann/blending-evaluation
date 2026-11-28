"""The light and the dark style of the figures of the documentation site, shared by make_figures.py and run_examples.py.

Every figure is saved twice, `<name>.png` with the light and `<name>-dark.png` with the dark theme, on a transparent background; the
pages show them with Furo's only-light and only-dark classes.
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler

# One color per simulator on every figure (categorical slots in fixed order), stepped for the light and the dark surface
THEMES = {
    "light": {
        "suffix": "",
        "ink": "#0b0b0b",
        "ink2": "#52514e",
        "muted": "#898781",
        "grid": "#e1e0d9",
        "axis": "#c3c2b7",
        "series": {"fast": "#2a78d6", "lattice": "#eb6834", "cone": "#1baf7a", "formula": "#eda100", "detailed": "#e87ba4"},
        # Heights: one hue, light (low) to dark (high)
        "ramp": ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"],
    },
    "dark": {
        "suffix": "-dark",
        "ink": "#f0efec",
        "ink2": "#c3c2b7",
        "muted": "#898781",
        "grid": "#2c2c2a",
        "axis": "#383835",
        "series": {"fast": "#3987e5", "lattice": "#d95926", "cone": "#199e70", "formula": "#c98500", "detailed": "#d55181"},
        # Heights: low recedes toward the dark surface, high is light
        "ramp": ["#104281", "#1c5cab", "#2a78d6", "#5598e7", "#86b6ef", "#b7d3f6", "#cde2fb"],
    },
}


def style(theme: dict) -> None:
    """Set matplotlib's defaults to the theme; lines without a color of their own take the series colors in their fixed order."""
    mpl.rcParams.update(
        {
            "figure.facecolor": "none",
            "axes.facecolor": "none",
            "savefig.facecolor": "none",
            "savefig.transparent": True,
            "font.family": "sans-serif",
            "font.size": 10,
            "text.color": theme["ink"],
            "axes.labelcolor": theme["ink2"],
            "axes.edgecolor": theme["axis"],
            "axes.titlecolor": theme["ink"],
            "axes.titlesize": 10,
            "axes.grid": True,
            "axes.prop_cycle": cycler(color=list(theme["series"].values())),
            "grid.color": theme["grid"],
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": theme["muted"],
            "ytick.color": theme["muted"],
            "xtick.labelcolor": theme["ink2"],
            "ytick.labelcolor": theme["ink2"],
            "legend.frameon": False,
            "legend.labelcolor": theme["ink2"],
            "lines.linewidth": 1.8,
        }
    )


def save(fig: plt.Figure, directory: Path, name: str, theme: dict) -> None:
    """Save the figure as `<name>.png` or `<name>-dark.png` and close it."""
    fig.savefig(directory / f"{name}{theme['suffix']}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
