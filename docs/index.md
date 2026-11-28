---
myst:
  html_meta:
    description: "Simulate stacking and reclaiming on blending beds with five stockpile simulators, from geometric models to the discrete
      element method, and evaluate how well a deposition homogenizes a bulk material (Python package bmh)."
---

# Blending Evaluation

Simulation and evaluation of bulk material homogenization in blending beds: a stacker deposits a material in layers along the bed, a
reclaimer cuts the pile across, and the reclaimed material is more uniform than what came in. This project simulates that process with
five stockpile simulators, from fast geometric models to a discrete element simulation of the particles, and measures how well a
deposition homogenizes a material. It is meant for engineers who plan or run blending beds and for researchers who study stacking
strategies: compare depositions on a simulated bed, choose a simulator for the accuracy and cost needed, and evaluate the reclaimed
material.

```{raw} html
<p style="margin: 1em 0 2em">
  <a href="viewer/index.html"
     style="display: inline-block; padding: 0.6em 1.2em; border-radius: 0.4em; font-weight: 600; text-decoration: none;
            background: var(--color-brand-primary); color: var(--color-background-primary)">Open the 3D simulator comparison</a>
</p>
```

```{image} _generated/figures/sim_piles_top.png
:class: only-light
:alt: Top views of a 500 cubic meter pile stacked at one point by each of the five simulators: octagonal for the fast simulation, hexagonal for the lattice, round and smooth for the cone and formula simulations, round and grainy for the detailed simulation.
```

```{image} _generated/figures/sim_piles_top-dark.png
:class: only-dark
:alt: Top views of a 500 cubic meter pile stacked at one point by each of the five simulators: octagonal for the fast simulation, hexagonal for the lattice, round and smooth for the cone and formula simulations, round and grainy for the detailed simulation.
```

*The same 500 m³ stacked at one point by each simulator, seen from above.*

## See it in 3D

The [simulator comparison](viewer) stacks the same Chevron depositions with every simulation method and shows the piles growing in 3D,
the reclaimed volume and quality per slice and the resulting homogenization side by side.

## Install

```bash
pip install bmh
```

Wheels of the simulator bindings are published for Python 3.12 to 3.14 on Linux, Windows and macOS. The macOS wheels have no detailed
simulation.

## Where to go next

[Getting started](getting-started)
: Stack and reclaim a first material and evaluate the result, in a few lines.

[Guides](guides/index)
: How to build materials and depositions, choose and run a simulator, stack along a moving stacker, stack Chevron depositions and
  evaluate the reclaimed material.

[Simulators](simulators/index)
: How each simulator models the pile, what its parameters mean, what it costs and when to use it.

[Reference](reference/index)
: The API of `bmh` and of the simulator bindings `blending_simulator_lib`.

The source code is on GitHub: the Python packages in [blending-evaluation](https://github.com/jcbachmann/blending-evaluation), the C++
simulators in [blending-simulation](https://github.com/jcbachmann/blending-simulation).

```{toctree}
:hidden:

getting-started
viewer
guides/index
simulators/index
reference/index
```
