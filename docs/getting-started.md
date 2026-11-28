# Getting started

This tutorial stacks a material on a blending bed, reclaims it and evaluates how well the bed homogenized it.

## Install

`bmh` needs Python 3.12 or newer. Install it from PyPI:

```bash
pip install bmh
```

This also installs `blending_simulator_lib`, the Python bindings of the C++ stockpile simulators. Wheels are published for Python 3.12 to
3.14 on Linux, Windows and macOS, so no compiler is needed; the macOS wheels have no detailed simulation. The examples on this site also
use matplotlib for plots (`pip install matplotlib`).

The two packages and the simulators have separate versions. `bmh` and `blending_simulator_lib` share one version (for example
2026.2.2), and the bindings are built on a release of the C++ simulators of
[blending-simulation](https://github.com/jcbachmann/blending-simulation) (2026.4 for the published wheels).
{py:func}`~bmh.simulation.bsl_blending_simulator.get_simulator_version` returns the simulator release of the installed bindings.
Wherever these pages say "since 2026.x" or "releases up to 2026.x", they mean simulator releases.

## The pieces

A blending bed simulation has three parts:

- A **material**: the portions of bulk material in the order they arrive, each with a time, a volume and one or more parameters, such
  as a quality.
- A **deposition**: the path of the **stacker**, its position on the bed over time. Here the stacker travels along the bed, the x
  direction, in the middle of the bed's **depth**, its horizontal extent across the bed, the z direction.
- A **simulator** that stacks the material along the deposition into a stockpile and reclaims it again: the **reclaimer** cuts the
  stockpile into **slices** across the bed, from one end to the other, and every slice becomes one portion of the **reclaimed
  material**.

The reclaimed material is evaluated with two objectives, both to be minimized:

- **F1**, the homogeneity of a parameter of the reclaimed material, such as the quality. `bmh` computes the volume-weighted standard
  deviation of the parameter over the slices; a well blended stockpile has the same quality in every slice. Divided by the standard
  deviation of the stacked material, it shows how much the bed reduced the variation. As an optimization objective, F1 is the ratio of
  this standard deviation to that of a reference deposition of the same material, a Chevron deposition at full stacker speed: 1 is as
  good as the reference, below 1 is better ([Evaluate reclaimed material](guides/evaluating.md)).
- **F2**, the standard deviation of the difference between the volume of each slice and the slice volume of the **ideal stockpile** of
  the same volume: a stockpile with 45° slopes, a constant cross section along its middle part, the **core**, and half-cones at both
  ends. A stockpile far from that shape gives slices of very different volume.

## A first simulation

The script below starts from 20 quality values and 2,500 m³ of material, and a deposition of 20 stacker positions that alternate between
the two ends of the stockpile's core: a stacker going back and forth in 19 passes, at constant speed, over one day. The helpers of
{py:mod}`bmh.helpers.simple` turn these plain lists into a {py:class}`~bmh.benchmark.material_deposition.MaterialDeposition`;
{py:func}`~bmh.helpers.simple.generate_material_deposition` interpolates the quality values to 25 portions of 100 m³.
{py:func}`~bmh.helpers.simple.bsl_stack_reclaim` stacks and reclaims it with the default simulator, and
{py:class}`~bmh.helpers.reclaimed_material_evaluator.ReclaimedMaterialEvaluator` computes F1 and F2.

```{literalinclude} examples/first_simulation.py
:language: python
```

It prints a few slices of the reclaimed material, a pandas data frame with one row per slice, and the objectives:

```{literalinclude} _generated/output/first_simulation.txt
:language: text
```

F1 is the standard deviation of the reclaimed quality. Compared with the standard deviation of the stacked material printed above it,
the bed reduced the variation of the quality to about a tenth. This ratio is a rough guide only, since it also depends on how finely the
stacked and the reclaimed material are sampled (here 25 portions and 1 m slices); the ratio to a reference deposition does not.

The figure shows what the bed did. On the left, the quality of the stacked material swings widely, while the reclaimed material stays
close to its mean: the bed homogenized the material. On the right, the reclaimed volume per slice is higher than the ideal stockpile in
the middle and lower towards the ends. A stacker at constant speed leaves the ends of the stockpile too low, which F2 measures.

```{image} _generated/figures/first_simulation.png
:class: only-light
:alt: Two plots. Left, the quality of the stacked material over 24 hours swings widely; the reclaimed quality stays near its mean. Right, the reclaimed volume per slice against the reclaimer position, above the ideal stockpile in the middle and below it at the ends.
```

```{image} _generated/figures/first_simulation-dark.png
:class: only-dark
:alt: Two plots. Left, the quality of the stacked material over 24 hours swings widely; the reclaimed quality stays near its mean. Right, the reclaimed volume per slice against the reclaimer position, above the ideal stockpile in the middle and below it at the ends.
```

*Quality over time and volume per slice of the first simulation.*

The default simulator, the fast simulator, draws random numbers, so F1 and F2 change a little from run to run. Pass a seed to
{py:class}`~bmh.simulation.bsl_blending_simulator.BslBlendingSimulator` for repeatable results, see
[Simulate a stockpile](guides/simulating.md).

## Next steps

- [Materials and depositions](guides/materials-and-depositions.md): build them from your own data.
- [Simulate a stockpile](guides/simulating.md): choose the simulator, its resolution and a seed.
- [Stack along a Chevron path](guides/chevron.md): stacker paths that build an almost ideal stockpile.
- [Evaluate reclaimed material](guides/evaluating.md): F1 for every parameter, F2 and relative objectives.
- [Simulators](simulators/index.md): how each simulator works.
