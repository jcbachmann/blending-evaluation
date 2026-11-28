# Continuous drops and point drops

A simulator stacks every row it receives at one point. A real stacker moves while the material flows, so a material portion lands along a
stretch of the bed, not at one spot. How the material is cut into rows decides whether the simulated stockpile looks like the one the
stacker builds.

## Continuous drops

{py:meth}`MaterialDeposition.drops(cell_x, cell_z) <bmh.benchmark.material_deposition.MaterialDeposition.drops>` cuts the stacker path
wherever it crosses a cell boundary of a grid or a material portion starts or ends. Every piece gets the volume that flows during it, and
the pieces of one cell and one portion become one drop at their volume-weighted mean position. So every cell along the path receives the
volume of the time the stacker spends over it: the first and the last cell of a pass only the share of their overlap, and a stacker that
stands still makes one drop.

{py:meth}`BslBlendingSimulator.stack_reclaim <bmh.simulation.bsl_blending_simulator.BslBlendingSimulator.stack_reclaim>` always stacks
continuous drops on the simulator's own grid, {py:meth}`~bmh.simulation.bsl_blending_simulator.BslBlendingSimulator.drop_grid`: the
particle size of the fast simulator, the lattice spacing, or the cells of the cone and formula simulators (one cell across the bed for
the formula simulator, which needs all drops on one line). The simulator does not resolve positions more finely than this grid, so finer
drops would change nothing. {py:func}`bmh.helpers.continuous_drops.drop_grid` gives the same grid for a simulator name.

## Point drops

{py:meth}`~bmh.benchmark.material_deposition.MaterialDeposition.point_drops` stacks every material portion at the one stacker position of
its timestamp. When the portions are large compared with the distance the stacker travels while one flows, this turns a moving stacker
into a row of separate piles. The method exists to reproduce results of simulator releases before 2026.3, which all stacked point drops;
do not use it for new work.

The figure shows the difference for 50 portions of 50 m³ on the [standard bed](standard-bed.md), with a stacker making 19 passes: point
drops put whole portions at a few spots, continuous drops spread them evenly along each pass.

```{image} ../_generated/figures/continuous_drops.png
:class: only-light
:alt: Volume dropped per meter along the bed during the first two passes. Point drops form six narrow spikes of 50 cubic meters; continuous drops form a flat layer of about 7 cubic meters per meter from 10 to 49 meters.
```

```{image} ../_generated/figures/continuous_drops-dark.png
:class: only-dark
:alt: Volume dropped per meter along the bed during the first two passes. Point drops form six narrow spikes of 50 cubic meters; continuous drops form a flat layer of about 7 cubic meters per meter from 10 to 49 meters.
```

*Volume dropped along the bed during the first two stacker passes.*

## Example

The script compares both for the cone simulator, which is deterministic, so the difference comes from the drops alone. Point drops go
through {py:meth}`~bmh.simulation.bsl_blending_simulator.BslBlendingSimulator.stack_reclaim_array`, which stacks rows as they are. The
script also calls {py:func}`~bmh.helpers.continuous_drops.continuous_drops` directly on arrays: a stacker moving from 2.5 m to 5.5 m and
then standing still, on 1 m cells.

```{literalinclude} ../examples/continuous_drops.py
:language: python
```

Output:

```{literalinclude} ../_generated/output/continuous_drops.txt
:language: text
```

## Your own paths

{py:func}`~bmh.helpers.continuous_drops.continuous_drops` takes the stacker path as knots (times, x and optionally z, linear in between)
and the material as volumes and parameters of portions with their start and end times; a portion of volume 0 is a gap without flow.
{py:func}`~bmh.helpers.continuous_drops.material_deposition_drops` does the same from material and deposition timestamps, with the
portion times of {py:func}`~bmh.helpers.continuous_drops.portion_bounds`. Both return numpy rows for
{py:meth}`~bmh.simulation.bsl_blending_simulator.BslBlendingSimulator.stack_reclaim_array` and
{py:func}`~bmh.simulation.bsl_blending_simulator.simulate_batch`.

The drops follow the path continuously, with one exception: where the stacker turns around near a cell boundary, the pieces before and
after the turn are one drop while the turning point lies in the same cell and two drops once it crosses into the next, so F1 and F2 jump
slightly there. Finite differences and line searches over the turning points should allow for it.
