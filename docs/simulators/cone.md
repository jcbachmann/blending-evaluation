# Cone simulation

`BlendingSimulatorCone` has no particles. It keeps the surface of the pile on a height grid, and every stacked portion forms a cone at
the angle of repose over that surface. This is the surface a sandpile at its critical slope reaches when material is poured at a point:
the continuum limit of the fast simulation's falling particles, without its grid directions.

## Model

Let $k = \tan\theta$ be the slope of the angle of repose $\theta$ and $d(x, z)$ the horizontal distance to the drop point. A portion of
volume $v$ dropped there raises the surface to

$$
h_\mathrm{new}(x, z) = \max\bigl(h_\mathrm{old}(x, z),\ H - k\, d(x, z)\bigr),
$$

the higher of the old surface and a cone with apex height $H$. The apex is solved so that the shell between the two surfaces holds
exactly the portion:

$$
\sum_\mathrm{cells} \max\bigl(0,\ H - k\, d - h_\mathrm{old}\bigr)\, \Delta x\, \Delta z = v.
$$

The left side is a convex, increasing, piecewise linear function of $H$, so Newton's method started above the root converges
monotonically and is exact after finitely many steps; cells that a step leaves above the cone drop out of the computation for good. On flat
ground the shell is a plain cone, $v = \pi H^3 / (3 k^2)$.

The grid cells are about one particle size, $s = \mathrm{ppm3}^{-1/3}$, adjusted in x and z so that they tile the bed exactly (for
example 1 m by 1 m on the 59 m by 20 m bed at `ppm3` 1). Every stack call is one portion, whatever its volume.

**Reclaiming.** The part of the shell in each cell is a column of the cell's area from the old to the new surface. It is reclaimed like a
particle of that size: at the reclaimer position of its center, $p = x - y/\tan\alpha$, spread over the slices the reclaimer face cuts it
in. The slices are one cell long.

## Parameters

Angle of repose
: A constructor argument in C++, 45° by default; the command line and the Python bindings use 45°.

`coneFootprintX`, `coneFootprintZ` (`cone_footprint_x`, `cone_footprint_z`; not yet in a release)
: Half sizes in m of a rectangle, along and across the bed, on which a portion lands instead of a point, as the stream of a real
  stacker spreads where it lands. The distance $d$ becomes the distance to that rectangle, so the cone gets a flat top of $2 \times$
  `coneFootprintX` by $2 \times$ `coneFootprintZ`. The surface stays exact, deterministic and continuous. Fitted to the calibrated
  detailed simulation at 0.25 m particles with 1 m cells: 0.31 m along the bed, 0 across. The default 0 is the point source, bit for bit.
  Python bindings built against release 2026.4 or earlier raise a `RuntimeError` for a nonzero footprint.

## Behavior

**Deterministic and continuous.** The same input gives the same pile, and the reclaimed material changes continuously when a drop
position or volume changes. Small changes of a deposition therefore give small changes of the results, without noise, which suits
optimization, sensitivity studies and training data.

**Exact volume.** The shells hold exactly the stacked volume, and the reclaimed slices sum to it.

**Round piles at the angle of repose.** A pile of one point is a round cone at 45° up to the grid; the 500 m³ pile of the
[overview](index) measures 45.2°.

**Portions, not a flow.** A portion forms its cone at one point. A stacker that moves while the material flows therefore needs one portion
per grid cell it crosses, which the [continuous drops](index.md#continuous-drops) provide. Dropping large portions at single points turns
a moving stacker into separate piles.

**Walls.** The grid covers only the bed, so cones are cut off at its edges and the material piles up there.

## Cost

The cost is per portion and per grid cell the portion covers. A chevron stockpile of 2,500 m³ on the 59 m by 20 m bed with continuous
drops (1,241 drops with 1 m cells, 1,982 with 0.5 m cells) stacked and reclaimed in about 3 ms with 1 m cells and 15 ms with 0.5 m cells
in the figure run. From 1 m to 0.1 m cells the time grew about 300-fold, much less than the 1,000-fold particle count of the particle
simulators; see [the cost figure](index.md#cost).

## Limits

* Every portion forms a cone at the angle of repose: the model has no inertia, no stream from the stacker and no rolling of material
  beyond the slope it settles on. Slopes never exceed the angle of repose.
* The resolution is that of the grid: a drop position is resolved to about one cell, and features smaller than a cell are averaged.
* The material is a continuum: no packing, no segregation by particle size.
