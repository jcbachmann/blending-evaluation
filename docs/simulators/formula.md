# Formula simulation

`BlendingSimulatorFormula` is the [cone simulation](cone) reduced exactly to the stacker line. When the stacker moves only along the bed
on one line, every cross-section of the pile has a closed form, and the simulation needs no grid across the bed or in height.

## Model

Every portion forms a cone at the angle of repose over the pile, as in the cone simulation: $h_\mathrm{new} = \max(h_\mathrm{old},
H - k\,d)$ with $k = \tan\theta$ and the apex $H$ solved so that the shell holds the portion's volume. If all drops lie on one line
$z = z_0$, the pile's level set at height $y$ is a union of disks centered on that line. The half-width of the cross-section at $x$ and
height $y$ is then

$$
w(x, y) = \max_j \frac{\sqrt{(H_j - y)^2 - m_j^2}}{k}, \qquad m_j = k\,|x - x_j|,
$$

the upper envelope of the hyperbolic sections of the drops' cones. The squared widths of two sections differ by a linear function of
$y$, so two sections cross at most once. Each cross-section is therefore a short list of pieces $(H_j, m_j)$ on height intervals, and the
shell of a new cone, its derivative with respect to $H$ and the new envelope follow from closed-form integrals of
$\sqrt{s^2 - m^2}$.

Along the bed the volume is integrated per cell with the midpoint rule, over cells of about one particle size like the cone simulation's.
The bed's sides at $z = 0$ and $z$ = depth clamp the widths. The apex is solved with Newton's method on the convex, increasing shell
volume.

**Reclaiming.** Material at height $y$ is reclaimed at $p = x - y/\tan\alpha$. The shell in a cell is reclaimed per piece of the envelope
it covers, in one height band, or in two if the piece spans more than 1 m; each band is uniform in height and spread over the cell.

## Parameters

Only the angle of repose, a constructor argument in C++ (45° by default; 45° on the command line and in Python), and the common bed size,
reclaim angle and `ppm3`. The formula simulation has no footprint. In Python it is chosen with `formula=True` (bindings built against
release 2026.4 or later), on the command line with `--formula`.

## Behavior

**Like the cone simulation.** Deterministic, exact in volume and continuous in the drop positions, with round piles at the angle of
repose.

**Close to the cone simulation, not identical.** The height bands are coarser than the cone simulation's grid columns. At the same cell
size the reclaimed slice volumes differ by about 1 % (rms); the volume-weighted standard deviation of the reclaimed quality and the
standard deviation of the slice volumes by less than 0.3 %. On the Chevron stockpile of the [overview](index) with 0.5 m cells, the rms
difference was 1.0 % of the mean slice volume, the largest 3 m³ in one slice at the toe where the reclaimer starts.

```{image} ../_generated/figures/sim_formula_vs_cone.png
:class: only-light
:alt: Difference of the reclaimed volume per slice between the formula and the cone simulation, within a few tenths of a cubic meter along the core and up to minus 3 cubic meters at 4 m.
```

```{image} ../_generated/figures/sim_formula_vs_cone-dark.png
:class: only-dark
:alt: Difference of the reclaimed volume per slice between the formula and the cone simulation, within a few tenths of a cubic meter along the core and up to minus 3 cubic meters at 4 m.
```

*Reclaimed volume per 1 m slice of the formula simulation minus that of the cone simulation, Chevron stockpile, 0.5 m cells.*

**F1 like the cone simulation, F2 not for near-ideal stockpiles.** The differences matter when a result is itself small. The deviation
from the ideal stockpile (F2) of that Chevron stockpile, which follows the ideal one closely, was 0.50 m³ in the formula simulation and
0.08 m³ in the cone simulation, while F1 agreed within 0.3 %. In the [simulator comparison](../viewer.md), the Chevron depositions with
fixed turning points give an F2 of 1.6 to 2.1 m³ in the formula simulation at 0.25 m against at most 0.09 m³ in the cone simulation,
and the formula simulation's F2 stays at that level from 1 m to 0.25 m cells. The cause is the reclaiming: the formula simulation
reclaims every piece of the envelope in height bands of up to 1 m, whatever the cell size (`bandHeight` in
`BlendingSimulatorFormula.h`), and the volume of a band is spread over its whole height. Use the cone simulation when the F2 of
stockpiles close to the ideal one matters, as in optimizing a deposition for its shape.

## Cost

Like the cone simulation's, the cost is per portion and per cell, but a cell along the bed holds only a short list of envelope pieces
instead of a column of grid cells across the bed. The formula simulation is about as expensive as the cone simulation at coarse
resolutions and cheaper at fine ones: for a Chevron stockpile with continuous drops, about a third slower with 1 m cells and several
times faster with 0.1 m cells. See [the cost figure](index.md#cost).

## Limits

* All drops must lie on one line along the bed (constant z). A drop off the line raises an error (`std::invalid_argument` in C++); a
  stacker that moves across the bed needs the cone simulation.
* No circular stockpiles.
* A cell keeps at most 24 envelope pieces; beyond that, the shortest one is merged into its neighbor, and the envelope gets slightly
  narrower there.
* No footprint: every portion lands at a point.
* The height bands limit the accuracy of F2 for stockpiles close to the ideal one, independent of the cell size (see above).
