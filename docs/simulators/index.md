# Simulators

A stockpile simulator takes a material, stacks it on a blending bed along a deposition (the stacker's positions over time) and reclaims
the pile in slices. The result is the reclaimed material: the volume and the mean of every material parameter per slice. How well the
bed homogenized the material follows from it.

The C++ library [blending-simulation](https://github.com/jcbachmann/blending-simulation) provides five simulators that model the pile
in different ways. `blending_simulator_lib` makes them available in Python, and
{py:class}`bmh.simulation.bsl_blending_simulator.BslBlendingSimulator` wraps them in the simulator interface of `bmh`. This part of the
documentation explains how each of them works, so that you can choose one; the [guides](../guides/index) show how to run them, and the
[viewer](../viewer) compares their piles in 3D.

```{image} ../_generated/figures/sim_piles_top.png
:class: only-light
:alt: Top views of a 500 cubic meter pile stacked at one point by each simulator: octagonal for the fast simulation, hexagonal for the lattice, round and smooth for the cone and formula simulations, round and grainy for the detailed simulation.
```

```{image} ../_generated/figures/sim_piles_top-dark.png
:class: only-dark
:alt: Top views of a 500 cubic meter pile stacked at one point by each simulator: octagonal for the fast simulation, hexagonal for the lattice, round and smooth for the cone and formula simulations, round and grainy for the detailed simulation.
```

*500 m³ stacked at one point with 0.5 m particles (8 per m³), seen from above, contour lines every 0.5 m. The slope is the angle of
repose measured on the run, see [](#angle-of-repose).*

## The simulators at a glance

| | [Fast](fast) | [Lattice](lattice) | [Cone](cone) | [Formula](formula) | [Detailed](detailed) |
|---|---|---|---|---|---|
| Model | cubes falling on a height grid | spheres on a close-packed lattice | surface at the angle of repose, no particles | the cone simulation in closed form along the stacker line | discrete element method (DEM) |
| Pile of one point | octagonal cone | hexagonal pyramid | round cone | round cone | round cone, grainy |
| Angle of repose | depends on the particle size and pile size | 45° (faces 46.4°, edges 42.3°) | 45°, exact up to the grid | 45°, exact up to the grid | about 45°, from the rolling resistance |
| Random | yes, seeded | no | no | no | yes, seeded |
| Stacker positions | anywhere | anywhere | anywhere | one line along the bed | anywhere |
| Circular stockpiles | yes | no | yes | no | yes |
| Cost of a Chevron stockpile of 2,500 m³, 0.5 m particles | milliseconds | milliseconds | milliseconds | milliseconds | minutes |
| Python | default | `lattice=True` | `cone=True` | `formula=True` | `detailed=True` |
| In simulator releases | all | since 2026.2 | since 2026.3 | since 2026.4 | all; DEM since 2026.3 |

[](#cost) shows the measured times and how they grow with the resolution. The C++ command line program, with the same simulators, is
part of [blending-simulation](https://github.com/jcbachmann/blending-simulation) and not of the pip packages.

## Choosing a simulator

* **Many evaluations of a deposition, as in optimization or when generating training data:** the cone simulation. It is deterministic,
  conserves the volume exactly and changes continuously with the drop positions, so differences between two depositions are not hidden
  by noise. If the stacker only moves along the bed on one line, the formula simulation is cheaper at fine resolutions and matches the
  cone simulation in F1, with slice volumes within about 1 %. It does not match it in F2 of stockpiles close to the ideal one: it
  reclaims in height bands of up to 1 m, which leaves an error of about 0.5 to 2 m³ that does not shrink with the cell size, while the
  cone simulation's F2 of such stockpiles falls below 0.1 m³ with cells of 0.5 m and finer ([Formula simulation](formula.md#behavior)).
  Use the cone simulation when such F2 values matter.
* **A particle model, for example to follow individual particles or to compare with results of earlier releases:** the fast
  simulation, with its default eight likelihood fitted to the detailed simulation. Repeat it with several seeds, since its results are
  random. The lattice simulation is the deterministic alternative, at the cost of hexagonal piles.
* **A reference, or questions the simpler models cannot answer (packing, the stream from the stacker, the material's flow on the
  slope):** the detailed simulation, with particles of 0.5 m or finer and several seeds.

## Shared concepts

### Bed and coordinates

All simulators use the same coordinates: x runs along the bed (its length, the stacker's travel direction), z across it, and y
upwards. The bed's depth is its horizontal extent across the bed, in z (`bed_size_z`). The bed is a rectangle from 0 to the length in
x and from 0 to the depth in z.

The pages use these terms for a stockpile on a linear bed:

Slice
: The material the reclaimer takes between two of its positions along the bed, one portion of the reclaimed material.

Core
: The middle part of the stockpile along the bed, with a constant cross section, between the half-cones at its ends.

Ridge
: The line of the stockpile's highest points along the bed, the crest of the core.

Toe
: The lower edge of the stockpile's slopes, where they meet the ground.

The simulated bed is walled. The fast and lattice simulations do not let particles fall beyond the bed, the cone simulation has cells
only on the bed, and the formula simulation clamps the width of its cross-sections at the bed's sides. Material piles up against these
walls as against a retaining wall. The detailed simulation has no walls: its particles may roll off the bed, and material that leaves it
by more than a margin (the larger of 5 m and half the bed depth) is lost. Make the bed large enough that the pile's toes stay inside it,
or account for the walls.

With `circular`, the fast, cone and detailed simulations stack a circular stockpile instead: the drops keep their bed coordinates, and
the reclaimer collects the material by its angle around the center of the bed, reported as the position along a circle with a radius
of a quarter of the smaller bed dimension. The core limits and the ideal stockpile do not apply to circular stockpiles
([Simulate a stockpile](../guides/simulating.md#choose-the-simulator)).

### Particle size and `ppm3`

The resolution of every simulator is set by one parameter, the particles per cubic meter `ppm3` (`particlesPerCubicMeter` in C++). Each
particle stands for $1/\mathrm{ppm3}$ m³ of bulk material, and the particle size is the edge of a cube of that volume:

$$
s = \mathrm{ppm3}^{-1/3}.
$$

| `ppm3` | 1 | 8 | 27 | 64 | 1,000 |
|---|---|---|---|---|---|
| particle size $s$ | 1 m | 0.5 m | 0.33 m | 0.25 m | 0.1 m |

The fast simulation uses cubes of edge $s$; the lattice simulation spheroids of the same volume; the cone and formula simulations,
which have no particles, cells of about $s$ (adjusted so that the cells tile the bed exactly); the detailed simulation spheres whose
solid volume is a packing fraction of $1/\mathrm{ppm3}$. A particle stands for a parcel of bulk material, not for a lump of ore: a
2,500 m³ stockpile at 0.25 m holds 160,000 particles.

### Stacking a deposition

A simulator stacks rows of the form (x, z, volume, parameters): every row is one drop at one position. The particle simulators (fast,
lattice, detailed) split the volume of a drop into particles of $1/\mathrm{ppm3}$ m³ and drop them one after another at that position;
less than a particle is kept and added to the next drop. When stacking ends, the fast and lattice simulations stack the rest as a last,
smaller particle, while the detailed simulation leaves it out (less than one particle). The
cone and formula simulations stack every drop as one portion, whatever its volume. The material parameters (for example the quality)
are averaged by volume wherever material of different drops is mixed.

The material and the deposition are separate inputs: the material is a sequence of portions (timestamps, volumes, parameters), the
deposition a sequence of stacker positions over time. A real stacker moves while the material flows, so the material has to be cut into
drops along the stacker's path.

### Continuous drops

The continuous drops (`ContinuousDrops.h` in C++, `continuous_drops` in Python) cut the stacker's piecewise linear path wherever it
crosses a cell boundary of the simulator's grid or a portion of the material starts or ends. Every piece gets the volume that flows
during it, and the pieces of one cell and one portion become one drop. Each cell thus gets the volume of the time the stacker spends
over it, which is all a simulator with that grid can resolve: finer drops change nothing. `bmh` does this for you: `stack_reclaim` of a
`MaterialDeposition` stacks continuous drops on the grid of the chosen simulator (`drop_grid`).

```{image} ../_generated/figures/sim_continuous_drops.png
:class: only-light
:alt: Reclaimed volume per slice of a Chevron stockpile in the cone simulation. Stacking 50 portions at single points gives waves along the bed, continuous drops give a flat core that matches the ideal stockpile.
```

```{image} ../_generated/figures/sim_continuous_drops-dark.png
:class: only-dark
:alt: Reclaimed volume per slice of a Chevron stockpile in the cone simulation. Stacking 50 portions at single points gives waves along the bed, continuous drops give a flat core that matches the ideal stockpile.
```

*The Chevron stockpile below in the cone simulation (0.5 m cells). Dropping each of 50 material portions at the stacker's position at its
timestamp turns the moving stacker into separate piles, and the reclaimed volume waves along the bed; continuous drops follow the
stacker.*

The drops follow the path continuously except where the stacker turns around: the pieces before and after a turnaround inside one cell
form one drop, and become two once the tip of the turnaround reaches the next cell. The results jump slightly there (0.1 % in the quality
spread for a Chevron stockpile with 1 m cells), which finite differences and line searches should take into account.

```{image} ../_generated/figures/sim_chevron_path.png
:class: only-light
:alt: Stacker position over a day for a Chevron stockpile of 19 layers between 10 m and 49 m along the bed, with stops at the turning points.
```

```{image} ../_generated/figures/sim_chevron_path-dark.png
:class: only-dark
:alt: Stacker position over a day for a Chevron stockpile of 19 layers between 10 m and 49 m along the bed, with stops at the turning points.
```

*The deposition of the examples on this page: a Chevron stockpile of 2,500 m³ in 19 layers on a bed of 59 m by 20 m, the stacker on
the middle of the bed's depth, between the ends of the stockpile's core (dotted). Its stops at the turning points keep the pile an ideal
stockpile after every layer (`bmh.helpers.chevron`). The material flows at a constant rate, its quality rises linearly from 0 to 1.*

### Reclaiming in slices

The reclaimer moves along x from 0 and cuts the pile with a face inclined at the reclaim angle $\alpha$ (45° by default). Material at
height y above the ground position x is reclaimed when the face reaches it, at the reclaimer position

$$
p = x - \frac{y}{\tan \alpha}.
$$

Every particle (or, in the cone and formula simulations, every part of a stacked portion in one grid column or height band) is
reclaimed at the position $p$ of its center. Since the face cuts the particle, its volume is spread over the slices the face passes
through: a box of horizontal extent $l$ and height $h$ spreads over $l + h/\tan\alpha$ around $p$. The material is collected in slices
one particle size or cell wide, and the reclaimed material is reported every reclaim increment: 1 m in `bmh` at every particle size, one
particle size by default on the command line.

```{image} ../_generated/figures/sim_chevron_slices.png
:class: only-light
:alt: Reclaimed volume per 1 m slice of the Chevron stockpile for all five simulators against the ideal stockpile. All rise from about 3 m, hold about 54 cubic meters per slice in the core and fall to zero at about 57 m.
```

```{image} ../_generated/figures/sim_chevron_slices-dark.png
:class: only-dark
:alt: Reclaimed volume per 1 m slice of the Chevron stockpile for all five simulators against the ideal stockpile. All rise from about 3 m, hold about 54 cubic meters per slice in the core and fall to zero at about 57 m.
```

*Reclaimed volume per slice of the Chevron stockpile, with the particle size of each run. The detailed simulation runs with 1 m
particles to keep the figure build short.*

The ideal stockpile is the reference for the reclaimed volume: a stockpile with slopes at the angle of repose $\theta$ (45°), a core of
constant cross-section from $x_\mathrm{min}$ to $x_\mathrm{max}$ (length $L$) and half-cones at its ends. With radius $r$ its height is
$h = r \tan\theta$ and its volume

$$
V = \tan\theta \left( r^2 L + \frac{\pi}{3} r^3 \right).
$$

The deviation of the reclaimed volume from the ideal stockpile per slice (its standard deviation, F2 in `bmh`) and the volume-weighted
standard deviation of each reclaimed parameter (F1) are the objectives `bmh` evaluates.

```{image} ../_generated/figures/sim_chevron_quality.png
:class: only-light
:alt: Reclaimed quality per slice of the Chevron stockpile. All simulators give about 0.48 in the core and higher values at both ends; the detailed simulation with 1 m particles is noisier.
```

```{image} ../_generated/figures/sim_chevron_quality-dark.png
:class: only-dark
:alt: Reclaimed quality per slice of the Chevron stockpile. All simulators give about 0.48 in the core and higher values at both ends; the detailed simulation with 1 m particles is noisier.
```

*Reclaimed quality per slice: the Chevron stockpile blends the linearly rising input in the core, while the end cones hold mostly the
material of the last layers.*

### Angle of repose

All simulators model a free-flowing bulk material whose slopes stand at about 45°. The cone and formula simulations build exactly that
angle (a constructor argument in C++), the lattice simulation compresses its lattice to it, the detailed simulation reaches it through
its calibrated rolling resistance, and the fast simulation approaches it depending on its eight likelihood, the particle size and the
pile size.

The slopes in the figure above are measured like this: the radius of the area above a height is fitted against that height between 20 %
and 80 % of the peak. For the pile of one point the cone and formula simulations give the 45° of their cones up to the grid, the others
differ by a few degrees.

```{image} ../_generated/figures/sim_piles_section.png
:class: only-light
:alt: Cross-sections through the 500 cubic meter piles along x. All follow the 45 degree cone closely; the fast and lattice simulations show steps of their particle size.
```

```{image} ../_generated/figures/sim_piles_section-dark.png
:class: only-dark
:alt: Cross-sections through the 500 cubic meter piles along x. All follow the 45 degree cone closely; the fast and lattice simulations show steps of their particle size.
```

*Cross-sections through the middle of the piles of one point. The dashed line is the 45° cone of the same volume, $V = \pi h^3 / (3
\tan^2\theta)$.*

### Randomness and seeds

The fast and detailed simulations draw random numbers: the fast simulation for every step of a falling particle, the detailed one for
the particles' sizes and release points. With a `seed` they repeat their results exactly; without one they draw a random seed, and the
results cannot be repeated. The detailed simulation's results do not depend on its number of threads. The lattice, cone and formula
simulations have no randomness.

### Cost

```{image} ../_generated/figures/sim_runtime.png
:class: only-light
:alt: Time to stack and reclaim the Chevron stockpile against the particle size on log scales. Fast and lattice grow with the particle count from below a millisecond at 1 m to about a second at 0.1 m; cone and formula start at a few milliseconds and grow more slowly; the detailed simulation takes tens of seconds at 1 m.
```

```{image} ../_generated/figures/sim_runtime-dark.png
:class: only-dark
:alt: Time to stack and reclaim the Chevron stockpile against the particle size on log scales. Fast and lattice grow with the particle count from below a millisecond at 1 m to about a second at 0.1 m; cone and formula start at a few milliseconds and grow more slowly; the detailed simulation takes tens of seconds at 1 m.
```

*Time to stack and reclaim the Chevron stockpile, measured while building this documentation (one thread, the detailed simulation with
four). Absolute times depend on the computer; the slopes do not.*

The fast and lattice simulations cost about the same per particle, so their time grows with the particle count, $\mathrm{ppm3}$ times
the volume, and a little faster, since particles fall further on finer grids: from 1 m to 0.1 m particles, a thousandfold particle
count, their time grows by more than three orders of magnitude. The cone and formula simulations cost per drop and per cell a drop
covers; with continuous drops both grow as the cells shrink, but more slowly than the particle count, the formula simulation, which has
no grid across the bed, the slowest. With 1 m particles the detailed simulation takes about four orders of magnitude longer than the
cone simulation.

## Models of `bmh`

`bmh` has two models of its own, without a stockpile, for quick experiments and tests. Both divide the bed into `buffer_size` slots along
x and ignore z.

* {py:class}`bmh.simulation.mathematical_blending_simulator.MathematicalBlendingSimulator` puts every drop into the slot of its x
  position and reclaims slot by slot: a vertical reclaimer face without any spreading of the material.
* {py:class}`bmh.simulation.smooth_blending_simulator.SmoothBlendingSimulator` spreads every drop over the slots within two standard
  deviations `sigma_x` of its position with Gaussian weights, a smooth stand-in for the spread of a pile. It averages only the first
  material parameter.

Neither models slopes, the reclaim angle or the end cones of a stockpile.

```{toctree}
:maxdepth: 1
:hidden:

fast
lattice
cone
formula
detailed
```
