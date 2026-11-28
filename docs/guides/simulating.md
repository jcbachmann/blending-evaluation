# Simulate a stockpile

{py:class}`~bmh.simulation.bsl_blending_simulator.BslBlendingSimulator` stacks and reclaims a
{py:class}`~bmh.benchmark.material_deposition.MaterialDeposition` with the C++ simulators of `blending_simulator_lib`. This guide shows
how to choose the simulator, its resolution and a seed. How each simulator works is explained in [Simulators](../simulators/index.md).

## Stack and reclaim

```python
reclaimed = BslBlendingSimulator(bed_size_x=59, bed_size_z=20).stack_reclaim(material_deposition)
```

The bed size is in meters: `bed_size_x` along the bed, the direction the stacker and the reclaimer travel, `bed_size_z` across it. The
simulators hold the material at the ends and sides of the bed like walls, so choose a bed large enough that the stockpile does not reach
them (see [The standard bed](standard-bed.md)).

{py:meth}`~bmh.simulation.bsl_blending_simulator.BslBlendingSimulator.stack_reclaim` returns the reclaimed material, a
{py:class}`~bmh.benchmark.material_deposition.Material` with one row per slice: the reclaimer position `x`, the `volume`, the
volume-weighted average of every parameter and a `timestamp` (`x` divided by the deposition's `reclaim_x_per_s`). The reclaimer starts at
`x = 0` and moves in steps of `reclaimincrement`, 1 m by default; each slice reaches from the previous position to its own. Slices before
and after the stockpile have volume 0 and their parameters 0.

## Choose the simulator

One flag chooses the simulator; without one it is the fast simulator. Setting more than one raises a `ValueError`.

| Simulator | Flag | In short |
|---|---|---|
| fast | (default) | cube particles in the columns of a height grid; a particle moves to a lower neighbor column, chosen at random, until no neighbor is lower |
| lattice | `lattice=True` | spheres on a hexagonal close-packed lattice, compressed to piles of 45°; deterministic |
| cone | `cone=True` | no particles: every drop forms a 45° cone on the pile that holds exactly its volume; deterministic |
| formula | `formula=True` | the cone simulation reduced to the stacker line in closed form: all drops at one z, the stacker must not move across the bed; deterministic |
| detailed | `detailed=True` | the discrete element method: spheres that collide, slide and roll until they rest; far slower than the others, not in the macOS wheels |

`detailed_parameters` sets parameters of the detailed simulation by their snake_case names, for example `{"rolling_friction": 0.2,
"threads": 4}`. `circular=True` simulates a circular stockpile, with the stacker moving from the center; the lattice and formula
simulators have none.

## Resolution: `ppm3`

`ppm3` is the number of particles per cubic meter, 1 by default. It sets the resolution of every simulator: particles, lattice spheres or
grid cells of about `ppm3 ** (-1 / 3)` meters, 1 m at `ppm3=1` and 0.5 m at `ppm3=8`.
{py:meth}`~bmh.simulation.bsl_blending_simulator.BslBlendingSimulator.drop_grid` returns the cell size at which a simulator distinguishes
drop positions, which is also the grid the material is dropped on. A higher `ppm3` resolves the stockpile more finely and takes longer.

The slice width does not change with `ppm3`: `reclaimincrement` stays 1 m, so F2 does not depend on the resolution through the slice
width. {py:func}`~bmh.simulation.bsl_blending_simulator.particle_reclaim_increment` gives one particle size, for slices as wide as the
particles.

## Seeds

The fast and the detailed simulator draw random numbers. Without a seed every simulation draws its own and F1 and F2 vary from run to
run; with `seed`, the same inputs give the same result. The lattice, cone and formula simulators are deterministic.

## Example

The script stacks and reclaims the same material with the fast, lattice, cone and formula simulators at two resolutions, then repeats the
fast simulation with and without a seed and reads the height map of a stockpile.

```{literalinclude} ../examples/choosing_a_simulator.py
:language: python
```

Output (the times depend on the machine):

```{literalinclude} ../_generated/output/choosing_a_simulator.txt
:language: text
```

## More options

| Argument | Default | Meaning |
|---|---|---|
| `reclaimangle` | 45 | angle of the reclaimer's cut in degrees |
| `reclaimincrement` | 1 | the reclaimer's step, the slice width in m |
| `eight` | fitted to `ppm3` | fast simulator: the likelihood that a particle looks for a lower column among all eight neighbors instead of four, which rounds the piles ({py:func}`~bmh.simulation.bsl_blending_simulator.fitted_eight_likelihood`) |
| `eight_height_scale` | 0 | fast simulator: if positive, an eight likelihood that falls with the pile height instead of `eight` |
| `cone_footprint_x`, `cone_footprint_z` | 0 | cone simulator: spread every drop over a rectangle of these half sizes instead of a point; needs a simulator release after 2026.4 |
| `record_particles` | `False` | keep every particle for {py:meth}`~bmh.simulation.bsl_blending_simulator.BslBlendingSimulator.get_particles` |
| `bulkdensity`, `dropheight` | | not used by simulators from release 2026.3 on |

{py:meth}`~bmh.simulation.bsl_blending_simulator.BslBlendingSimulator.get_heights` returns the height map of the stockpile, one row per
cell across the bed. {py:func}`~bmh.simulation.bsl_blending_simulator.get_simulator_version` returns the simulator release the installed
bindings are built from; record it with your results, since results of different releases can differ.

## Lower level calls

{py:meth}`~bmh.simulation.bsl_blending_simulator.BslBlendingSimulator.stack_reclaim_array` stacks rows of a numpy array with named columns
(`x`, `z`, `volume` and one column per parameter; a `timestamp` column is ignored) and returns numpy arrays per slice. It skips pandas,
which matters when many small simulations run, and stacks every row as it is, at one point
([Continuous drops](continuous-drops.md) shows when that matters). For many simulations at once, see
[Many simulations in one call](batch-simulation.md).

## Other models

{py:class}`~bmh.simulation.mathematical_blending_simulator.MathematicalBlendingSimulator` and
{py:class}`~bmh.simulation.smooth_blending_simulator.SmoothBlendingSimulator` implement the same
{py:class}`~bmh.simulation.blending_simulator.BlendingSimulator` interface in Python, without a stockpile geometry: the first reclaims
every drop in the slot of the bed where it was dropped (`buffer_size` slots along the bed), the second spreads it over the neighboring
slots with a Gaussian of width `sigma_x` and handles only the first parameter.
