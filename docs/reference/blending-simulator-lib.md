# blending_simulator_lib

The Python bindings (pybind11) of the C++ stockpile simulators of
[blending-simulation](https://github.com/jcbachmann/blending-simulation). `bmh` uses them through
{py:class}`~bmh.simulation.bsl_blending_simulator.BslBlendingSimulator` and
{py:func}`~bmh.simulation.bsl_blending_simulator.simulate_batch`, which fill in defaults; call the bindings directly only when you need
something these wrappers do not offer. How the simulators work is explained in [Simulators](../simulators/index.md).

## `BlendingSimulatorLib`

One simulator for one stockpile. The positional arguments of the constructor:

| Argument | Meaning |
|---|---|
| `heap_world_size_x` | bed length in m |
| `heap_world_size_z` | bed depth in m |
| `reclaim_angle` | angle of the reclaimer's cut in degrees |
| `particles_per_cubic_meter` | resolution: the particle volume is its inverse; each simulator derives its particle or cell size from it, see [Resolution](../guides/simulating.md#resolution-ppm3) |
| `circular` | a circular stockpile: the drops keep their bed coordinates, the reclaimer collects by the angle around the bed's center (fast, cone and detailed simulators) |
| `eight_likelihood` | fast simulator: likelihood of looking for a lower column among eight neighbors instead of four; a negative value selects the likelihood fitted to the particle size (`fitted_eight_likelihood`, simulator release 2026.4 and later) |
| `bulk_density_factor`, `drop_height` | required, but unused by the simulators of the published wheels (since simulator release 2026.3): any value |
| `detailed` | the detailed simulation (discrete element method) |
| `reclaim_increment` | the reclaimer's step, the slice width in m |

The keyword arguments choose the other simulators and options: `seed`, `lattice`, `cone`, `formula`, `record_particles`,
`detailed_parameters`, `eight_height_scale`, `cone_footprint_x` and `cone_footprint_z`, as described for
{py:class}`~bmh.simulation.bsl_blending_simulator.BslBlendingSimulator`. The footprint is not in the published wheels, which raise a
`RuntimeError` for a nonzero value. At most one of `detailed`, `lattice`, `cone` and `formula` may
be set (`ValueError` otherwise).

| Method | Does |
|---|---|
| `stack(timestamp, x, z, volume, parameters)` | stack one drop at (x, z) |
| `stack_list(data, columns)` | stack the rows of a numpy array with named columns: `x`, `z` and `volume` required, `timestamp` ignored, every other column a parameter |
| `reclaim()` | finish stacking, reclaim the whole stockpile and return a dictionary of lists: `x`, `volume` and every parameter per slice |
| `get_heights(finish_stacking=True)` | the height map, one row per cell across the bed; with `finish_stacking=False` the current state without letting the material in motion come to rest |
| `get_particles()` | with `record_particles=True`: the particles as numpy arrays, `position` and `size` (n × 3), `parameters` (n × parameters) and `columns` |

## Functions and attributes

| Name | What |
|---|---|
| `simulate_batch(data, columns, ...)` | many stockpiles in one call, see [Many simulations in one call](../guides/batch-simulation.md) |
| `continuous_drops(volumes, parameters, portion_times, path_times, path_x, path_z, cell_x, cell_z, with_times=False)` | the drops of a material flowing along a stacker path, see [Continuous drops](../guides/continuous-drops.md) |
| `fitted_eight_likelihood(particles_per_cubic_meter)` | the fast simulator's eight likelihood fitted to the detailed simulation for a particle size (bindings of simulator release 2026.4 and later) |
| `simulator_version` | the simulator release the bindings are built from, for example `"2026.4"` |

## API

The signatures below are generated from the bindings.

```{eval-rst}
.. py:module:: blending_simulator_lib

.. autoclass:: blending_simulator_lib.BlendingSimulatorLib
   :members:
   :special-members: __init__
   :no-show-inheritance:

.. autofunction:: blending_simulator_lib.simulate_batch

.. autofunction:: blending_simulator_lib.continuous_drops

.. autofunction:: blending_simulator_lib.fitted_eight_likelihood

.. autodata:: blending_simulator_lib.simulator_version
   :no-value:
```
