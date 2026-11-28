# Many simulations in one call

Sampling many depositions or materials, for example for training data or a parameter study, calls the simulator thousands of times.
{py:func}`~bmh.simulation.bsl_blending_simulator.simulate_batch` stacks and reclaims many inputs in one call into the C++ simulator: no
Python between the simulations, no pandas, and with several threads the simulations run in parallel in the same process.

## Inputs

```python
result = simulate_batch(data, columns, bed_size_x, bed_size_z, ppm3=1.0, seed=100, threads=0)
```

- `data`: a numpy array of shape (inputs, rows, columns), the rows each simulation stacks, as for
  {py:meth}`~bmh.simulation.bsl_blending_simulator.BslBlendingSimulator.stack_reclaim_array`. Each row is stacked at one point, so build
  the rows as [continuous drops](continuous-drops.md), on the grid of the chosen simulator.
- `columns`: the names of the columns; `x`, `z` and `volume` are required, every further name is a parameter, and a `timestamp` column is
  ignored.
- All inputs share one array, so they need the same number of rows. Fill shorter inputs up with rows of volume 0 at a position on the bed;
  the simulators skip them.
- The simulator and its settings take the same arguments as
  {py:class}`~bmh.simulation.bsl_blending_simulator.BslBlendingSimulator`: `ppm3`, `reclaimangle`, `reclaimincrement`, `eight`,
  `eight_height_scale`, `lattice`, `cone`, `formula`, `detailed`, `detailed_parameters`, `cone_footprint_x` and `cone_footprint_z`.
  There is no `circular` and no `record_particles`: every input is a linear stockpile, and only the reclaimed slices come back.
- `threads`: simulations at the same time, 1 by default, 0 for one per core.
- `seed`: input *i* is seeded with `seed + i`, so a batch gives the same results as single simulations with these seeds. Without a seed
  every simulation draws its own.

## Result

A dictionary of numpy arrays: `x`, the reclaimer positions of the slices, shape (slices,), shared by all inputs, and `volume` and every
parameter per input and slice, shape (inputs, slices). F1 and F2 of all inputs then take a few numpy operations.

## Example

The script stacks one material along 200 random depositions on the [standard bed](standard-bed.md), with one thread and with one per
core, checks one input against a single simulation with the same seed and evaluates all of them.

```{literalinclude} ../examples/batch_simulation.py
:language: python
```

Output (the times depend on the machine):

```{literalinclude} ../_generated/output/batch_simulation.txt
:language: text
```
