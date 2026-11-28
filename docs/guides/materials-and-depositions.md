# Materials and depositions

A simulation stacks a {py:class}`~bmh.benchmark.material_deposition.Material` along a
{py:class}`~bmh.benchmark.material_deposition.Deposition`. Both are thin wrappers around a pandas data frame (`.data`) with metadata
(`.meta`). This guide builds them from data frames and from plain lists, combines them and stores them as files.

## Material

A material is a sequence of portions in the order they arrive at the stacker, one row each:

| Column | Meaning |
|---|---|
| `timestamp` | time of the portion in seconds (required) |
| `volume` | volume of the portion in m³ (required) |
| any other column | a parameter of the material, for example a quality or the moisture |

Every column other than `timestamp`, `volume` and `x` is a parameter; the simulators average each of them per reclaimed slice, weighted by
volume. {py:meth}`Material.from_data <bmh.benchmark.material_deposition.Material.from_data>` checks the required columns and creates the
metadata. {py:meth}`~bmh.benchmark.material_deposition.Material.get_parameter_columns` lists the parameters and
{py:meth}`~bmh.benchmark.material_deposition.Material.get_volume` sums the volume.

The timestamps mark the portions, not their boundaries: portion *i* flows evenly from the midpoint between its timestamp and the previous
one to the midpoint between its timestamp and the next one, and the first and last portions extend by half their spacing
({py:func}`~bmh.helpers.continuous_drops.portion_bounds`). The whole is then stretched to span the first to the last timestamp, so evenly
spaced timestamps from 0 to 24 h give portions of equal duration that fill the day.

## Deposition

A deposition is the stacker's path: positions at times, linear in between.

| Column | Meaning |
|---|---|
| `timestamp` | time in seconds, on the same time scale as the material |
| `x` | stacker position along the bed in m |
| `z` | stacker position across the bed in m |

{py:meth}`Deposition.from_data <bmh.benchmark.material_deposition.Deposition.from_data>` also takes the bed size and `reclaim_x_per_s`,
the reclaimer's speed along the bed. The simulators reclaim by position, and `reclaim_x_per_s` only turns the reclaimer positions into the
timestamps of the reclaimed material. A repeated position, such as `x = 10` at two consecutive times, makes the stacker stop there.

## From plant data

Plants record mass flows, speeds and assays; `bmh` works with bulk volumes in m³, positions in m and times in s.

- **Volumes.** A belt flow of $F$ t/h over $\Delta t$ hours carries $F\,\Delta t$ t, which take up $F\,\Delta t / \rho$ m³ on the
  pile with the bulk density $\rho$ in t/m³ of the stacked material. For example, 1,500 t/h at 1.8 t/m³ are 833 m³/h, 0.23 m³/s.
- **Times.** Seconds from the start of stacking: hours times 3,600.
- **Parameters.** Assays over time, such as a quality measured on the belt, become the parameter columns: one portion per assay
  interval, with the volume that flowed in it and the assay as its parameters.
- **Stacker path.** Positions along the bed in m at times in s, from the plant's position log, or from the turning points and the
  travel speed: at $u$ m/min a pass of $L$ m takes $60\,L / u$ s. Place the positions in the coordinates of the simulated bed, whose
  x starts at 0 at one end of the bed.

## Combine them

{py:class}`MaterialDeposition(material, deposition) <bmh.benchmark.material_deposition.MaterialDeposition>` is what a simulator stacks.
The material flows while the stacker moves, and
{py:meth}`~bmh.benchmark.material_deposition.MaterialDeposition.drops` shows the rows a simulator receives: one drop per grid cell the
stacker crosses, with the volume that flows while the stacker is over it ([Continuous drops](continuous-drops.md) explains this).

## From plain lists

{py:mod}`bmh.helpers.simple` builds both from lists for quick experiments:

- {py:func}`~bmh.helpers.simple.generate_material`: one portion per quality value, equal volumes, timestamps evenly spaced over the
  stacking time (24 h by default).
- {py:func}`~bmh.helpers.simple.generate_deposition`: stacker positions x evenly spaced over the same time, in the middle of the bed's
  depth, with a reclaimer that covers the bed in that time.
- {py:func}`~bmh.helpers.simple.generate_material_deposition`: both at once. It interpolates the quality to portions of 100 m³, between 1
  and 1,000 portions.

## Example

```{literalinclude} ../examples/materials_and_depositions.py
:language: python
```

Output:

```{literalinclude} ../_generated/output/materials_and_depositions.txt
:language: text
```

## Files

{py:func}`~bmh.benchmark.material_deposition.write_data_file` and {py:func}`~bmh.benchmark.material_deposition.read_data_file` store a
data frame as a tab-separated file, whatever its name ends with (the example writes `material.csv`), and read it back; wrap the
result with `from_data` again. The simulator benchmark data of
{py:mod}`bmh.benchmark.data` keeps materials and depositions in directories with such a file and a `meta.json` each
({py:class}`~bmh.benchmark.material_deposition.MaterialMeta`, {py:class}`~bmh.benchmark.material_deposition.DepositionMeta`).
