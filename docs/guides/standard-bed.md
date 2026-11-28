# The standard bed

{py:mod}`bmh.helpers.bed_setup` holds one bed setup as constants, so that experiments compare on the same bed, and computes the core
limits of any bed.

| Constant | Value | Meaning |
|---|---|---|
| `BED_SIZE_X` | 59 | bed length in m |
| `BED_SIZE_Z` | 20 | bed depth in m |
| `TOTAL_VOLUME` | 2500 | stacked volume in m³ |
| `STACKING_TIME` | 86400 | stacking time in s, one day |
| `X_MIN`, `X_MAX` | 10, 49 | ends of the stockpile's core, the limits of the stacker positions |

The stacking time does not influence a simulation; it only sets the time scale of the material and deposition timestamps.

## Core limits

A stockpile with a 45° angle of repose that is as deep as the bed has the radius `bed_size_z / 2`. Its core, the part with a constant
cross section, reaches from `x = bed_size_z / 2` to `bed_size_x - bed_size_z / 2`, and its toes then reach the ends of the bed.
{py:func}`~bmh.helpers.bed_setup.get_core_limits` returns these two positions for any bed. They serve two purposes:

- as the limits of the stacker positions, so that the stockpile stays within the bed, away from the ends where the simulators hold the
  material like walls;
- as `x_min` and `x_max` of the ideal stockpile that F2 compares with ([Evaluate reclaimed material](evaluating.md)).

## Example

The script prints the setup, then stacks a random deposition clipped to the core limits and evaluates it against the ideal stockpile on
the same core.

```{literalinclude} ../examples/standard_bed.py
:language: python
```

Output:

```{literalinclude} ../_generated/output/standard_bed.txt
:language: text
```
