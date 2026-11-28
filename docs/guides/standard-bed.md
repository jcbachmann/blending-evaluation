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

The core of a stockpile is the part with a constant cross section, between the half-cones at its ends; its toes are the lower edges of
its slopes. A stockpile with a 45° angle of repose that is as deep as the bed has the radius `bed_size_z / 2`. If its core reaches from
`x = bed_size_z / 2` to `bed_size_x - bed_size_z / 2`, its toes just reach the ends and sides of the bed: this is the largest ideal
stockpile on the bed, 4,947 m³ on the standard bed. {py:func}`~bmh.helpers.bed_setup.get_core_limits` returns these two positions for
any bed. They serve two purposes:

- as the limits of the stacker positions, so that the stockpile stays within the bed;
- as `x_min` and `x_max` of the ideal stockpile that F2 compares with ([Evaluate reclaimed material](evaluating.md)).

The ideal stockpile of the standard bed's 2,500 m³ on the core from 10 m to 49 m has a radius and height of 7.32 m, so its toes lie
2.7 m inside the bed's ends and sides, at x = 2.7 m and 56.3 m and z = 2.7 m and 17.3 m. It does not touch the bed's edges, where the
simulators hold the material like walls ([Bed and coordinates](../simulators/index.md#bed-and-coordinates)). A deposition within the
core limits that stacks more at one place than the ideal stockpile can still reach them.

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
