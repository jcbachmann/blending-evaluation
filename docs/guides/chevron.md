# Stack along a Chevron path

Chevron stacking moves the stacker back and forth along the bed, one layer per pass. At constant speed it leaves the ends of the
stockpile too low: the ends are half-cones, which need more material than the stacker drops there while it turns.
{py:mod}`bmh.helpers.chevron` computes stacker paths that stop at the turning points just long enough that the stockpile is an ideal
stockpile, with a ridge (the line of its highest points along the bed) of constant height, after every layer.

## Ideal Chevron schedule

{py:func}`~bmh.helpers.chevron.stops_path` returns the knots of such a path for a constant material flow:

```python
timestamps, x, layer_ends = stops_path(volume, duration, x_min, x_max, layers, shrinking=False, tan_theta=1.0)
```

- `volume` and `duration`: the stacked volume and the stacking time; the path ends when the material flow ends.
- `x_min` and `x_max`: the ends of the core of the final stockpile, for example the [core limits](standard-bed.md) of the bed.
- `layers`: the number of passes.
- `shrinking`: with `False`, the default, the stacker turns at `x_min` and `x_max` in every layer (fixed limits). With `True` the
  turning points move inwards as the stockpile grows, so that its toe, the lower edge of its end slope, stays in place (shrinking
  limits). The first layers then turn near the toes of the final stockpile, beyond the core: the stacker needs that travel range, a
  limit of the real plant to check.
- `tan_theta`: the tangent of the angle of repose, 1 for 45° by default. F2 always compares with an ideal stockpile of 45°
  ([Evaluate reclaimed material](evaluating.md)).

The path is piecewise linear: each layer has a stop at its start, a pass at the speed that adds the layer's cross section, and a stop at
its end. A repeated position in `x` is a stop. `layer_ends` holds the time at which each layer is complete.
{py:func}`~bmh.helpers.chevron.schedule` returns the layers themselves: the radius of the ideal stockpile after each layer, its turning
points (`low`, `high`), the volume stacked while standing at the start and at the end, and the volume per meter of travel.

To simulate a path, put its knots into a {py:class}`~bmh.benchmark.material_deposition.Deposition`; the material flows while the stacker
follows the path ([Continuous drops](continuous-drops.md)).

## Example

The script simulates 19 layers three times with the cone simulator: at constant speed, with stops and fixed limits, and with stops and
shrinking limits.

```{literalinclude} ../examples/chevron.py
:language: python
```

Output:

```{literalinclude} ../_generated/output/chevron.txt
:language: text
```

With stops, the reclaimed volume per slice follows the ideal stockpile closely and F2 falls by more than an order of magnitude. F1
changes less: the stops with fixed limits raise it slightly against the constant speed, and the shrinking limits lower it by more than
a tenth. The printed layers show the cost of the shrinking limits: the first layer turns at
4.27 m and 54.73 m, almost 6 m beyond the core limits of 10 m and 49 m. The left plot shows the first four hours of the paths: the stops
at the turning points and, for shrinking limits, turning points that start near the toes of the final stockpile and move inwards.

```{image} ../_generated/figures/chevron.png
:class: only-light
:alt: Left, the stacker position over the first four hours for the three paths, zigzags with short flat stops at the turning points for the paths with stops. Right, the reclaimed volume per slice; the two paths with stops lie on the ideal stockpile, the constant-speed path is higher in the middle and lower at the ends.
```

```{image} ../_generated/figures/chevron-dark.png
:class: only-dark
:alt: Left, the stacker position over the first four hours for the three paths, zigzags with short flat stops at the turning points for the paths with stops. Right, the reclaimed volume per slice; the two paths with stops lie on the ideal stockpile, the constant-speed path is higher in the middle and lower at the ends.
```

*Stacker paths and reclaimed volume of three Chevron variants.*
