# Evaluate reclaimed material

{py:class}`~bmh.helpers.reclaimed_material_evaluator.ReclaimedMaterialEvaluator` computes the two objectives of a reclaimed material.
Both are to be minimized.

## F1: homogeneity of the reclaimed material

`bmh` computes F1 as the volume-weighted standard deviation of a parameter over the reclaimed slices, with slice volumes $v_i$ and
parameter values $q_i$:

$$
F_1 = \sqrt{\frac{\sum_i v_i \, (q_i - \bar q)^2}{\sum_i v_i}}, \qquad \bar q = \frac{\sum_i v_i \, q_i}{\sum_i v_i}
$$

{py:meth}`~bmh.helpers.reclaimed_material_evaluator.ReclaimedMaterialEvaluator.get_single_parameter_stdev` returns it for one parameter,
{py:meth}`~bmh.helpers.reclaimed_material_evaluator.ReclaimedMaterialEvaluator.get_parameter_stdev` for every parameter, keyed
`F1/<parameter>`. Empty slices have weight 0 and do not count. These values are absolute standard deviations, in the unit of the
parameter.

As an objective of deposition optimization, F1 is a ratio, the homogenization efficiency ratio: the standard deviation of the reclaimed
parameter divided by that of a reference deposition of the same material, a Chevron deposition at full stacker speed, both reclaimed in
the same simulation setup. 1 is as good as the reference, below 1 is better. The ratio to the standard deviation of the stacked material
would also measure the homogenization, but it depends on how finely the stacked and the reclaimed material are sampled; with the same
material and the same slices for both depositions, the ratio to the reference does not.
{py:meth}`ReclaimedMaterialEvaluator.get_relative <bmh.helpers.reclaimed_material_evaluator.ReclaimedMaterialEvaluator.get_relative>`
computes it ([All objectives](#all-objectives)).

## F2: shape of the stockpile

F2 compares the reclaimed volume per slice $v_i$ with the slice volumes $\hat v_i$ of the ideal stockpile of the same total volume. It is
the standard deviation of their difference $d_i = \hat v_i - v_i$ over all $n$ slices:

$$
F_2 = \sqrt{\frac{1}{n} \sum_i (d_i - \bar d)^2}
$$

The ideal stockpile has its core from `x_min` to `x_max`, 45° slopes, and the height that holds the total volume: a prism along the core
with a half-cone at each end ({py:func}`~bmh.helpers.stockpile_math.get_stockpile_height`). Its slice volumes come from
{py:func}`~bmh.helpers.stockpile_math.get_ideal_stockpile_volumes`, for slices that reach from the previous reclaimer position to their
own, as the reclaimer cuts them. F2 therefore needs `x_min` and `x_max`; pass the [core limits](standard-bed.md) of the bed.

By default the ideal slice volumes integrate the reclaimer's cut over each slice, so they add up to the total volume (`rule="integrated"`).
`rule="point"` takes the cut area at the slice's position times the slice width, the rule of `bmh` up to 2026.1, kept to reproduce
older results.

F2 rests on these assumptions:

- The ideal stockpile has slopes of 45°, and the reclaimer cuts it at 45° ({py:mod}`bmh.helpers.stockpile_math` has no other angles).
  A simulation with another `reclaimangle`, or a Chevron schedule for another `tan_theta`, is compared with the wrong reference.
- F2 is a standard deviation over all $n$ slices, including the empty slices beyond the stockpile, whose difference is 0. It therefore
  depends on the bed length and on the slice width (`reclaimincrement`): F2 values compare only on the same bed with the same slices.
- Linear stockpiles only: with `circular=True` the reclaimed `x` is a position along a circle, and neither the core limits nor the
  ideal stockpile apply.

## All objectives

{py:meth}`~bmh.helpers.reclaimed_material_evaluator.ReclaimedMaterialEvaluator.get_all_stdev` returns F1 of every parameter and F2 in
one dictionary. {py:meth}`ReclaimedMaterialEvaluator.get_relative(objectives, reference)
<bmh.helpers.reclaimed_material_evaluator.ReclaimedMaterialEvaluator.get_relative>` divides each objective by that of a reference: with
the objectives of a Chevron deposition at full stacker speed of the same material as the reference, its F1 values are the
homogenization efficiency ratios. Values below 1 are better than the reference. The example below uses a Chevron deposition at
constant speed with 19 passes.

{py:func}`~bmh.helpers.reclaimed_material_evaluator.get_ideal_reclaimed_material` builds the reclaimed material of a perfect bed: every
parameter at its volume-weighted mean and the slice volumes of the ideal stockpile. Its F1 and F2 are 0.

## Example

```{literalinclude} ../examples/evaluating.py
:language: python
```

Output:

```{literalinclude} ../_generated/output/evaluating.txt
:language: text
```

The random deposition in this example stacks too much material in the middle of the bed: the reclaimed slices there hold almost twice
the volume of the ideal stockpile, and F2 is about twice that of the constant-speed Chevron path.
