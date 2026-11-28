"""Evaluate reclaimed material.

F1 for every parameter, F2 against the ideal stockpile and objectives relative to a
reference.
"""

import numpy as np
import pandas as pd
from bmh.benchmark.material_deposition import Material, MaterialDeposition
from bmh.helpers import bed_setup, simple
from bmh.helpers.reclaimed_material_evaluator import (
    ReclaimedMaterialEvaluator,
    get_ideal_reclaimed_material,
)
from bmh.helpers.stockpile_math import get_ideal_stockpile_volumes, get_stockpile_height
from bmh.simulation.bsl_blending_simulator import BslBlendingSimulator

bed_x, bed_z = bed_setup.BED_SIZE_X, bed_setup.BED_SIZE_Z
x_min, x_max = bed_setup.X_MIN, bed_setup.X_MAX

# A material with two parameters
rng = np.random.default_rng(4)
quality = 45 + 6 * rng.standard_normal(40)
material = simple.generate_material(quality, bed_setup.TOTAL_VOLUME)
material.data["moisture"] = 6 + 0.5 * rng.standard_normal(40)


def reclaim(x_position: list[float]) -> Material:
    deposition = simple.generate_deposition(x_position, bed_x, bed_z)
    simulator = BslBlendingSimulator(bed_x, bed_z, cone=True)
    return simulator.stack_reclaim(MaterialDeposition(material, deposition))


reclaimed = reclaim(list(rng.uniform(x_min, x_max, 20)))
evaluator = ReclaimedMaterialEvaluator(reclaimed, x_min=x_min, x_max=x_max)
print("slices:", evaluator.get_slice_count())
print("F1 of every parameter:", evaluator.get_parameter_stdev())
print("F1 and F2:", evaluator.get_all_stdev())

# Relative objectives: divided by those of a reference,
# here a constant-speed Chevron path with 19 passes
reference = ReclaimedMaterialEvaluator(
    reclaim([x_min if i % 2 == 0 else x_max for i in range(20)]),
    x_min=x_min,
    x_max=x_max,
)
print(
    "relative to the Chevron path:",
    ReclaimedMaterialEvaluator.get_relative(
        evaluator.get_all_stdev(), reference.get_all_stdev()
    ),
)

# The ideal stockpile behind F2: core from x_min to x_max, 45° slopes,
# the height that holds the volume
volume, core = reclaimed.get_volume(), x_max - x_min
height = get_stockpile_height(volume, core)
print(f"ideal stockpile of {volume:.0f} m³ on a {core:.0f} m core: {height:.2f} m high")
x = reclaimed.data["x"].to_numpy()
integrated = get_ideal_stockpile_volumes(x, volume, x_min, x_max)
point = get_ideal_stockpile_volumes(x, volume, x_min, x_max, rule="point")
print(
    f"ideal slices sum to {integrated.sum():.1f} m³ (integrated rule), "
    f"{point.sum():.1f} m³ (point rule)"
)
print(
    "F2 with the point rule:",
    ReclaimedMaterialEvaluator(
        reclaimed, x_min=x_min, x_max=x_max, rule="point"
    ).get_volume_stdev(),
)

# The ideal reclaimed material: every parameter at its volume-weighted mean,
# the volumes of the ideal stockpile; F1 and F2 are 0
ideal = get_ideal_reclaimed_material(reclaimed, x_min, x_max)
columns = ["x", "volume", "quality", "moisture"]
print(
    pd.concat(
        {
            "reclaimed": reclaimed.data[columns].iloc[25:28],
            "ideal": ideal.data[columns].iloc[25:28],
        },
        axis=1,
    ).round(2)
)
print(
    "F1 and F2 of the ideal reclaimed material:",
    ReclaimedMaterialEvaluator(ideal, x_min=x_min, x_max=x_max).get_all_stdev(),
)
