"""Set up a simulation on the standard bed of bmh.helpers.bed_setup.

Keeps the stacker within the stockpile's core.
"""

import numpy as np
from bmh.benchmark.material_deposition import MaterialDeposition
from bmh.helpers import bed_setup, simple
from bmh.helpers.reclaimed_material_evaluator import ReclaimedMaterialEvaluator
from bmh.simulation.bsl_blending_simulator import BslBlendingSimulator

bed_x, bed_z = bed_setup.BED_SIZE_X, bed_setup.BED_SIZE_Z
volume, hours = bed_setup.TOTAL_VOLUME, bed_setup.STACKING_TIME / 3600
print(f"bed {bed_x} m by {bed_z} m, {volume} m³ stacked in {hours:.0f} h")
print(
    "core of the stockpile, the limits of the stacker: "
    f"x from {bed_setup.X_MIN} m to {bed_setup.X_MAX} m"
)

# Any other bed has its own core limits
print("core limits of a 300 m by 50 m bed:", bed_setup.get_core_limits(300, 50))

# 20 stacker positions within the core, clipped there,
# and a material of 20 portions over the stacking time
rng = np.random.default_rng(3)
x_position = np.clip(
    rng.uniform(bed_setup.X_MIN - 5, bed_setup.X_MAX + 5, 20),
    bed_setup.X_MIN,
    bed_setup.X_MAX,
)
material = simple.generate_material(45 + 6 * rng.standard_normal(20), volume)
deposition = simple.generate_deposition(list(x_position), bed_x, bed_z)
material_deposition = MaterialDeposition(material, deposition)

simulator = BslBlendingSimulator(bed_x, bed_z, seed=1)
reclaimed = simulator.stack_reclaim(material_deposition)
evaluator = ReclaimedMaterialEvaluator(
    reclaimed, x_min=bed_setup.X_MIN, x_max=bed_setup.X_MAX
)
print({name: round(value, 3) for name, value in evaluator.get_all_stdev().items()})
