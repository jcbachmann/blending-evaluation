"""Set up a simulation on the standard bed of bmh.helpers.bed_setup and keep the stacker within the stockpile's core."""

import numpy as np
from bmh.benchmark.material_deposition import MaterialDeposition
from bmh.helpers import bed_setup, simple
from bmh.helpers.reclaimed_material_evaluator import ReclaimedMaterialEvaluator
from bmh.simulation.bsl_blending_simulator import BslBlendingSimulator

print(f"bed {bed_setup.BED_SIZE_X} m by {bed_setup.BED_SIZE_Z} m, {bed_setup.TOTAL_VOLUME} m³ stacked in {bed_setup.STACKING_TIME / 3600:.0f} h")
print(f"core of the stockpile, the limits of the stacker: x from {bed_setup.X_MIN} m to {bed_setup.X_MAX} m")

# Any other bed has its own core limits
print("core limits of a 300 m by 50 m bed:", bed_setup.get_core_limits(300, 50))

# 20 stacker positions within the core, clipped there, and a material of 20 portions over the stacking time
rng = np.random.default_rng(3)
x_position = np.clip(rng.uniform(bed_setup.X_MIN - 5, bed_setup.X_MAX + 5, 20), bed_setup.X_MIN, bed_setup.X_MAX)
material = simple.generate_material(45 + 6 * rng.standard_normal(20), bed_setup.TOTAL_VOLUME)
deposition = simple.generate_deposition(list(x_position), bed_setup.BED_SIZE_X, bed_setup.BED_SIZE_Z)
material_deposition = MaterialDeposition(material, deposition)

reclaimed = BslBlendingSimulator(bed_setup.BED_SIZE_X, bed_setup.BED_SIZE_Z, seed=1).stack_reclaim(material_deposition)
evaluator = ReclaimedMaterialEvaluator(reclaimed, x_min=bed_setup.X_MIN, x_max=bed_setup.X_MAX)
print({name: round(value, 3) for name, value in evaluator.get_all_stdev().items()})
