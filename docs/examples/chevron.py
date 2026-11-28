"""Chevron stacking: a constant-speed stacker path against paths with stops.

The paths with stops at the turning points come from bmh.helpers.chevron.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from bmh.benchmark.material_deposition import Deposition, MaterialDeposition
from bmh.helpers import bed_setup, simple
from bmh.helpers.chevron import schedule, stops_path
from bmh.helpers.reclaimed_material_evaluator import ReclaimedMaterialEvaluator
from bmh.helpers.stockpile_math import get_ideal_stockpile_volumes
from bmh.simulation.bsl_blending_simulator import BslBlendingSimulator

bed_x, bed_z = bed_setup.BED_SIZE_X, bed_setup.BED_SIZE_Z
volume, duration = bed_setup.TOTAL_VOLUME, bed_setup.STACKING_TIME
x_min, x_max = bed_setup.X_MIN, bed_setup.X_MAX
layers = 19

# The layers of the schedule: the radius of the ideal stockpile after each layer
# and the volume stacked at the turning points
for k, layer in enumerate(schedule(volume, x_min, x_max, layers, shrinking=True)[:3]):
    print(
        f"layer {k}: radius {layer['radius']:.2f} m, "
        f"from {layer['low']:.2f} to {layer['high']:.2f} m, "
        f"start stop {layer['start']:.1f} m³"
    )


def deposition_from_path(timestamps: np.ndarray, x: np.ndarray) -> Deposition:
    """A deposition along the middle of the bed from the knots of a stacker path.

    The reclaimer covers the bed in the stacking time.
    """
    data = pd.DataFrame({"timestamp": timestamps, "x": x, "z": 0.5 * bed_z})
    return Deposition.from_data(
        data, bed_size_x=bed_x, bed_size_z=bed_z, reclaim_x_per_s=bed_x / duration
    )


# 19 passes between the ends of the core at constant speed
ends = np.where(np.arange(layers + 1) % 2 == 0, x_min, x_max).astype(float)
paths = {"constant speed": (np.linspace(0, duration, layers + 1), ends)}
for name, shrinking in (
    ("stops, fixed limits", False),
    ("stops, shrinking limits", True),
):
    timestamps, x, _layer_ends = stops_path(
        volume, duration, x_min, x_max, layers, shrinking=shrinking
    )
    paths[name] = (timestamps, x)

# The same material for every path: 200 portions flowing evenly over the stacking time
rng = np.random.default_rng(2)
material = simple.generate_material(45 + 6 * rng.standard_normal(200), volume)
fig, (ax_path, ax_volume) = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
for name, (timestamps, x) in paths.items():
    material_deposition = MaterialDeposition(
        material, deposition_from_path(timestamps, x)
    )
    simulator = BslBlendingSimulator(bed_x, bed_z, cone=True)
    reclaimed = simulator.stack_reclaim(material_deposition)
    evaluator = ReclaimedMaterialEvaluator(reclaimed, x_min=x_min, x_max=x_max)
    f1 = evaluator.get_single_parameter_stdev("quality")
    f2 = evaluator.get_volume_stdev()
    print(f"{name:24s} F1 {f1:.3f}  F2 {f2:.2f} m³")
    ax_path.plot(timestamps / 3600, x, label=name)
    ax_volume.plot(reclaimed.data["x"], reclaimed.data["volume"], label=name)

reclaimer_x = reclaimed.data["x"]
ideal = get_ideal_stockpile_volumes(reclaimer_x.to_numpy(), volume, x_min, x_max)
ax_volume.plot(reclaimer_x, ideal, ":", color="gray", label="ideal stockpile")
ax_path.set(
    xlabel="time in h",
    ylabel="stacker position x in m",
    title="Stacker path",
    xlim=(0, 4),
)
ax_volume.set(
    xlabel="reclaimer position x in m",
    ylabel="volume per slice in m³",
    title="Reclaimed volume (cone simulator)",
)
ax_volume.legend(fontsize="small")

plt.show()
