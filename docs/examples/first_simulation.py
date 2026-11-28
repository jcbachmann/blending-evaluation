"""Stack a material on a blending bed, reclaim it and evaluate the reclaimed material (the Getting started page)."""

import os
from pathlib import Path

import matplotlib.pyplot as plt
from bmh.helpers import simple
from bmh.helpers.math import weighted_avg_and_std
from bmh.helpers.reclaimed_material_evaluator import ReclaimedMaterialEvaluator
from bmh.helpers.stockpile_math import get_ideal_stockpile_volumes

# A bed of 59 m by 20 m and 2,500 m³ of material
bed_size_x, bed_size_z = 59, 20
total_volume = 2500

# The quality of the material as it arrives, from the first to the last portion
quality = [42, 45, 51, 48, 39, 35, 38, 46, 55, 58, 52, 44, 40, 43, 50, 53, 47, 41, 37, 40]

# The stacker travels back and forth between both ends of the stockpile's core: 19 passes
x_min, x_max = 0.5 * bed_size_z, bed_size_x - 0.5 * bed_size_z
x_position = [x_min if i % 2 == 0 else x_max for i in range(20)]

material_deposition = simple.generate_material_deposition(
    quality=quality,
    total_volume=total_volume,
    x_position=x_position,
    bed_size_x=bed_size_x,
    bed_size_z=bed_size_z,
)

# Stack and reclaim with the default simulator (the fast simulator, particles of 1 m³)
reclaimed = simple.bsl_stack_reclaim(material_deposition)
print(reclaimed.data.iloc[20:25])  # one row per slice of 1 m: reclaimer position x, volume, quality and time
print(f"{len(reclaimed.data)} slices, {reclaimed.get_volume():.0f} m³ reclaimed")

# F1: volume-weighted standard deviation of the quality, F2: deviation of the slice volumes from the ideal stockpile
evaluator = ReclaimedMaterialEvaluator(reclaimed=reclaimed, x_min=x_min, x_max=x_max)
stacked = material_deposition.material.data
print(f"quality standard deviation of the stacked material: {weighted_avg_and_std(stacked['quality'], stacked['volume'])[1]:.2f}")
print(f"F1 (reclaimed quality):  {evaluator.get_single_parameter_stdev('quality'):.2f}")
print(f"F2 (reclaimed volume):   {evaluator.get_volume_stdev():.2f} m³")

# Plot the quality over time and the volume per slice next to the ideal stockpile
ideal = get_ideal_stockpile_volumes(reclaimed.data["x"].to_numpy(), reclaimed.get_volume(), x_min, x_max)
fig, (ax_quality, ax_volume) = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
hours = 3600
ax_quality.plot(material_deposition.material.data["timestamp"] / hours, material_deposition.material.data["quality"], label="stacked")
nonempty = reclaimed.data[reclaimed.data["volume"] > 0]  # the slices before and after the stockpile hold nothing
ax_quality.plot(nonempty["timestamp"] / hours, nonempty["quality"], label="reclaimed")
ax_quality.set(xlabel="time in h", ylabel="quality", title="Quality")
ax_quality.legend()
ax_volume.plot(reclaimed.data["x"], reclaimed.data["volume"], label="reclaimed")
ax_volume.plot(reclaimed.data["x"], ideal, "--", label="ideal stockpile")
ax_volume.set(xlabel="reclaimer position x in m", ylabel="volume per slice in m³", title="Volume per slice")
ax_volume.legend()

if figures := os.environ.get("DOCS_FIGURES_DIR"):
    fig.savefig(Path(figures) / "first_simulation.png", dpi=150)
else:
    plt.show()
