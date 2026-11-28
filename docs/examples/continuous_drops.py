"""Continuous drops along a moving stacker against point drops at one stacker position per material portion."""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from bmh.benchmark.material_deposition import Material, MaterialDeposition
from bmh.helpers import bed_setup, simple
from bmh.helpers.continuous_drops import continuous_drops, drop_grid
from bmh.helpers.reclaimed_material_evaluator import ReclaimedMaterialEvaluator
from bmh.simulation.bsl_blending_simulator import BslBlendingSimulator

bed_x, bed_z = bed_setup.BED_SIZE_X, bed_setup.BED_SIZE_Z

# 50 material portions of 50 m³ while the stacker makes 19 passes over the core: each portion flows during 40 % of a pass
rng = np.random.default_rng(5)
material = simple.generate_material(45 + 6 * rng.standard_normal(50), bed_setup.TOTAL_VOLUME)
deposition = simple.generate_deposition([bed_setup.X_MIN if i % 2 == 0 else bed_setup.X_MAX for i in range(20)], bed_x, bed_z)
material_deposition = MaterialDeposition(material, deposition)

simulator = BslBlendingSimulator(bed_x, bed_z, cone=True)
continuous = material_deposition.drops(*simulator.drop_grid())  # what stack_reclaim stacks
point = material_deposition.point_drops()  # every portion at the stacker position of its timestamp
print(f"drop grid of the cone simulator: {simulator.drop_grid()}, {len(continuous)} continuous drops, {len(point)} point drops")


def evaluate(reclaimed: Material) -> str:
    evaluator = ReclaimedMaterialEvaluator(reclaimed, x_min=bed_setup.X_MIN, x_max=bed_setup.X_MAX)
    return f"F1 {evaluator.get_single_parameter_stdev('quality'):.3f}  F2 {evaluator.get_volume_stdev():.2f} m³"


print("continuous drops:", evaluate(simulator.stack_reclaim(material_deposition)))

# Point drops go through stack_reclaim_array, which takes any rows with x, z, volume and parameter columns (a timestamp column is ignored)
result = BslBlendingSimulator(bed_x, bed_z, cone=True).stack_reclaim_array(point.to_numpy(), point.columns.to_list())
result["timestamp"] = result["x"] / deposition.meta.reclaim_x_per_s
print("point drops:     ", evaluate(Material.from_data(pd.DataFrame(result))))

# continuous_drops works on plain arrays: one portion of 30 m³ flowing for 10 s while the stacker moves from 2.5 m to 5.5 m in 6 s
# and then stands still, on a grid of 1 m cells: partial cells at the start, the stop at 5.5 m in one drop
rows = continuous_drops(
    volumes=np.array([30.0]),
    parameters=np.array([1.0]),
    portion_times=np.array([0.0, 10.0]),
    path_times=np.array([0.0, 6.0, 10.0]),
    path_x=np.array([2.5, 5.5, 5.5]),
    path_z=None,
    cell_x=1.0,
    cell_z=1.0,
    z=10.0,
)
print("rows x, z, volume, parameter:\n", rows)
print(
    "drop grids (cell_x, cell_z) at ppm3 8:",
    {name: tuple(round(c, 3) for c in drop_grid(name, 8.0, bed_x, bed_z)) for name in ("fast", "lattice", "cone", "formula")},
)

# The volume dropped along the bed during the first two passes: separate piles of whole portions against an even layer
two_passes = 2 * deposition.data["timestamp"].iloc[1]
fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
edges = np.arange(0, bed_x + 1)
for name, drops in (("point drops", point), ("continuous drops", continuous)):
    first = drops[drops["timestamp"] < two_passes]
    ax.stairs(np.histogram(first["x"], edges, weights=first["volume"])[0], edges, label=name, linewidth=2)
ax.set(xlabel="x in m", ylabel="volume in m³ per m", title="Dropped during the first two passes")
ax.legend()

if figures := os.environ.get("DOCS_FIGURES_DIR"):
    fig.savefig(Path(figures) / "continuous_drops.png", dpi=150)
else:
    plt.show()
