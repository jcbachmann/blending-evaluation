"""Stack and reclaim many depositions in one call with simulate_batch.

The results are evaluated without pandas.
"""

import time

import numpy as np
from bmh.helpers import bed_setup
from bmh.helpers.continuous_drops import drop_grid, material_deposition_drops
from bmh.helpers.stockpile_math import get_ideal_stockpile_volumes
from bmh.simulation.bsl_blending_simulator import BslBlendingSimulator, simulate_batch

bed_x, bed_z = bed_setup.BED_SIZE_X, bed_setup.BED_SIZE_Z
volume, duration = bed_setup.TOTAL_VOLUME, bed_setup.STACKING_TIME
x_min, x_max = bed_setup.X_MIN, bed_setup.X_MAX
inputs, portions, positions = 200, 40, 20

# One material for all inputs and a random deposition of 20 stacker positions per input
rng = np.random.default_rng(6)
quality = 45 + 6 * rng.standard_normal(portions)
material_times = np.linspace(0, duration, portions)
deposition_times = np.linspace(0, duration, positions)
depositions = rng.uniform(x_min, x_max, (inputs, positions))

# The continuous drops of every input on the fast simulator's grid:
# rows x, z, volume, quality
cell_x, cell_z = drop_grid("fast", 1.0, bed_x, bed_z)
drops = [
    material_deposition_drops(
        material_times,
        np.full(portions, volume / portions),
        quality[:, None],
        deposition_times,
        x,
        np.full(positions, 0.5 * bed_z),
        cell_x,
        cell_z,
    )
    for x in depositions
]
# The inputs drop different numbers of times: rows without volume fill the batch up
# to one shape (inputs, rows, columns)
data = np.zeros((inputs, max(len(d) for d in drops), 4))
data[:, :, :2] = [x_min, 0.5 * bed_z]
for i, d in enumerate(drops):
    data[i, : len(d)] = d
columns = ["x", "z", "volume", "quality"]
print("batch shape:", data.shape)

for threads in (1, 0):  # 0: one thread per core
    start = time.perf_counter()
    result = simulate_batch(data, columns, bed_x, bed_z, seed=100, threads=threads)
    seconds = time.perf_counter() - start
    print(f"threads={threads}: {inputs} simulations in {seconds:.2f} s")
print({name: values.shape for name, values in result.items()})

# Input i is seeded with seed + i: a single simulation with that seed matches it
simulator = BslBlendingSimulator(bed_x, bed_z, seed=100 + 3)
single = simulator.stack_reclaim_array(drops[3], columns)
print(
    "input 3 equals a single simulation with seed 103:",
    np.allclose(single["volume"], result["volume"][3]),
)

# F1 and F2 of all inputs at once, as ReclaimedMaterialEvaluator computes them for one
v, q = result["volume"], result["quality"]
mean_quality = (v * q).sum(axis=1, keepdims=True) / v.sum(axis=1, keepdims=True)
f1 = np.sqrt((v * (q - mean_quality) ** 2).sum(axis=1) / v.sum(axis=1))
f2 = np.array(
    [
        np.std(get_ideal_stockpile_volumes(result["x"], row.sum(), x_min, x_max) - row)
        for row in v
    ]
)
best = np.argmin(f1)
print(
    f"F1 from {f1.min():.3f} to {f1.max():.3f}, "
    f"F2 from {f2.min():.2f} to {f2.max():.2f} m³"
)
print(
    f"lowest F1: input {best}, F2 {f2[best]:.2f} m³, "
    f"stacker positions {np.round(depositions[best], 1)}"
)
