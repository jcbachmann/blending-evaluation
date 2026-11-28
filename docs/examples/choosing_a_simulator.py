"""Stack and reclaim the same material and deposition with each simulator.

Compares F1, F2 and the time of the simulators of BslBlendingSimulator.
"""

import time

import numpy as np
from bmh.helpers import simple
from bmh.helpers.reclaimed_material_evaluator import ReclaimedMaterialEvaluator
from bmh.simulation.bsl_blending_simulator import (
    BslBlendingSimulator,
    get_simulator_version,
)

bed_size_x, bed_size_z = 59, 20
x_min, x_max = 0.5 * bed_size_z, bed_size_x - 0.5 * bed_size_z
rng = np.random.default_rng(1)
material_deposition = simple.generate_material_deposition(
    quality=list(45 + 6 * rng.standard_normal(20)),
    total_volume=2500,
    x_position=[x_min if i % 2 == 0 else x_max for i in range(20)],
    bed_size_x=bed_size_x,
    bed_size_z=bed_size_z,
)
print("simulator release:", get_simulator_version())


def evaluate(simulator: BslBlendingSimulator) -> tuple[float, float, float]:
    """F1 and F2 of the reclaimed material and the time of stacking and reclaiming.

    The time is in seconds.
    """
    start = time.perf_counter()
    reclaimed = simulator.stack_reclaim(material_deposition)
    seconds = time.perf_counter() - start
    evaluator = ReclaimedMaterialEvaluator(reclaimed, x_min=x_min, x_max=x_max)
    return (
        evaluator.get_single_parameter_stdev("quality"),
        evaluator.get_volume_stdev(),
        seconds,
    )


# One simulator at a time: the fast simulator is the default, the others are chosen
# with a flag. ppm3 (particles per cubic meter) sets the resolution: particles,
# lattice columns or grid cells of about ppm3 ** (-1 / 3) m.
for ppm3 in (1.0, 8.0):
    for name, flags in [
        ("fast", {}),
        ("lattice", {"lattice": True}),
        ("cone", {"cone": True}),
        ("formula", {"formula": True}),
    ]:
        simulator = BslBlendingSimulator(
            bed_size_x, bed_size_z, ppm3=ppm3, seed=7, **flags
        )
        f1, f2, seconds = evaluate(simulator)
        print(
            f"ppm3 {ppm3:3.0f}  {name:8s} F1 {f1:5.3f}  F2 {f2:6.2f} m³  "
            f"{1000 * seconds:7.1f} ms  drop grid {simulator.drop_grid()}"
        )

# The fast simulator draws random numbers: the same seed gives the same result,
# no seed a different one every time
same = [
    evaluate(BslBlendingSimulator(bed_size_x, bed_size_z, seed=7))[:2] for _ in range(2)
]
unseeded = [
    evaluate(BslBlendingSimulator(bed_size_x, bed_size_z))[:2] for _ in range(2)
]
print("seed 7 twice:", same)
print("no seed twice:", unseeded)

# The height map of the stockpile after stacking (rows along z, cells of the
# simulator's resolution), here of the cone simulator
simulator = BslBlendingSimulator(bed_size_x, bed_size_z, cone=True)
for _, drop in material_deposition.drops(*simulator.drop_grid()).iterrows():
    simulator.stack(
        drop["timestamp"], drop["x"], drop["z"], drop["volume"], [drop["quality"]]
    )
heights = np.array(simulator.get_heights())
print(f"height map {heights.shape}, highest point {heights.max():.2f} m")
