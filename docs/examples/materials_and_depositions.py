"""Build materials and depositions from data frames and from plain lists.

Combines them and saves them as files.
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from bmh.benchmark.material_deposition import (
    Deposition,
    Material,
    MaterialDeposition,
    read_data_file,
    write_data_file,
)
from bmh.helpers import simple

hour = 3600.0

# A material: one row per portion with its time, its volume and any number of
# parameters (here two)
material = Material.from_data(
    pd.DataFrame(
        {
            "timestamp": [0.0, 6 * hour, 12 * hour, 18 * hour, 24 * hour],
            "volume": [500.0, 500.0, 500.0, 500.0, 500.0],
            "quality": [42.0, 51.0, 38.0, 55.0, 44.0],
            "moisture": [6.1, 5.4, 7.0, 5.9, 6.3],
        }
    )
)
print("parameter columns:", sorted(material.get_parameter_columns()))
print("total volume:", material.get_volume())

# A deposition: stacker positions x (along the bed) and z (across it) at times,
# linear in between, on a bed of 59 m by 20 m. reclaim_x_per_s is the reclaimer's
# speed along the bed; it turns reclaimer positions into the timestamps of the
# reclaimed material.
deposition = Deposition.from_data(
    pd.DataFrame(
        {
            "timestamp": [0.0, 8 * hour, 16 * hour, 24 * hour],
            "x": [10.0, 49.0, 10.0, 49.0],
            "z": [10.0, 10.0, 10.0, 10.0],
        }
    ),
    bed_size_x=59,
    bed_size_z=20,
    reclaim_x_per_s=59 / (24 * hour),
)

# The combination is what a simulator stacks. drops() shows the material as the
# simulator receives it on a grid of 1 m cells: one drop for every cell the stacker
# crosses while a portion flows.
material_deposition = MaterialDeposition(material, deposition)
drops = material_deposition.drops(1.0, 1.0)
print(f"{len(drops)} drops, {drops['volume'].sum():.0f} m³")
print(drops.head())

# The same in short from plain lists: equal portions and evenly spaced stacker
# positions over one day (bmh.helpers.simple)
quality = np.array([42.0, 51.0, 38.0, 55.0, 44.0])
material = simple.generate_material(quality, total_volume=2500)
deposition = simple.generate_deposition(
    [10.0, 49.0, 10.0, 49.0], bed_size_x=59, bed_size_z=20
)
print(material.data)
print(deposition.data)
print(f"reclaimer speed: {deposition.meta.reclaim_x_per_s * hour:.3f} m/h")

# Materials and depositions are stored as tab-separated files
with tempfile.TemporaryDirectory() as directory:
    path = str(Path(directory) / "material.csv")
    write_data_file(material.data, path)
    loaded = Material.from_data(read_data_file(path))
    print("read back the same material:", loaded.data.equals(material.data))
