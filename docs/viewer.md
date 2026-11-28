# Simulator comparison

```{raw} html
<p style="margin: 1em 0 2em">
  <a href="viewer/index.html"
     style="display: inline-block; padding: 0.6em 1.2em; border-radius: 0.4em; font-weight: 600; text-decoration: none;
            background: var(--color-brand-primary); color: var(--color-background-primary)">Open the viewer</a>
</p>
```

The simulator comparison stacks the same depositions with seven simulation methods on the same bed and shows the results side by side: a
3D view of the stockpile over the stacking time, the reclaimed volume and quality, cross and long sections and a table of metrics. The site
build runs the whole comparison with the current code (`docs/scripts/make_viewer.py`), so the viewer shows the simulators of the current
master branch. The 3D view needs WebGL; without it the charts, the table and the findings still work.

## The setup

The comparison has its own bed, not the [standard bed](guides/standard-bed.md) of the guides (59 m by 20 m, 2,500 m³). Every run uses a
bed 60 m long and 20 m deep:

- The Chevron depositions build an ideal stockpile with an angle of repose of 45° that fills the bed: radius and height 10 m, a core from
  x = 10 m to 50 m, about 5,050 m³. Its toes, the lower edges of its slopes, reach the bed's ends and both of its sides.
- The single cone is stacked at one point in the middle of the bed, a cone of radius 10 m and about 1,050 m³ that reaches both sides of
  the bed.

The fast, lattice, cone and formula simulations hold the material at the bed's ends and sides like walls, which these piles reach; the
detailed simulation has no walls, and its material can roll beyond the bed (see
[Bed and coordinates](simulators/index.md#bed-and-coordinates)).

The material quality rises linearly from 0 to 1 over the 24 h of stacking, so the color of the material shows when it arrived (light blue
early, dark blue late). A reclaimer then cuts the pile at 45° from x = 0 towards x = 60 m in slices of 1 m; each slice has a volume and
a volume-weighted mean quality.

## Controls

Deposition
: A single cone in the middle of the bed, or Chevron depositions of 1, 5, 25, 100 or 500 layers along the core. The stacker stops at
  every turning point so that the pile is an ideal stockpile after every layer ([Stack along a Chevron path](guides/chevron.md)); one
  layer is just a start cone.

Pile ends
: For Chevron depositions of several layers: turning points fixed at the ends of the core, or shrinking ones that move inwards as the
  pile grows so that its toe stays in place.

Particle size
: 2 m, 1 m, 0.5 m or 0.25 m (0.125 to 64 particles per m³): the particle size of the particle methods and the grid of the cone and
  formula simulations. Mathematical and smooth do not depend on it.

Method
: One of the methods below. A greyed-out button means the method did not run for this deposition and particle size.

| Method | What it is | Depends on the particle size |
|---|---|---|
| Mathematical | Closed-form binning (`bmh`): every increment lands in the reclaim slice under the stacker. No stockpile geometry. | no |
| Smooth | Gaussian kernel (`bmh`): every increment is spread along x with σ = 5 m, then reclaimed vertically. No stockpile geometry. | no |
| Cone | C++ height grid (`blending_simulator_lib`): every drop forms a 45° cone over the pile, its apex solved so that it holds the volume of the drop. No particles. | grid cells |
| Formula | The cone simulation reduced to the stacker line in closed form (`blending_simulator_lib`). Needs all drops on one line along the bed, which every deposition here satisfies. No particles. | cells along the bed |
| Fast | C++ height grid of cubes (`blending_simulator_lib`): each cube falls to a lower neighbor column until none is lower. | particles |
| Lattice | C++ spheres on a hexagonal close-packed (HCP) lattice (`blending_simulator_lib`), compressed vertically to hold the volume of a 45° cone. | particles |
| Detailed | C++ discrete element method (`blending_simulator_lib`): spheres that collide, slide and roll until they rest. Expensive, so on this site it runs every deposition at 1 m and the single cone at 0.5 m only. | particles |

The [Simulators](simulators/index.md) section explains the five C++ simulators in detail.

## The 3D view and the charts

The 3D view shows every particle of the particle methods, colored by its quality, and the surface of the pile for the cone and formula
simulations. Mathematical and smooth have no geometry; they draw each reclaim slice as a 45° ridge holding its volume and colored by its
quality. The time slider shows the stockpile at any moment of the stacking, the reclaim face removes what a 45° reclaimer has taken up to
a position, and the cut at z opens the pile across the bed.

The charts "Input: material quality" and "Input: stacker position" show the deposition over the stacking time, with the time slider as
a dashed line. The output charts show the reclaimed volume and quality per 1 m slice, the cross section at x = 30 m and the long section
along the ridge at z = 10 m, the line of the pile's highest points.

## The metrics

The table lists one metric for every method and particle size of the selected deposition; select a value to show that run.

F1 quality σ
: The volume-weighted standard deviation of the reclaimed quality over the slices, as `bmh` computes it (an absolute value, not the
  ratio to a reference deposition). Lower is better blended.

F2 volume σ
: The standard deviation of the slice volumes from those of the ideal stockpile in m³, for Chevron depositions only. Lower means a pile
  closer to the ideal shape, which a reclaimer can take at a steady volume flow.

Repose angle
: The angle of the cone with the same height and volume profile as the simulated single cone, always from the single cone deposition.

Ridge σ
: The standard deviation of the ridge height along the core at the end of every layer, averaged over the layers; zero for a level ridge.

Runtime
: Wall-clock time of stacking and reclaiming, including the height map snapshots for the time slider, on one core of the machine that
  built the site with other runs in parallel: a rough guide only.

Below the table, the findings summarize what the comparison shows. They are written by hand from the results
(`apps/bmh_apps/src/bmh_apps/simulator_comparison/viewer/notes.json`) and checked whenever a simulator or a scenario changes.

## Running it locally

From the repository root, with the environment of the documentation (`uv sync --locked --all-extras --dev --group docs`):

```shell
uv run python docs/scripts/make_viewer.py --jobs 4
python -m http.server 8000 --directory docs/_generated/extra/viewer
```

Then open <http://localhost:8000/>. Browsers block the data requests of a page opened as a `file://` URL, so it needs the web server. The
time of a full run depends on the machine, about half an hour on 4 cores, most of it the detailed simulation;
`uv run python docs/scripts/make_viewer.py --no-detailed` leaves it out and takes a few minutes.
`apps/bmh_apps/src/bmh_apps/simulator_comparison/README.md` describes the output and the single runs.
