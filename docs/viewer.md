# Simulator comparison

The simulator comparison stacks the same depositions with seven simulation methods on the same bed and shows the results side by side: a
3D view of the stockpile over the stacking time, the reclaimed volume and quality, cross and long sections and a table of metrics. The site
build runs the whole comparison with the current code (`docs/scripts/make_viewer.py`), so the viewer always shows the simulators of this
release.

```{raw} html
<p style="margin: 1.5em 0">
  <a href="viewer/index.html" target="_blank" rel="noopener"
     style="display: inline-block; padding: 0.6em 1.2em; border-radius: 0.4em; font-weight: 600; text-decoration: none;
            background: var(--color-brand-primary); color: var(--color-background-primary)">Open the viewer on its own page</a>
</p>
<iframe src="viewer/index.html" title="Stockpile simulator comparison" loading="lazy"
        style="display: block; width: 100%; height: 85vh; min-height: 640px; border: 1px solid var(--color-background-border); border-radius: 0.4em"></iframe>
```

The embedded view is narrow; on its own page the 3D view and the fact sheet sit side by side and the charts in two columns. The 3D view
needs WebGL; without it the charts, the table and the findings still work.

## The setup

Every run uses a bed 60 m long and 20 m deep, so that an ideal stockpile with an angle of repose of 45° is 10 m high and 20 m wide. The
material quality rises linearly from 0 to 1 over the 24 h of stacking, so the color of the material shows when it arrived (light blue
early, dark blue late). A reclaimer then cuts the pile at 45° from x = 0 towards x = 60 m in slices of 1 m; each slice has a volume and
a volume-weighted mean quality.

## Controls

Deposition
: The stacking pattern: one cone in the middle of the bed, or chevrons of 1, 5, 25, 100 or 500 layers along the core of the bed
  (x = 10 m to 50 m). The chevron schedule stops the stacker at every turning point so that the pile is an ideal stockpile after every
  layer; one layer is just a start cone.

Pile ends
: For chevrons of several layers: turning points that stay at the ends of the core, or ones that move inwards as the pile grows so that
  its toe stays in place.

Particle size
: 2 m, 1 m, 0.5 m or 0.25 m (0.125 to 64 particles per m³). It sets the particle size of the particle methods and the grid of the cone
  and formula simulations. Mathematical and smooth do not depend on it.

Method
: The simulation method, see the table below. A greyed-out button means the method did not run for this deposition and particle size.

| Method | What it is | Depends on the particle size |
|---|---|---|
| Mathematical | Closed-form binning (`bmh`): every increment lands in the reclaim slice under the stacker. No stockpile geometry. | no |
| Smooth | Gaussian kernel (`bmh`): every increment is spread along x with σ = 5 m, then reclaimed vertically. No stockpile geometry. | no |
| Cone | C++ height grid (`blending_simulator_lib`): every drop forms a 45° cone over the pile, its apex solved so that it holds the volume of the drop. No particles. | grid cells |
| Formula | The cone simulation reduced to the stacker line in closed form (`blending_simulator_lib`). Needs all drops on one line along the bed, which every pattern here satisfies. No particles. | cells along the bed |
| Fast | C++ height grid of cubes (`blending_simulator_lib`): each cube falls to a lower neighbor column until none is lower. | particles |
| HCP lattice | C++ hexagonal close-packed spheres (`blending_simulator_lib`), compressed vertically to hold the volume of a 45° cone. | particles |
| Detailed | C++ discrete element method (`blending_simulator_lib`): spheres that collide, slide and roll until they rest. Expensive, so on this site it runs every pattern at 1 m and the cone at 0.5 m only. | particles |

## The 3D view

Drag to rotate, scroll to zoom, drag with the right mouse button to pan. The particle methods show every particle, colored by its
quality; cone and formula show the surface of the pile; mathematical and smooth have no geometry and draw each reclaim slice as a 45° ridge
holding its volume and colored by its quality.

Time slider and Play
: The stockpile at any moment of the stacking, with the stacker as a marker; Play runs the 24 h in 20 s. The particle methods show
  exactly the particles stacked so far, the other methods the latest stored snapshot (32 evenly spaced times plus the ends of up to 32
  layers).

Reclaim face at x
: Removes everything a 45° reclaimer has taken up to that position, so the face shows the layers the reclaimer cuts through.

Cut at z
: Removes the near side of the pile up to that depth, to look inside.

## The charts

Input: material quality and stacker position
: The deposition over the stacking time: the quality ramp and the stacker position x. The dashed line marks the time slider.

Output: reclaimed volume
: The volume of every 1 m slice of the selected method, for chevrons against the slices of the ideal stockpile (dashed).

Output: reclaimed quality
: The volume-weighted quality of every slice, for all methods at the selected particle size; the selected method is drawn bold.

Cross section at x = 30 m and long section at z = 10 m
: The pile height across the bed and along its center line (the ridge) at the time of the slider, for all methods with a geometry.

Hover over a chart to read the values of every series.

## The metrics

The table lists one metric for every method and particle size of the selected deposition; select a value to show that run.

F1 quality σ
: The volume-weighted standard deviation of the reclaimed quality over the slices. Lower is better blended.

F2 volume σ
: The standard deviation of the slice volumes from those of the ideal stockpile in m³, for chevrons only. Lower means a pile closer to
  the ideal shape, which a reclaimer can take at a steady volume flow.

Repose angle
: The angle of the cone with the same height and volume profile as the simulated cone deposition, always from the cone pattern.

Ridge σ
: The standard deviation of the ridge height along the core at the end of every layer, averaged over the layers; zero for a level ridge.

Runtime
: Wall-clock time of stacking and reclaiming, including the height map snapshots for the time slider, on one core of the machine that
  built the site with other runs in parallel: a rough guide only.

Below the table, the findings summarize what the comparison shows. They are written by hand from the results
(`apps/bmh_apps/src/bmh_apps/simulator_comparison/viewer/notes.json`) and checked whenever a simulator or a scenario changes.

## Running it locally

From the repository root, with the environment of the repository (`uv sync --locked --all-packages --dev`):

```shell
uv run python docs/scripts/make_viewer.py --jobs 4
python -m http.server 8000 --directory docs/_generated/extra/viewer
```

Then open <http://localhost:8000/>. Browsers block the data requests of a page opened as a `file://` URL, so it needs the web server. A
full run takes about 15 minutes on 4 cores, most of it in the detailed simulation; `--methods mathematical smooth cone formula fast hcp`
leaves it out and takes a few minutes. `apps/bmh_apps/src/bmh_apps/simulator_comparison/README.md` describes the output and the single runs.
