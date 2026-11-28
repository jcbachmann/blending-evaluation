# Simulator comparison

Compares the stockpile simulation methods (`METHODS` in `scenarios.py`: mathematical, smooth, cone, formula, fast, HCP lattice, detailed)
on the same 60 m x 20 m bed, using a cone and chevrons of 1 to 500 layers (`PATTERNS`) and four particle sizes (`RESOLUTIONS`). `viewer/`
holds a three.js page with a 3D view of each run over the stacking time, comparison charts and a metrics table.

Mathematical and smooth have no stockpile geometry and run once. Cone and formula have no particles but a height grid of about the
particle size, so they run at every resolution and store height map snapshots for the time slider. The formula simulation needs every
drop on one line along the bed and no circular bed; every pattern stacks at z = 10 m (`tests/test_chevron.py` checks it), so it runs on
all of them.

## Generating the results

From the repository root:

```shell
uv run python -m bmh_apps.simulator_comparison.run_comparison all --out workdir/simulator-comparison --jobs $(nproc)
```

`all` runs every combination, each in its own process. It writes:

* `<out>/runs/<pattern>/input.json`: the deposition (time, stacker position, volume and quality)
* `<out>/runs/<pattern>/<resolution>/<method>.json`: reclaimed curves, metrics and snapshots for the time slider
* `<out>/runs/<pattern>/<resolution>/<method>.particles.txt`: particles of `fast`, `hcp` and `detailed`, as base64 text
* `<out>/index.json`: the list of runs and the state of each one (done, failed, timeout)

The detailed method (the discrete element method of the simulator from 2026.3 on) takes up to 2 minutes per pattern with 1 m particles and
4 (cone) to 25 minutes (chevrons) with 0.5 m particles, so it only runs for the combinations in `DETAILED_RUNS`. Each detailed run uses
`DETAILED_THREADS` threads and counts as that many of the `--jobs`: with more threads than cores its threads wait for each other and it
slows down many times over, so pass at most the number of cores. Runs that exceed `--timeout` (default 3 h) are killed.

Useful variations:

```shell
# Without the detailed simulation
uv run python -m bmh_apps.simulator_comparison.run_comparison all --out workdir/simulator-comparison --methods mathematical smooth cone formula fast hcp
# A single run, e.g. to debug a method
uv run python -m bmh_apps.simulator_comparison.run_comparison one --out workdir/simulator-comparison --pattern cone --resolution mid --method hcp
# Rebuild index.json from the run files that exist, e.g. after single runs or an interrupted "all"
uv run python -m bmh_apps.simulator_comparison.run_comparison index --out workdir/simulator-comparison
```

`all` keeps the states of earlier runs in `index.json`, so you can run it once per subset of methods into the same directory.

## Viewing the results

The viewer loads `index.json`, `notes.json` and `runs/...` from paths relative to `index.html`. So copy the viewer into the output
directory and serve it over HTTP. Opened as a `file://` URL, the browser blocks the requests.

```shell
cp apps/bmh_apps/src/bmh_apps/simulator_comparison/viewer/{index.html,notes.json} workdir/simulator-comparison/
python -m http.server 8000 --directory workdir/simulator-comparison
```

Then open http://localhost:8000/. Copy the viewer again after changing it here.

`notes.json` holds the findings shown below the charts. It is written by hand from the results, not generated, so check it against new
results after changing a simulator or a scenario.

The particles are stored as base64 text, not as binary files, so that the directory can also be published
on web hosts that serve no binary files. For that, publish `index.html` as the page and everything else as supporting files at the same
relative paths.
