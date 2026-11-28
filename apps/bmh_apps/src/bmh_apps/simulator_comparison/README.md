# Simulator comparison

Compares the stockpile simulation methods (`METHODS` in `scenarios.py`): the five simulators Fast, Lattice (method key `hcp`), Cone,
Formula and Detailed, and the two models without stockpile geometry Mathematical and Smooth, on the same 60 m x 20 m bed, using a single
cone and Chevrons of 1 to 500 layers (`PATTERNS`) and four particle sizes (`RESOLUTIONS`). `viewer/` holds a three.js page with a 3D view
of each run over the stacking time, comparison charts and a metrics table; `viewer/vendor/` holds the three.js files it loads (see its
README).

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
* `<out>/runs/<pattern>/<resolution>/<method>.particles.txt`: particles of `fast`, `hcp` (Lattice) and `detailed`, as base64 text
* `<out>/index.json`: the list of runs and the state of each one (done, failed, timeout)

The detailed method (the discrete element method of the simulator from 2026.3 on) is the slow part, so it only runs for the combinations
in `DETAILED_RUNS`. With 2 threads per run and other runs in parallel, it took about 1.5 to 7 minutes per pattern with 1 m particles, about
14 minutes for the cone with 0.5 m particles and about 20 minutes per Chevron with 0.5 m particles; these times depend on the machine. Each
detailed run uses `DETAILED_THREADS` threads (fewer if `--jobs` is smaller) and counts as that many of the `--jobs`: with more threads than
cores its threads wait for each other and it slows down many times over, so pass at most the number of cores. Runs that exceed `--timeout`
(default 3 h) are killed.

Useful variations:

```shell
# Without the detailed simulation (all other methods)
uv run python -m bmh_apps.simulator_comparison.run_comparison all --out workdir/simulator-comparison --methods mathematical smooth cone formula fast hcp
# A single run, e.g. to debug a method (--threads sets the threads of a detailed run)
uv run python -m bmh_apps.simulator_comparison.run_comparison one --out workdir/simulator-comparison --pattern cone --resolution mid --method hcp
# Rebuild index.json from the run files that exist, e.g. after single runs or an interrupted "all"
uv run python -m bmh_apps.simulator_comparison.run_comparison index --out workdir/simulator-comparison
```

`all` keeps the states of earlier runs in `index.json`, so you can run it once per subset of methods into the same directory.

## Viewing the results

The viewer loads `index.json`, `notes.json`, `vendor/` and `runs/...` from paths relative to `index.html` and nothing from other sites.
So copy the viewer into the output directory and serve it over HTTP. Opened as a `file://` URL, the browser blocks the requests.

```shell
cp -r apps/bmh_apps/src/bmh_apps/simulator_comparison/viewer/{index.html,notes.json,vendor} workdir/simulator-comparison/
python -m http.server 8000 --directory workdir/simulator-comparison
```

Then open http://localhost:8000/. Copy the viewer again after changing it here.

`notes.json` holds the findings shown below the charts. It is written by hand from the results, not generated, so check it against new
results after changing a simulator or a scenario. Its field `simulator_version` names the simulator release
(`blending_simulator_lib.simulator_version`) whose results the findings were checked against: `docs/scripts/make_viewer.py`, which builds
the viewer for the documentation site (`--no-detailed` leaves out the detailed simulation there), exits with an error when another release
is installed, until the findings are checked again and the field is updated.

The particles are stored as base64 text, not as binary files, so that the directory can also be published
on web hosts that serve no binary files. For that, publish `index.html` as the page and everything else as supporting files at the same
relative paths.
