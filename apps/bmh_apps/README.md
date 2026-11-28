# BMH Apps

Command line tools on top of `bmh`: the jMetal benchmark experiments, the comparison of simulation methods and of optimization runs
(`plot_fun`, `export_fun`, `plot_eaf`), and smaller studies such as the bulk density and the Chevron path.

## Configuration

Scripts that need machine specific locations read them from environment variables instead of hardcoded paths:

| Variable | Used by | Meaning |
|---|---|---|
| `BMH_BENCHMARK_PATH` | `bmh_apps.benchmark.optimize_deposition`, `bmh_apps.benchmark.optimize_deposition_simple` | Directory of the simulator benchmark (materials, depositions, simulators) |
| `BMH_EXPERIMENTS_PATH` | `bmh_apps.funvar.*` (`plot_fun`, `export_fun`, ...) | Root directory searched for experiment directories, so experiments can be given by id (e.g. `E1234abcd`) instead of a path |

## The jMetal benchmark stack (frozen)

`bmh_apps.benchmark` (`optimize_deposition`, `optimize_deposition_simple`, the Hydra configurations in `benchmark/conf` and the
`experiment_scripts`) and `bmh.optimization` (`HomogenizationProblem`, `DepositionOptimizer`) reproduce the benchmark experiments of
2021 and 2022: their deposition encoding, F2 relative to a sixth of the volume per slice, the full-speed Chevron as reference and point
drops. They are kept unchanged so that those results can be reproduced; new optimization work uses `bmh_ml` (continuous drops, the
integrated ideal stockpile, the scheduled Chevron and the current objectives). The Hydra configurations keep their names, also where two
of them are identical, because the stored results are named after them.

## Comparing simulation methods

`bmh_apps.simulator_comparison` runs the stockpile simulation methods on the same deposition patterns and shows the results in a
three.js viewer. [Its README](src/bmh_apps/simulator_comparison/README.md) describes how to generate and view the results.

## Comparing optimization runs

`plot_eaf` compares groups of independent optimization runs with empirical attainment functions (EAFs). Runs are grouped by their varying parameters, so for example the experiments with random and with preconditioned start populations can be given by id or path:

```shell
plot_eaf E1234abcd E5678cdef
```

It exports two plots: the best, median and worst attainment surface of each group and, for exactly two groups, the EAF difference. Use `--drop-columns` to reduce more than two objectives to two, `--compare A B` to select two of several groups (the group names are the parameters, e.g. `precondition=true`) `--intervals` to change the resolution of the difference and `--labels` to give the groups readable names in the legend, e.g. `--labels random preconditioned` (in the order of the legend, that is the order of `--compare` or otherwise alphabetical). If the groups have different numbers of runs, the first runs (by path) of both groups are compared.

