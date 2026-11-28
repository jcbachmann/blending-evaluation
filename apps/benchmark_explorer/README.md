# Benchmark Explorer

Compares evaluations of the simulator benchmark with a standard evaluation: every material and deposition of the standard is listed in the
[`data_explorer`](../../libraries/data_explorer) GUI with the correlation of each evaluation's results to the standard's.

```bash
uv run python -m benchmark_explorer.simulator_benchmark_explorer --standard <standard evaluation> <evaluation> [<evaluation> ...]
```
