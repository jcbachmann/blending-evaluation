# Demo Plant Simulator

A demo plant built with [`plant_simulator`](../../libraries/plant_simulator): simulates the material flow step by step, optionally
samples and evaluates the material with live plots (`--evaluate`) and renders the plant layout with Graphviz
(`--graph`).

```bash
uv run python -m demo_plant_simulator --max_steps 100
```
