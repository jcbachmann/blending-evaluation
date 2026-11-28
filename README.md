# Blending Evaluation

[![CI](https://github.com/jcbachmann/blending-evaluation/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/jcbachmann/blending-evaluation/actions/workflows/ci.yml)
[![Docs](https://github.com/jcbachmann/blending-evaluation/actions/workflows/docs.yml/badge.svg?branch=master)](https://jcbachmann.github.io/blending-evaluation/)
[![codecov](https://codecov.io/gh/jcbachmann/blending-evaluation/graph/badge.svg)](https://codecov.io/gh/jcbachmann/blending-evaluation)
[![PyPI version](https://img.shields.io/pypi/v/bmh)](https://pypi.org/project/bmh/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A collection of Python libraries and apps for simulation, optimization and evaluation of bulk material homogenization (bmh) in blending
beds. The stockpile simulators themselves are C++, in [blending-simulation](https://github.com/jcbachmann/blending-simulation).

**Documentation: [jcbachmann.github.io/blending-evaluation](https://jcbachmann.github.io/blending-evaluation/)**, with guides, the
simulators explained and compared in a 3D viewer, and the API reference.

| Package | Contents | On PyPI |
|---|---|---|
| [`bmh`](libraries/bmh) | materials and depositions, simulators behind one interface, evaluation of the reclaimed material, optimization | yes |
| [`blending_simulator_lib`](libraries/blending_simulator_lib) | Python bindings of the C++ simulators | yes |
| [`bmh_jmetalpy_extensions`](libraries/bmh_jmetalpy_extensions) | extensions of jMetalPy used by `bmh` | yes |
| [`bmh_ml`](apps/bmh_ml) | surrogate models of the objectives: datasets, training, tracking, transfer tests | |
| [`bmh_apps`](apps/bmh_apps) | command line tools: benchmark experiments, comparisons of simulators and optimization runs | |
| [`plant_simulator`](libraries/plant_simulator), [`demo_plant_simulator`](apps/demo_plant_simulator) | simulation of a material handling plant and a demo plant | |
| [`data_explorer`](libraries/data_explorer), [`benchmark_explorer`](apps/benchmark_explorer), [`solution_explorer`](apps/solution_explorer) | GUI to browse benchmark results and optimization solutions | |

## Installation

Install the core library from PyPI:

```bash
pip install bmh
```

Wheels of the simulator bindings (`blending_simulator_lib`) are published for Python 3.12 to 3.14 on Linux, Windows and macOS.

## Usage

[Getting started](https://jcbachmann.github.io/blending-evaluation/getting-started.html) stacks and reclaims a first material and
evaluates the result, the [guides](https://jcbachmann.github.io/blending-evaluation/guides/index.html) go on from there. The same first example is in
[`example.ipynb`](example.ipynb) and, in short, in the [bmh README](libraries/bmh).

## Development

To set up the development environment, clone this repository and run:

```bash
uv sync --locked --all-extras --dev
```

This will create a virtual environment and install all packages in editable mode. The checks, the commit conventions and the release
procedure are described in [CONTRIBUTING.md](CONTRIBUTING.md), the changes of each release in [CHANGELOG.md](CHANGELOG.md).

## License

MIT, see [LICENSE](LICENSE).
