# Blending Evaluation

[![CI](https://img.shields.io/github/actions/workflow/status/jcbachmann/blending-evaluation/ci.yml?branch=master&label=CI)](https://github.com/jcbachmann/blending-evaluation/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/jcbachmann/blending-evaluation/graph/badge.svg)](https://codecov.io/gh/jcbachmann/blending-evaluation)
[![PyPI version](https://img.shields.io/pypi/v/bmh)](https://pypi.org/project/bmh/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A collection of Python libraries and apps for simulation, optimization and evaluation of bulk material homogenization (bmh).

## Installation

Install the core library from PyPI:

```bash
pip install bmh
```

Wheels of the simulator bindings (`blending_simulator_lib`) are published for Python 3.12 to 3.14 on Linux, Windows and macOS.

## Usage

See `example.ipynb` for a demonstration of how to use the simulation module.

## Development

To set up the development environment, clone this repository and run:

```bash
uv sync --locked --all-extras --dev
```

This will create a virtual environment and install all packages in editable mode. The checks, the commit conventions and the release
procedure are described in [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT, see [LICENSE](LICENSE).
