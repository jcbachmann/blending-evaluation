# Changelog

Changes of the packages in this repository, newest first. All packages share one version; `bmh`, `bmh_jmetalpy_extensions` and
`blending_simulator_lib` are published on PyPI. Releases up to 2026.2.1 are described in the
[GitHub releases](https://github.com/jcbachmann/blending-evaluation/releases).

## 2026.2.2 (2026-11-28)

### Fixed

- `bmh_ml`: `StopEncoding.encode` puts a stop that merges short moves at the time-weighted mean position of what it merges instead of at
  the end of the move, so encoded Chevrons with shrinking turning points no longer lose material at the outer ends of the pile.

### Changed

- Every package is type checked with mypy, and the type errors it found are fixed without changing results.
- The Windows wheels of `blending_simulator_lib` bundle the Visual C++ runtime they need (built with cibuildwheel 4).
- The distributions on PyPI carry PEP 740 attestations, and every release file has a build provenance attestation
  (`gh attestation verify <file> --repo jcbachmann/blending-evaluation`).
- Tested on Python 3.14 as well as 3.12.
- Package metadata: descriptions of every package and a link to the issues.
- Development: tornado 6.6.1 in the lock file (security fix).
