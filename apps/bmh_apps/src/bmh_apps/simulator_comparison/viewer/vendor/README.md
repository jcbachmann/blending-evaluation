# Vendored three.js

The viewer loads three.js from here instead of a CDN, so that the page makes no requests to third parties.

* Source: the npm package `three` 0.160.0, https://registry.npmjs.org/three/-/three-0.160.0.tgz
  (sha512 `DLU8lc0zNIPkM7rH5/e1Ks1Z8tWCGRq6g8mPowdDJpw1CFBJMU7UoJjC6PefXW7z//SSl0b2+GCw14LB+uDhng==`, as listed by the registry)
* Files, unchanged: `build/three.module.min.js` (self-contained, the `three` entry of the import map in `../index.html`) and
  `examples/jsm/controls/OrbitControls.js` (imports from `three`)
* License: MIT, copyright 2010-2023 three.js authors, see `LICENSE` (the package's license file)

To update, download the tarball of the new version from the npm registry, check its checksum against the registry's `dist.integrity`, copy the
same two files and the license here, and update the source above.
