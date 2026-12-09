# hb-cython-framework

Augmented Pure Python testing and build tooling for hummingbot sub-packages.

## Overview

Provides the test framework and build configuration for progressive Cython migration in hummingbot. Enables modules to run as plain Python while optionally compiling to native C extensions via Cython.

## Features

- `CythonTestCase` — tests 4 module variants (augmented, pure Python, compiled, pure Cython)
- `@cython_test_implementations()` decorator for variant parametrization
- Pre-commit hook for `.pyx` symlink management
- hatch-cython build integration
- AST-based refactoring rules (via refactor-applications) for automated conversion

## Installation

```bash
pixi install
```

## Usage

```python
from cython_framework.testing import CythonTestCase, cython_test_implementations

class TestMyModule(CythonTestCase):
    MODULE_PATH = "my_package.my_module"
    MODULE_NAME = "my_module"

    @cython_test_implementations()
    def test_function(self, module, implementation):
        result = module.my_function(42)
        self.assertEqual(result, expected)
```

## Using as an external compile tool

Other hb-* packages can run this repo as a standalone tool to compile their
augmented pure-Python modules, with no build-time dependency or import on the
consumer side.

```bash
hb-cython-compile --root /path/to/consumer [--paths pkg_dir]... [--dry-run] [--verbose]
# or: python -m cython_framework.compile_cli ...
# or, from this repo: pixi run compile-augmented --root /path/to/consumer
```

- **Inputs**: every `.py` under `--root` (or the `--paths` given, relative to the root)
  whose header carries the pragma `# cython: augmented_pure_python=True`. Files without
  it, `__pure_python__`/`__pure_cython__` variants, dot-directories and paths that are
  not importable module names are skipped.
- **Outputs**: `.so` (`.pyd` on Windows) and `.c` files written next to each source.
  Artifact paths are printed one per line. `--dry-run` instead lists the source
  modules that would be compiled. Exit codes: 0 success, 1 compile failure (partial
  artifacts from that run are removed), 2 usage error.
- **Env var**: the CLI ignores `HB_COMPILE_AUGMENTED`; running it is the opt-in. The
  variable only gates the hatch build hook (default OFF).
- **Pure-Python fallback**: the `.py` sources are never modified, so without the
  compiled artifacts (or if you do not run the tool) the modules import and run as
  plain Python.
- **Publish** to the shared Hummingbot local channel. `publish-local` writes to
  `../conda-channel`, i.e. a `conda-channel` directory next to this checkout
  (the sibling of the repo directory):

```bash
pixi run -e release publish-local
```

- **Install as a global tool** (set `CHANNEL` to the absolute path of that
  `conda-channel` directory, e.g. `$(realpath ../conda-channel)` from the checkout):

```bash
CHANNEL="$(realpath ../conda-channel)"
pixi global install -c "file://$CHANNEL" -c conda-forge hb-cython-framework
```

- **Or in a consumer**: add the channel `file://<absolute path to conda-channel>`
  to a dedicated tool feature/env (not the default env), pinned `hb-cython-framework ==0.1.1`.

## Development

```bash
pixi run check         # lint + format + test
pixi run test          # run all tests
pixi run test-compile  # build + test compiled extensions
pixi run cython-convert-dry <src>  # preview cython annotations
```

## License

Apache-2.0 — see [LICENSE](LICENSE)
