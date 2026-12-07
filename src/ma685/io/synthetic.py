"""Import shim for ``data/synthetic/generate.py`` (the generator lives with the data, by design).

    from ma685.io.synthetic import generate, inject_dirty, write_tables
"""
from __future__ import annotations

import importlib.util
import sys

from .. import REPO_ROOT

GENERATOR_PATH = REPO_ROOT / "data" / "synthetic" / "generate.py"
_MODULE_NAME = "ma685_synthetic_generate"


def _load():
    if _MODULE_NAME in sys.modules:
        return sys.modules[_MODULE_NAME]
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, GENERATOR_PATH)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise ImportError(f"cannot load synthetic generator from {GENERATOR_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE_NAME] = mod
    spec.loader.exec_module(mod)
    return mod


_gen = _load()
generate = _gen.generate
inject_dirty = _gen.inject_dirty
write_tables = _gen.write_tables
GeneratedTables = _gen.GeneratedTables
DEFAULT_OUT = _gen.DEFAULT_OUT

__all__ = ["generate", "inject_dirty", "write_tables", "GeneratedTables", "DEFAULT_OUT", "GENERATOR_PATH"]
