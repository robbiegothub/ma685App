"""Import shim for ``data/synthetic/generate.py`` (the generator lives with the data, by design).

    from ma685.io.synthetic import generate, inject_dirty, write_tables, generate_messy_extract

``generate(...)`` returns clean contract tables (``GeneratedTables``; ``.latent`` holds the hidden
per-ED-visit diagnosis structure for diagnostics). ``generate_messy_extract(out_dir, n_patients, seed,
mess_rate)`` writes the raw two-site extract + truth key of the same patients (docs/raw_sources.md).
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
generate_messy_extract = _gen.generate_messy_extract
GeneratedTables = _gen.GeneratedTables
DEFAULT_OUT = _gen.DEFAULT_OUT
DEFAULT_OUT_MESSY = _gen.DEFAULT_OUT_MESSY
INITIAL_ERROR_RATE = _gen.INITIAL_ERROR_RATE

__all__ = ["generate", "inject_dirty", "write_tables", "generate_messy_extract", "GeneratedTables", "DEFAULT_OUT",
           "DEFAULT_OUT_MESSY", "INITIAL_ERROR_RATE", "GENERATOR_PATH"]
