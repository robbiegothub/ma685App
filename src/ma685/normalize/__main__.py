"""python -m ma685.normalize suggest-columns <raw dir> [--out config/column_map.yaml]
   python -m ma685.normalize run <raw dir> --out <run dir> [--column-map PATH] [--auto-confirm] [--truth DIR]
"""
from __future__ import annotations

import argparse
import sys


def main(argv=None) -> int:
    from . import normalize_extract, score_against_truth, write_column_map_proposals
    from .config import COLUMN_MAP_PATH

    ap = argparse.ArgumentParser(prog="python -m ma685.normalize")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("suggest-columns", help="write column-map proposals (status proposed) for a raw extract")
    s.add_argument("raw_dir")
    s.add_argument("--out", default=str(COLUMN_MAP_PATH))
    s.add_argument("--auto-confirm", action="store_true", help="synthetic/demo ONLY")
    r = sub.add_parser("run", help="normalize a raw extract and write provenance, review queue and report")
    r.add_argument("raw_dir")
    r.add_argument("--out", required=True)
    r.add_argument("--column-map", default=None)
    r.add_argument("--auto-confirm", action="store_true", help="synthetic/demo ONLY")
    r.add_argument("--date-format-hint", choices=["MDY", "DMY"], default=None)
    r.add_argument("--truth", default=None, help="truth/ folder of a messy synthetic extract (evaluation only)")
    a = ap.parse_args(argv)
    if a.cmd == "suggest-columns":
        p = write_column_map_proposals(a.raw_dir, a.out, auto_confirm=a.auto_confirm)
        print(f"wrote {p}; review it and set status: confirmed")
        return 0
    load = normalize_extract(a.raw_dir, a.column_map, a.date_format_hint, auto_confirm=a.auto_confirm)
    if a.truth:
        res = score_against_truth(load, a.truth)
        print({k: v for k, v in res.items() if not isinstance(v, (dict, list))})
    paths = load.write(a.out)
    print({k: str(v) for k, v in paths.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
