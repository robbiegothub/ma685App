"""Command-line entry point: python -m ma685 <command>."""
from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="ma685")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("export-contract", help="regenerate docs/data_contract.md from the spec")
    s = sub.add_parser("serve", help="run the HTTP API (uvicorn)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--mock", action="store_true", help="serve fixtures (same as MA685_MOCK=1)")
    sub.add_parser("export-schemas", help="write docs/api_schemas/*.json from the API models")
    sc = sub.add_parser("suggest-columns", help="propose raw-column -> contract mappings for a raw extract "
                                                "(writes config/column_map.yaml proposals for human review)")
    sc.add_argument("raw_dir")
    sc.add_argument("--out", default="config/column_map.yaml")
    t = sub.add_parser("train", help="features -> nested CV -> final models -> run folder (runs/<id>)")
    t.add_argument("--source", default="synthetic", help="synthetic | real | mimic_demo")
    t.add_argument("--dirty", action="store_true", help="synthetic only: inject rough-data problems")
    t.add_argument("--n-patients", type=int, default=None, help="synthetic only (generated in memory)")
    t.add_argument("--tasks", nargs="*", default=None)
    t.add_argument("--models", nargs="*", default=None)
    t.add_argument("--quick", action="store_true", help="few folds/iterations, for smoke tests")
    t.add_argument("--tag", default=None)
    t.add_argument("--variants", nargs="*", default=None,
                   help="dx_check data variants, e.g. clean messy (messy = normalized messy extract)")
    t.add_argument("--messy-path", default=None,
                   help="messy raw extract dir (default: data/synthetic/output_messy)")
    args = p.parse_args(argv)

    if args.cmd == "export-contract":
        from .contract import docgen
        print(f"wrote {docgen.write()}")
    elif args.cmd == "serve":
        import os

        import uvicorn

        if args.mock:
            os.environ["MA685_MOCK"] = "1"
        from .api.app import app  # module-level app, built once at import (reads MA685_MOCK)
        uvicorn.run(app, host=args.host, port=args.port)
    elif args.cmd == "export-schemas":
        from .api.app import write_schemas
        for path in write_schemas():
            print(f"wrote {path}")
    elif args.cmd == "suggest-columns":
        from .normalize import write_column_map_proposals
        path = write_column_map_proposals(args.raw_dir, args.out)
        print(f"wrote proposals to {path or args.out}: review them and set status: confirmed before loading")
    elif args.cmd == "train":
        from .train import run
        kw = {}
        if args.dirty:
            kw["dirty"] = True
        if args.n_patients:
            kw["n_patients"] = args.n_patients
        extra = {}
        if args.variants:
            extra["variants"] = args.variants
        if args.messy_path:
            extra["messy_source"] = args.messy_path
        run(source=args.source, tasks=args.tasks, models=args.models, quick=args.quick, tag=args.tag,
            load_kwargs=kw, **extra)


if __name__ == "__main__":
    main()
