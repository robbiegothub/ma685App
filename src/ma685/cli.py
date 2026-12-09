"""Command-line entry point: python -m ma685 <command>."""
from __future__ import annotations

import argparse
from pathlib import Path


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
    cd = sub.add_parser("check-data", help="one flat CSV: propose config/flat_map.yaml and report what it supports")
    cd.add_argument("csv")
    cd.add_argument("--map", default=None, help="flat map YAML (default config/flat_map.yaml; written if missing)")
    cd.add_argument("--repropose", action="store_true", help="overwrite an existing flat map with fresh proposals")
    cd.add_argument("--auto-confirm", action="store_true", help="SYNTHETIC data only: confirm every proposal")
    sf = sub.add_parser("split-flat", help="one flat CSV + confirmed flat map -> raw extract dir + column map")
    sf.add_argument("csv")
    sf.add_argument("--out", required=True, help="output dir (e.g. data/external/<name>; gitignored)")
    sf.add_argument("--map", default=None)
    sf.add_argument("--auto-confirm", action="store_true", help="SYNTHETIC data only")
    t = sub.add_parser("train", help="features -> nested CV -> final models -> run folder (runs/<id>)")
    t.add_argument("--source", default="synthetic", help="synthetic | raw | real | mimic_demo")
    t.add_argument("--path", default=None, help="source=raw: the raw extract dir (e.g. split-flat --out)")
    t.add_argument("--column-map", default=None, help="source=raw/real: column map YAML (split-flat writes one)")
    t.add_argument("--date-format-hint", choices=["MDY", "DMY"], default=None)
    t.add_argument("--synthetic", action="store_true",
                   help="declare the raw data synthetic: the run is labelled 'synthetic_external' and may be bundled "
                        "for the deployed app. NEVER for real patient data")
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
    elif args.cmd in ("check-data", "split-flat"):
        from .normalize import flat as F
        fmap = Path(args.map) if args.map else F.FLAT_MAP_PATH
        if args.cmd == "check-data":
            if args.repropose or not fmap.exists():
                F.write_flat_map(args.csv, fmap, auto_confirm=args.auto_confirm)
                print(f"wrote proposals to {fmap}: review every column and set status: confirmed")
            import yaml
            m = yaml.safe_load(fmap.read_text(encoding="utf-8"))
            print(F.format_check(F.check_flat(args.csv, m)))
        else:
            res = F.split_flat(args.csv, fmap, args.out, auto_confirm=args.auto_confirm)
            print(f"wrote {res.out_dir}/{F.SITE}/*.csv and {res.column_map_path}")
            print("  rows: " + ", ".join(f"{k} {v:,}" for k, v in res.counts.items()))
            for w in res.warnings:
                print(f"  ! {w}")
            print(f"next: python -m ma685 train --source raw --path {res.out_dir} --column-map "
                  f"{res.column_map_path} --synthetic")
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
        if args.source in ("raw", "real"):
            kw = {k: v for k, v in {"path": args.path if args.source == "raw" else None,
                                    "column_map": args.column_map,
                                    "date_format_hint": args.date_format_hint}.items() if v}
        if args.synthetic and args.source not in ("raw", "real"):
            p.error("--synthetic labels an outside raw extract; use it with --source raw")
        run(source=args.source, tasks=args.tasks, models=args.models, quick=args.quick, tag=args.tag,
            load_kwargs=kw, data_label="synthetic_external" if args.synthetic else None, **extra)


if __name__ == "__main__":
    main()
