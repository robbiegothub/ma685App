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


if __name__ == "__main__":
    main()
