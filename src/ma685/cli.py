"""Command-line entry point: python -m ma685 <command>."""
from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="ma685")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("export-contract", help="regenerate docs/data_contract.md from the spec")
    args = p.parse_args(argv)

    if args.cmd == "export-contract":
        from .contract import docgen
        print(f"wrote {docgen.write()}")


if __name__ == "__main__":
    main()
