# Copyright 2022 The Ferric AI Project Developers
"""The ``python -m ferric`` command line."""

from __future__ import annotations

import argparse
import sys


def _dependency(text: str) -> tuple[str, str]:
    name, sep, version = text.partition("=")
    if not sep or not name or not version:
        raise argparse.ArgumentTypeError(f"expected NAME=VERSION, got {text!r}")
    return name, version


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ferric", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prefetch = commands.add_parser(
        "prefetch",
        help="download and compile ferric's crates ahead of time",
        description="Download and compile ferric's crates, so later models "
        "compile quickly and without network access.",
    )
    prefetch.add_argument(
        "--dependency",
        action="append",
        default=[],
        type=_dependency,
        metavar="NAME=VERSION",
        help="also fetch this crate (may be repeated)",
    )
    commands.add_parser("cache-dir", help="print the cache directory")
    commands.add_parser("clear-cache", help="delete every compiled model")
    args = parser.parse_args(argv)

    import ferric
    from ferric._cache import cache_dir

    if args.command == "prefetch":
        ferric.prefetch(dict(args.dependency) or None)
        print(f"ferric's crates are compiled in {cache_dir()}")
    elif args.command == "cache-dir":
        print(cache_dir())
    elif args.command == "clear-cache":
        left = ferric.clear_cache()
        for path in left:
            print(f"could not delete {path}", file=sys.stderr)
        return 1 if left else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
