"""Command line: ``tool-call-parser FILE`` prints an OpenAI message as JSON."""

import argparse
import json
import sys
from pathlib import Path

from . import FAMILIES, __version__, parse


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tool-call-parser", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("file", nargs="?", default="-", help="raw model output (default: stdin)")
    parser.add_argument("--family", default="auto", choices=["auto", *FAMILIES])
    parser.add_argument("--tools", help="JSON file with your tool definitions")
    args = parser.parse_args(argv)
    try:
        text = sys.stdin.read() if args.file == "-" else Path(args.file).read_text("utf-8")
        tools = json.loads(Path(args.tools).read_text("utf-8")) if args.tools else None
        result = parse(text, args.family, tools)
    except (OSError, ValueError, KeyError, AttributeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    print(json.dumps(result.message(), indent=2, ensure_ascii=False))
    return 1 if result.warnings else 0


if __name__ == "__main__":
    sys.exit(main())
