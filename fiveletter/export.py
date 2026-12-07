"""Turn a boards file into upload rows for Facet.

    python -I fiveletter/export.py fiveletter/data/hidden.boards.jsonl --format pairs > rows.jsonl
    python -I fiveletter/export.py fiveletter/data/train.boards.jsonl --format rows --limit 500 --out rows.jsonl
    python -I fiveletter/export.py --instructions --format pairs --out rules.txt

Each board becomes one JSONL row {"id", "input", "output"}: input is the board
text in the chosen format (game.render), output is the solver's move. Rows
keep the order of the boards file. --limit N keeps the first N.

The rows hold the board only, not the rules. Every model must also get the
rules text for the same format, game.INSTRUCTIONS[format], word for word: as
its system prompt, or as the task description it is built from. The local
pilot does the same. --instructions writes that text instead of rows.

Writes LF line ends to standard output, or to --out. In Windows PowerShell 5,
`>` rewrites the bytes as UTF-16, so use --out there.

Standard library only.
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # python -I leaves the script's folder off sys.path

import game  # noqa: E402


def read_boards(path):
    # utf-8-sig: a byte-order mark (as Windows tools often write) is not part of the first row.
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def export_rows(boards, fmt, limit=None):
    """Upload rows for the first limit boards (all when limit is None)."""
    if fmt not in game.FORMATS:
        raise ValueError(f"unknown format {fmt!r}; use one of {game.FORMATS}")
    if limit is not None:
        boards = boards[:limit]
    seen = set()
    rows = []
    for b in boards:
        key = str(b["id"])
        if key in seen:
            raise ValueError(f"board id {key!r} appears twice")
        seen.add(key)
        if not isinstance(b.get("move"), str):
            raise ValueError(f"board {key!r} has no move")
        rows.append({"id": b["id"], "input": game.render(b["history"], fmt), "output": b["move"]})
    return rows


def to_jsonl(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Turn a boards file into upload rows for Facet.")
    ap.add_argument("boards", nargs="?", help="a boards file, e.g. fiveletter/data/hidden.boards.jsonl")
    ap.add_argument("--format", required=True, choices=game.FORMATS, help="the board text format")
    ap.add_argument("--limit", type=int, help="keep only the first N boards")
    ap.add_argument("--out", help="write here instead of standard output")
    ap.add_argument("--instructions", action="store_true",
                    help="write the rules text every model gets for --format, instead of rows")
    args = ap.parse_args(argv)
    if args.limit is not None and args.limit < 0:
        ap.error("--limit must be 0 or more")
    if args.instructions:
        if args.boards is not None:
            ap.error("--instructions takes no boards file")
        data = (game.INSTRUCTIONS[args.format] + "\n").encode("utf-8")
    elif args.boards is None:
        ap.error("give a boards file, or --instructions")
    else:
        data = to_jsonl(export_rows(read_boards(args.boards), args.format, args.limit)).encode("utf-8")
    if args.out:
        with open(args.out, "wb") as f:
            f.write(data)
    else:
        # Bytes, so Windows does not turn LF into CRLF.
        sys.stdout.flush()
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
