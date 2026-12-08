"""Turn a boards file, or a referee or word-check file, into upload rows for Facet.

    python -I fiveletter/export.py fiveletter/data/hidden.boards.jsonl --format pairs > rows.jsonl
    python -I fiveletter/export.py fiveletter/data/train.boards.jsonl --format rows --limit 500 --out rows.jsonl
    python -I fiveletter/export.py --instructions --format pairs --out rules.txt
    python -I fiveletter/export.py fiveletter/data/referee.train.jsonl --task referee --format spaced --out rows.jsonl
    python -I fiveletter/export.py --instructions --task wordcheck --format hyphen --out rules.txt

Each board becomes one JSONL row {"id", "input", "output"}: input is the board
text in the chosen format (game.render), output is the solver's move. Rows
keep the order of the boards file. --limit N keeps the first N.

The rows hold the board only, not the rules. Every model must also get the
rules text for the same format, game.INSTRUCTIONS[format], word for word: as
its system prompt, or as the task description it is built from. The local
pilot does the same. --instructions writes that text instead of rows.

--task picks what the file holds: board (the default), referee or
wordcheck (see team_rows.py). Boards take --format pairs, split or rows;
the referee and the word check take --format spaced, hyphen or plain. A referee
row's input is game.render_referee(guess, word) and its output its marks as
five digits; a word-check row's input is game.render_wordcheck(letters) and
its output yes or no. Their rules text is game.TEAM_INSTRUCTIONS[task][format].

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


TASKS = ("board",) + game.TEAM_TASKS


def export_team_rows(rows, task, fmt, limit=None):
    """Upload rows for the first limit referee or word-check rows (all when limit is None)."""
    if task not in game.TEAM_TASKS:
        raise ValueError(f"unknown task {task!r}; use one of {game.TEAM_TASKS}")
    if fmt not in game.TEAM_FORMATS:
        raise ValueError(f"unknown format {fmt!r} for {task}; use one of {game.TEAM_FORMATS}")
    if limit is not None:
        rows = rows[:limit]
    seen = set()
    out = []
    for r in rows:
        key = str(r["id"])
        if key in seen:
            raise ValueError(f"row id {key!r} appears twice")
        seen.add(key)
        if task == "referee":
            want = game.referee_answer(r["guess"], r["word"])
            if r["marks"] != want:
                raise ValueError(f"row {key!r}: marks {r['marks']!r} should be {want!r}")
            out.append({"id": r["id"], "input": game.render_referee(r["guess"], r["word"], fmt),
                        "output": r["marks"]})
        else:
            if r["answer"] not in game.WORDCHECK_ANSWERS:
                raise ValueError(f"row {key!r}: answer must be yes or no, not {r['answer']!r}")
            out.append({"id": r["id"], "input": game.render_wordcheck(r["letters"], fmt),
                        "output": r["answer"]})
    return out


def instructions(task, fmt):
    """The rules text a model gets for a task and format."""
    if task == "board":
        if fmt not in game.FORMATS:
            raise ValueError(f"unknown format {fmt!r} for board; use one of {game.FORMATS}")
        return game.INSTRUCTIONS[fmt]
    if task not in game.TEAM_TASKS:
        raise ValueError(f"unknown task {task!r}; use one of {TASKS}")
    if fmt not in game.TEAM_FORMATS:
        raise ValueError(f"unknown format {fmt!r} for {task}; use one of {game.TEAM_FORMATS}")
    return game.TEAM_INSTRUCTIONS[task][fmt]


def to_jsonl(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Turn a boards, referee or word-check file into upload rows for Facet.")
    ap.add_argument("boards", nargs="?", help="a rows file, e.g. fiveletter/data/hidden.boards.jsonl")
    ap.add_argument("--task", default="board", choices=TASKS,
                    help="what the file holds: board (the default), referee or wordcheck")
    ap.add_argument("--format", required=True, choices=game.FORMATS + game.TEAM_FORMATS,
                    help="the input format: pairs, split or rows for boards; spaced, hyphen or plain for the others")
    ap.add_argument("--limit", type=int, help="keep only the first N boards")
    ap.add_argument("--out", help="write here instead of standard output")
    ap.add_argument("--instructions", action="store_true",
                    help="write the rules text every model gets for --format, instead of rows")
    args = ap.parse_args(argv)
    if args.limit is not None and args.limit < 0:
        ap.error("--limit must be 0 or more")
    allowed = game.FORMATS if args.task == "board" else game.TEAM_FORMATS
    if args.format not in allowed:
        ap.error(f"--task {args.task} takes --format {', '.join(allowed)}")
    if args.instructions:
        if args.boards is not None:
            ap.error("--instructions takes no boards file")
        data = (instructions(args.task, args.format) + "\n").encode("utf-8")
    elif args.boards is None:
        ap.error("give a boards file, or --instructions")
    elif args.task == "board":
        data = to_jsonl(export_rows(read_boards(args.boards), args.format, args.limit)).encode("utf-8")
    else:
        rows = export_team_rows(read_boards(args.boards), args.task, args.format, args.limit)
        data = to_jsonl(rows).encode("utf-8")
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
