"""Turn a boards file, or a referee, word-check, reader or proposer file, into upload rows for Facet.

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

--task reader or proposer takes the split team's rows (see split_rows.py).
A Reader row's input is the board, game.render(history, board), and its
output the notes, game.notes(history, wording, words), for a format such as
pairs-notes (game.READER_FORMATS). A Proposer row's input is
game.render_proposer(notes, tried, fix) and its output the target words of
the format's variant, for a format such as notes-list-random
(game.PROPOSER_FORMATS). Their rules text is game.READER_INSTRUCTIONS[format]
or game.PROPOSER_INSTRUCTIONS[format].

    python -I fiveletter/export.py fiveletter/data/reader.train.jsonl --task reader --format pairs-notes --out rows.jsonl
    python -I fiveletter/export.py fiveletter/data/proposer.train.jsonl --task proposer --format notes-list-random --out rows.jsonl
    python -I fiveletter/export.py --instructions --task proposer --format notes-one-solver --out rules.txt

A spelled format is a board or Proposer format with -spelled after it
(game.PLAYER_SPELLED_FORMATS, game.PROPOSER_SPELLED_FORMATS): the same rows,
with each output word written one letter at a time, game.spell_words: "s l o p e"
for one word, "g l o b e, s l o p e" for a list. Its rules text is
game.PLAYER_SPELLED_INSTRUCTIONS[format] or game.PROPOSER_SPELLED_INSTRUCTIONS[format].

    python -I fiveletter/export.py fiveletter/data/train.boards.jsonl --format pairs-spelled --out rows.jsonl
    python -I fiveletter/export.py fiveletter/data/proposer.train.jsonl --task proposer --format notes-list-random-spelled --out rows.jsonl

--mix NAME builds the rows of a named training set for whole games under the
standard rules from the committed files (play_rows.mix_rows; see play_rows.py),
--size N rows of it, and writes them in --format. The files play_rows.py writes
also export directly, like any Reader or Proposer file.

    python -I fiveletter/export.py --task proposer --mix games+drill-strict --size 11000 --format notes-list-random-spelled --out proposer-games-strict.jsonl
    python -I fiveletter/export.py --task reader --mix reader-games --size 10000 --format pairs-notes --out reader-games.jsonl
    python -I fiveletter/export.py fiveletter/data/proposer.games.jsonl --task proposer --format notes-list-random-spelled --out rows.jsonl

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
    """Upload rows for the first limit boards (all when limit is None).

    fmt is a board format, or a spelled player format such as pairs-spelled:
    the board in its base format, the move spelled ("s l o p e").
    """
    board_fmt, spelled = game.spelled_base(fmt)
    if fmt not in game.FORMATS + game.PLAYER_SPELLED_FORMATS:
        raise ValueError(f"unknown format {fmt!r}; use one of {game.FORMATS + game.PLAYER_SPELLED_FORMATS}")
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
        move = game.spell_words([b["move"]]) if spelled else b["move"]
        rows.append({"id": b["id"], "input": game.render(b["history"], board_fmt), "output": move})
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


SPLIT_EXPORT_TASKS = game.SPLIT_TASKS
ALL_TASKS = TASKS + SPLIT_EXPORT_TASKS
TASK_FORMATS = {"board": game.FORMATS, "referee": game.TEAM_FORMATS, "wordcheck": game.TEAM_FORMATS,
                "reader": game.READER_FORMATS, "proposer": game.PROPOSER_FORMATS}
# The spelled formats: the same rows, the output written one letter at a time.
SPELLED_TASK_FORMATS = {"board": game.PLAYER_SPELLED_FORMATS, "proposer": game.PROPOSER_SPELLED_FORMATS}


def task_formats(task):
    """Every format a task takes: TASK_FORMATS[task], then its spelled formats."""
    return TASK_FORMATS[task] + SPELLED_TASK_FORMATS.get(task, ())


_TARGET_OUTPUT = {
    "list-random": lambda r: " ".join(r["random"]),
    "list-az": lambda r: " ".join(r["az"]),
    "one-random": lambda r: r["random"][0],
    "one-solver": lambda r: r["solver"],
}


# The one kind of tried word that may fit the board: a string the Proposer itself wrote that is not a word
# (recover_rows.py). The game refuses it, so it is tried, though the marks alone do not rule it out.
FITTING_TRIED_KIND = "own-nonword-fit"


def _check_proposer_row(r, key):
    """Raise ValueError when a Proposer row breaks a rule its labels depend on."""
    history = r["history"]
    tried = r["tried"]
    kinds = r.get("tried_kinds") or [None] * len(tried)
    if len(kinds) != len(tried):
        raise ValueError(f"row {key!r}: tried_kinds does not match tried")
    for x, kind in zip(tried, kinds):
        if game.fits(x, history) and kind != FITTING_TRIED_KIND:
            raise ValueError(f"row {key!r}: tried word {x!r} fits the board")
    for field in ("random", "az"):
        if not r[field]:
            raise ValueError(f"row {key!r}: {field} is empty")
    for x in r["random"] + r["az"] + [r["solver"]]:
        if not game.fits(x, history):
            raise ValueError(f"row {key!r}: target {x!r} does not fit the board")
        if x in tried:
            raise ValueError(f"row {key!r}: target {x!r} was already tried")
    if len(set(r["random"])) != len(r["random"]):
        raise ValueError(f"row {key!r}: random has a repeated word")
    if r["az"] != sorted(r["az"]):
        raise ValueError(f"row {key!r}: az is not in a to z order")
    if r["fix"] is not None and r["fix"] not in tried:
        raise ValueError(f"row {key!r}: fix word {r['fix']!r} is not in tried")


def export_split_rows(rows, task, fmt, limit=None):
    """Upload rows for the first limit Reader or Proposer rows (all when limit is None)."""
    if task not in game.SPLIT_TASKS:
        raise ValueError(f"unknown task {task!r}; use one of {game.SPLIT_TASKS}")
    if fmt not in task_formats(task):
        raise ValueError(f"unknown format {fmt!r} for {task}; use one of {task_formats(task)}")
    spelled = game.spelled_base(fmt)[1]
    if task == "reader":
        board, wording, words = game.reader_format_parts(fmt)
    else:
        wording, words, target = game.proposer_format_parts(fmt)
    if limit is not None:
        rows = rows[:limit]
    seen = set()
    out = []
    for r in rows:
        key = str(r["id"])
        if key in seen:
            raise ValueError(f"row id {key!r} appears twice")
        seen.add(key)
        notes = game.notes(r["history"], wording, words)
        if task == "reader":
            out.append({"id": r["id"], "input": game.render(r["history"], board), "output": notes})
        else:
            _check_proposer_row(r, key)
            output = _TARGET_OUTPUT[target](r)
            if spelled:
                output = game.spell_words(output.split(" "))
            out.append({"id": r["id"], "input": game.render_proposer(notes, r["tried"], r["fix"]),
                        "output": output})
    return out


def instructions(task, fmt):
    """The rules text a model gets for a task and format."""
    if task == "board":
        if fmt in game.PLAYER_SPELLED_FORMATS:
            return game.PLAYER_SPELLED_INSTRUCTIONS[fmt]
        if fmt not in game.FORMATS:
            raise ValueError(f"unknown format {fmt!r} for board; use one of {task_formats('board')}")
        return game.INSTRUCTIONS[fmt]
    if task in game.SPLIT_TASKS:
        if fmt not in task_formats(task):
            raise ValueError(f"unknown format {fmt!r} for {task}; use one of {task_formats(task)}")
        if fmt in game.PROPOSER_SPELLED_FORMATS:
            return game.PROPOSER_SPELLED_INSTRUCTIONS[fmt]
        return game.READER_INSTRUCTIONS[fmt] if task == "reader" else game.PROPOSER_INSTRUCTIONS[fmt]
    if task not in game.TEAM_TASKS:
        raise ValueError(f"unknown task {task!r}; use one of {ALL_TASKS}")
    if fmt not in game.TEAM_FORMATS:
        raise ValueError(f"unknown format {fmt!r} for {task}; use one of {game.TEAM_FORMATS}")
    return game.TEAM_INSTRUCTIONS[task][fmt]


def to_jsonl(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


MIX_HELP = ("games, games+drill-strict, games+drill-full, games+recover (task proposer) "
            "or reader-games (task reader)")


def mix_data(ap, args):
    """The upload rows of a named mix (play_rows.mix_rows) as JSONL bytes; ap.error on a bad request."""
    import play_rows  # only here, so the other uses of this file never load it
    if args.instructions:
        ap.error("--instructions takes no --mix")
    if args.boards is not None:
        ap.error("--mix builds its rows from the committed files; give no rows file")
    if args.mix not in play_rows.MIXES:
        ap.error(f"--mix takes {MIX_HELP}, not {args.mix!r}")
    if args.task != play_rows.MIXES[args.mix]:
        ap.error(f"--mix {args.mix} is for --task {play_rows.MIXES[args.mix]}")
    size = args.size if args.size is not None else play_rows.DEFAULT_SIZE[args.task]
    try:
        rows = play_rows.mix_rows(args.mix, size)
    except ValueError as e:
        ap.error(f"--size: {e}")
    return to_jsonl(export_split_rows(rows, args.task, args.format, args.limit)).encode("utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Turn a boards, referee, word-check, reader or proposer file "
                                             "into upload rows for Facet.")
    ap.add_argument("boards", nargs="?", help="a rows file, e.g. fiveletter/data/hidden.boards.jsonl")
    ap.add_argument("--task", default="board", choices=ALL_TASKS,
                    help="what the file holds: board (the default), referee, wordcheck, reader or proposer")
    ap.add_argument("--format", required=True,
                    choices=game.FORMATS + game.TEAM_FORMATS + game.READER_FORMATS + game.PROPOSER_FORMATS
                    + game.PLAYER_SPELLED_FORMATS + game.PROPOSER_SPELLED_FORMATS,
                    help="the input format: pairs, split or rows for boards; spaced, hyphen or plain for the "
                         "referee and the word check; a name of game.READER_FORMATS or game.PROPOSER_FORMATS "
                         "for the reader and the proposer; a board or proposer format with -spelled after it "
                         "for the same rows with the output spelled (g l o b e)")
    ap.add_argument("--limit", type=int, help="keep only the first N boards")
    ap.add_argument("--out", help="write here instead of standard output")
    ap.add_argument("--instructions", action="store_true",
                    help="write the rules text every model gets for --format, instead of rows")
    ap.add_argument("--mix", help=f"a named training set for whole games (see play_rows.py): {MIX_HELP}; "
                                  "built from the committed files, so give no rows file")
    ap.add_argument("--size", type=int, help="rows in the --mix (default 11000 for the proposer, 10000 for the reader)")
    args = ap.parse_args(argv)
    if args.limit is not None and args.limit < 0:
        ap.error("--limit must be 0 or more")
    allowed = task_formats(args.task)
    if args.format not in allowed:
        ap.error(f"--task {args.task} takes --format {', '.join(allowed)}")
    if args.size is not None and args.mix is None:
        ap.error("--size takes --mix")
    if args.mix is not None:
        data = mix_data(ap, args)
    elif args.instructions:
        if args.boards is not None:
            ap.error("--instructions takes no boards file")
        data = (instructions(args.task, args.format) + "\n").encode("utf-8")
    elif args.boards is None:
        ap.error("give a boards file, or --instructions")
    elif args.task == "board":
        data = to_jsonl(export_rows(read_boards(args.boards), args.format, args.limit)).encode("utf-8")
    elif args.task in game.SPLIT_TASKS:
        rows = export_split_rows(read_boards(args.boards), args.task, args.format, args.limit)
        data = to_jsonl(rows).encode("utf-8")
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
