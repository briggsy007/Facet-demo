"""Score five-letter game moves with the code grader itself.

    python -I fiveletter/score.py fiveletter/data/hidden.boards.jsonl predictions.jsonl --format pairs
    python -I fiveletter/score.py fiveletter/data/hidden.boards.jsonl predictions.jsonl --format rows --wrong 20
    python -I fiveletter/score.py fiveletter/data/hidden.boards.jsonl predictions.jsonl --format pairs-spelled

A spelled format (pairs-spelled) is for a model that wrote its move one
letter per token, "g l o b e": each output is written without its spaces
(game.unspell), then graded on the board in the base format (pairs).

Boards are the JSONL rows of a boards file. Predictions are JSONL rows with
"id" and "output", the model's move for that board.

Each board is rendered in the chosen format and graded by grader.py's
check(trace). Facet's code graders define check(trace) and read
trace["input"] and trace["output"]; here trace is a dict with "input" (the
board text) and "output" (the move). So the share printed here is the
grader's own.

A move is valid when check passes it. Every board counts in the
denominator. A missing prediction, an id predicted more than once, and a
grader error (check raised, or returned something odd) all count as not
valid. A line that is not a JSON object with a string or integer id is
skipped and counted as unreadable.

Prints one JSON object: rows, valid, share and its 95% Wilson interval;
failures by kind; matches_solver (outputs exactly equal to the solver's
move); missing, duplicate, unreadable and extra
counts; and rows, valid and share by source, by depth and by fit_valid
(how many list words fit the board). --wrong N adds up to N failing rows
with their reasons, in boards-file order.

Standard library only.
"""

import argparse
import json
import math
import os
import re
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # python -I leaves the script's folder off sys.path

import game  # noqa: E402

DEFAULT_GRADER = os.path.join(HERE, "grader.py")
Z95 = 1.959963984540054  # the 97.5th percentile of the standard normal

MISSING = "no answer or missing prediction"
DUPLICATE = "duplicate id"
SHAPE = "not five lowercase letters"
NOT_WORD = "not a word in the list"
BREAKS = "breaks a mark"
BOARD = "board not readable"
ERROR = "grader error"
KINDS = (MISSING, DUPLICATE, SHAPE, NOT_WORD, BREAKS, BOARD, ERROR)
# The grader's fixed fail reasons; any other fail reason names a broken mark.
FIXED = {"no answer": MISSING, SHAPE: SHAPE, NOT_WORD: NOT_WORD, BOARD: BOARD}

# fit_valid bins: (name, lowest, highest); None means no upper end.
BINS = (("1", 1, 1), ("2-5", 2, 5), ("6-20", 6, 20), ("21-100", 21, 100), ("over 100", 101, None))


def load_grader(path=DEFAULT_GRADER):
    """Run grader.py once as its own module and return it."""
    with open(path, encoding="utf-8") as f:
        source = f.read()
    module = types.ModuleType("grader")
    module.__file__ = path
    exec(compile(source, path, "exec"), module.__dict__)
    return module


def wilson(k, n, z=Z95):
    """The Wilson score interval for k successes in n, rounded to 4 places."""
    if n == 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def fit_bin(fit_valid):
    if isinstance(fit_valid, int) and not isinstance(fit_valid, bool):
        for name, lo, hi in BINS:
            if fit_valid >= lo and (hi is None or fit_valid <= hi):
                return name
    return "other"


def parse_predictions(lines):
    """Predictions by id, the ids given more than once, and how many lines
    could not be read as a JSON object with a string or integer id."""
    preds, dupes, unreadable = {}, set(), 0
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (ValueError, RecursionError):
            unreadable += 1
            continue
        if (not isinstance(row, dict) or not isinstance(row.get("id"), (str, int))
                or isinstance(row.get("id"), bool)):
            unreadable += 1
            continue
        key = str(row["id"])
        if key in preds:
            dupes.add(key)
        preds[key] = row.get("output")
    return preds, dupes, unreadable


def grade(grader, board_text, output):
    """(passed, reason) from grader.check; an exception or odd result is a grader error."""
    try:
        result = grader.check({"input": board_text, "output": output})
    except Exception as e:
        return False, f"grader error: check raised {type(e).__name__}"
    if isinstance(result, bool):
        return result, ""
    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[0], bool):
        return result[0], str(result[1])
    return False, "grader error: check returned something other than (bool, reason)"


def kind_of(reason):
    if reason in FIXED:
        return FIXED[reason]
    if reason.startswith(ERROR):
        return ERROR
    return BREAKS


def tally(groups, key, ok):
    g = groups.setdefault(key, [0, 0])
    g[0] += 1
    g[1] += ok


def summary(groups, keys):
    return {k: {"rows": groups[k][0], "valid": groups[k][1],
                "share": round(groups[k][1] / groups[k][0], 4)} for k in keys}


def score(boards, prediction_lines, fmt, grader, wrong=0):
    """The scores of predictions on boards, with boards rendered in fmt.

    A spelled format (pairs-spelled) renders the boards in its base format
    (pairs) and grades each output after game.unspell, so the scores are the
    plain format's. "format" is then the base format, and "spelled" gives the
    spelled name and how many graded outputs were not one spelled word.
    """
    base, spelled = game.spelled_base(fmt)
    if spelled and fmt not in game.PLAYER_SPELLED_FORMATS:
        raise ValueError(f"unknown spelled format {fmt!r}; use one of {game.PLAYER_SPELLED_FORMATS}")
    ids = [str(b["id"]) for b in boards]
    if len(set(ids)) != len(ids):
        raise ValueError("board ids are not unique")
    preds, dupes, unreadable = parse_predictions(prediction_lines)
    failures = dict.fromkeys(KINDS, 0)
    by_source, by_depth, by_fit = {}, {}, {}
    valid = matches = off_shape = 0
    wrong_rows = []
    for key, b in zip(ids, boards):
        text = game.render(b["history"], base)
        output = preds.get(key)
        if key not in preds:
            ok, reason, kind = False, "missing prediction", MISSING
        elif key in dupes:
            ok, reason, kind = False, "id predicted more than once", DUPLICATE
        else:
            graded = output
            if spelled:
                if not (isinstance(output, str) and re.fullmatch(game.SPELLED_WORD, output)):
                    off_shape += 1
                graded = game.unspell(output)
            ok, reason = grade(grader, text, graded)
            kind = None if ok else kind_of(reason)
            if graded == b["move"]:
                matches += 1
        if ok:
            valid += 1
        else:
            failures[kind] += 1
            if len(wrong_rows) < wrong:
                wrong_rows.append({"id": b["id"], "board": text, "output": output,
                                   "kind": kind, "reason": reason})
        tally(by_source, str(b.get("source")), ok)
        depth = b.get("depth")
        if not isinstance(depth, int) or isinstance(depth, bool):
            depth = len(b["history"])
        tally(by_depth, depth, ok)
        tally(by_fit, fit_bin(b.get("fit_valid")), ok)
    n = len(boards)
    result = {
        "format": base,
        "rows": n,
        "valid": valid,
        "share": round(valid / n, 4) if n else None,
        "wilson95": wilson(valid, n),
        "failures": failures,
        "matches_solver": matches,
        "missing": sum(1 for k in ids if k not in preds),
        "duplicate_ids": sum(1 for k in ids if k in dupes),
        "unreadable_lines": unreadable,
        "extra": len(set(preds) - set(ids)),
        "by_source": summary(by_source, sorted(by_source)),
        "by_depth": {str(k): v for k, v in summary(by_depth, sorted(by_depth)).items()},
        "by_fit_valid": summary(by_fit, [name for name, _, _ in BINS if name in by_fit]
                                + (["other"] if "other" in by_fit else [])),
    }
    if wrong:
        result["wrong"] = wrong_rows
    if spelled:
        result["spelled"] = {"format": fmt, "scored_as": base, "off_shape": off_shape}
    return result


def read_boards(path):
    # utf-8-sig: a byte-order mark (as Windows tools often write) is not part of the first row.
    with open(path, encoding="utf-8-sig") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for r in rows:
        if not isinstance(r.get("move"), str) or not isinstance(r.get("history"), list):
            raise ValueError(f"board {r.get('id')!r} has no move or no history")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="Score five-letter game moves with the code grader itself.")
    ap.add_argument("boards", help="a boards file, e.g. fiveletter/data/hidden.boards.jsonl")
    ap.add_argument("predictions", help="JSONL rows with id and output")
    ap.add_argument("--format", required=True, choices=game.FORMATS + game.PLAYER_SPELLED_FORMATS,
                    help="the board format the model read; with -spelled after it when the model wrote "
                         "its move spelled (g l o b e)")
    ap.add_argument("--wrong", type=int, default=0, metavar="N", help="list up to N failing rows")
    ap.add_argument("--grader", default=DEFAULT_GRADER, help="the grader file (default: grader.py)")
    args = ap.parse_args(argv)
    if not os.path.exists(args.grader):
        raise SystemExit(f"no grader at {args.grader}; build it with python -I fiveletter/build_grader.py")
    boards = read_boards(args.boards)
    if not boards:
        raise SystemExit("no boards to score")
    grader = load_grader(args.grader)
    # utf-8-sig: a byte-order mark would otherwise make the first line unreadable.
    with open(args.predictions, encoding="utf-8-sig", errors="replace") as f:
        result = score(boards, f, args.format, grader, max(0, args.wrong))
    # Bytes, so Windows does not turn LF into CRLF.
    sys.stdout.flush()
    sys.stdout.buffer.write((json.dumps(result, indent=2) + "\n").encode("utf-8"))
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
