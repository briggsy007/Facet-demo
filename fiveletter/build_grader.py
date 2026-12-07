"""Write grader.py, the code grader for the five-letter word game.

    python -I fiveletter/build_grader.py            # write fiveletter/grader.py
    python -I fiveletter/build_grader.py --check    # fail if grader.py is stale

grader.py is one file with no imports beyond the standard library, made to
be used as a Facet code grader. Facet's code graders define check(trace)
and read trace["input"] (here, the board text) and trace["output"] (the
model's move). grader.py does not import game.py: it carries a copy of the
clue rule, the fit check and the board parser, taken from game.py's source at
build time, and the whole word list as one string.

A move passes when it is exactly five lowercase letters (nothing around
them), is in the word list, and fits every mark on the board. Every failure
gives a plain reason. Anything unexpected raises, so a bug is never counted
as a failed move.

The same game.py and word list always give the same bytes: there is no
timestamp, and the header names the list and both files' sha256.

Standard library only.
"""

import argparse
import ast
import hashlib
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GAME = os.path.join(HERE, "game.py")
DEFAULT_WORDS = os.path.join(HERE, "words", "valid.txt")
DEFAULT_OUT = os.path.join(HERE, "grader.py")

# The names grader.py needs from game.py, copied in the order game.py has them.
NEEDED = (
    "SIZE", "LETTERS", "clue", "_marks", "first_break", "_reason",
    "EMPTY_BOARD", "SYMBOLS", "_PAIRS", "_SPLIT", "_GUESS_ROW", "_MARK_ROW", "parse",
)
IMPORTS = "import re\nfrom collections import Counter\n"
WORDS_PER_LINE = 12

GRADER_DOC = '''"""Code grader for the five-letter word game.

check(trace) reads trace["input"], the board (every guess so far with its
marks, in either board format), and trace["output"], the model's move. It
returns (passed, reason):

    (False, "no answer")                   the output is not a string
    (False, "not five lowercase letters")  anything but exactly five letters a-z
    (False, "not a word in the list")      not in the embedded word list
    (False, "board not readable")          the input is not a board
    (False, <which mark it breaks>)        the move does not fit the board
    (True, "fits")                         a valid move

The output must be exactly five lowercase letters: no spaces, no newline,
no capitals. A word fits the board when it would get the marks shown for
every guess. Every expected case returns a reason. Anything unexpected
raises, so a bug shows as an error, never as a failed move.
"""
'''

GRADER_CODE = '''

def _field(trace, name):
    """trace[name] for a dict, else the attribute of that name; None when it is missing."""
    if isinstance(trace, dict):
        return trace.get(name)
    return getattr(trace, name, None)


def check(trace):
    """(passed, reason) for one row."""
    output = _field(trace, "output")
    if not isinstance(output, str):
        return False, "no answer"
    if len(output) != SIZE or any(c not in LETTERS for c in output):
        return False, "not five lowercase letters"
    if output not in WORDS:
        return False, "not a word in the list"
    board = _field(trace, "input")
    if not isinstance(board, str):
        return False, "board not readable"
    try:
        history = parse(board)
    except ValueError:
        return False, "board not readable"
    broken = first_break(output, history)
    if broken is not None:
        return False, broken[1]
    return True, "fits"
'''

_WORD = re.compile(r"[a-z]{5}")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_words(path):
    """The words of a list file and its bytes; ValueError if the file breaks the list rules.

    The rules: UTF-8 with LF line ends, one word of five lowercase letters
    a-z per line, sorted, no word twice.
    """
    with open(path, "rb") as f:
        data = f.read()
    if b"\r" in data:
        raise ValueError(f"{path}: has CR line ends; the lists use LF")
    lines = data.decode("utf-8").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    for n, w in enumerate(lines, 1):
        if not _WORD.fullmatch(w):
            raise ValueError(f"{path}: line {n} is not five lowercase letters: {w!r}")
    for n in range(1, len(lines)):
        if lines[n - 1] >= lines[n]:
            raise ValueError(f"{path}: line {n + 1} is out of order or repeated: {lines[n]!r}")
    if not lines:
        raise ValueError(f"{path}: has no words")
    return lines, data


def copied_source(game_source):
    """The source of every NEEDED name in game.py, in game.py's order."""
    tree = ast.parse(game_source)
    parts, found = [], set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            names = [node.name]
        elif isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) for t in node.targets):
            names = [t.id for t in node.targets]
        else:
            continue
        if any(n in NEEDED for n in names):
            parts.append(ast.get_source_segment(game_source, node))
            found.update(names)
    missing = [n for n in NEEDED if n not in found]
    if missing:
        raise ValueError(f"game.py no longer defines {', '.join(missing)}")
    blocks, prev_def = [], False
    for p in parts:
        is_def = p.startswith("def ")
        if blocks:
            blocks.append("\n\n\n" if is_def or prev_def else "\n")
        blocks.append(p)
        prev_def = is_def
    return "".join(blocks) + "\n"


def label(path):
    """How the header names a file: its path from this folder, else its name."""
    rel = os.path.relpath(os.path.abspath(path), HERE)
    if rel.startswith("..") or os.path.isabs(rel):
        return os.path.basename(path)
    return rel.replace(os.sep, "/")


def build(words_path=DEFAULT_WORDS, game_path=GAME):
    """The text of grader.py, built from a word list and game.py."""
    words, words_bytes = read_words(words_path)
    with open(game_path, "rb") as f:
        game_bytes = f.read()
    game_source = game_bytes.decode("utf-8")
    rows = [" ".join(words[i:i + WORDS_PER_LINE]) for i in range(0, len(words), WORDS_PER_LINE)]
    text = (
        "# Generated by fiveletter/build_grader.py. Do not edit by hand: change\n"
        "# game.py or the word list, then run python -I fiveletter/build_grader.py\n"
        f"# Word list: {label(words_path)}, {len(words)} words,\n"
        f"#   sha256 {sha256(words_bytes)}\n"
        f"# Game rules copied from: {label(game_path)},\n"
        f"#   sha256 {sha256(game_bytes)}\n"
        + GRADER_DOC
        + "\n" + IMPORTS
        + "\n# The word list, one string, read once when the module runs.\n"
        + '_WORDS = """\n' + "\n".join(rows) + '\n"""\n'
        + "WORDS = frozenset(_WORDS.split())\n"
        + "\n# Copied from game.py.\n\n"
        + copied_source(game_source)
        + "\n\n# The grader.\n"
        + GRADER_CODE
    )
    compile(text, "grader.py", "exec")  # a build that does not compile is a bug here
    return text


def main(argv=None):
    ap = argparse.ArgumentParser(description="Write grader.py, the code grader for the five-letter word game.")
    ap.add_argument("--words", default=DEFAULT_WORDS, help="the word list (default: words/valid.txt)")
    ap.add_argument("--out", default=DEFAULT_OUT, help="where to write (default: grader.py)")
    ap.add_argument("--check", action="store_true", help="fail if the file at --out differs from a fresh build")
    args = ap.parse_args(argv)
    if not os.path.exists(args.words):
        print(f"no word list at {args.words}; build the word lists first", file=sys.stderr)
        return 1
    try:
        text = build(args.words)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    data = text.encode("utf-8")
    if args.check:
        try:
            with open(args.out, "rb") as f:
                current = f.read()
        except FileNotFoundError:
            print(f"{args.out} is missing; run python -I fiveletter/build_grader.py", file=sys.stderr)
            return 1
        if current != data:
            print(f"{args.out} differs from a fresh build; run python -I fiveletter/build_grader.py",
                  file=sys.stderr)
            return 1
        print(f"{args.out} matches a fresh build")
        return 0
    with open(args.out, "wb") as f:
        f.write(data)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
