"""The strings this entry's data files do not spell out, and how to read them back.

    python -I entries/01-five-letter-team/masking.py    # from the repo root: fail if data/ spells one out

The run records hold what the Models wrote, and a small model writes some strings that no
committed file in fiveletter/ spells out (fiveletter/recover_rows.py, keepable()): a held word
(its sha256 is in fiveletter/words/hold.sha256), and a made-up string that is one letter away
from a held word or holds a blocked run (fiveletter/split_rows.py, blocked()). A real word that
is not held is kept. In data/, each such five-letter string is a token made from its sha256:

    #<first 12 hex>              written whole: in a word list, a notes text, an input, a guess
    #s<first 12 hex>             spelled one letter at a time ("a b c d e") in a Model's answer
    #b<first 12 hex>/<marks>     a guess in the one Model's board form ("c0r0a0n0e1"), with its marks

unmask() reads a token back by hashing every word of fiveletter/words/valid.txt and every string
one letter away from a held word. A made-up string with a blocked run cannot be read back that
way; it reads back as STAND_IN, which is not in the game's word list either. A score here counts
only words in the game's list, so the stand-in changes none: check.py rescores the 880 boards from
the read-back answers. Nothing reads a token back for display.

Standard library only, with the repo's fiveletter/ code.
"""

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FIVE = os.path.join(ROOT, "fiveletter")
DATA = os.path.join(HERE, "data")
if FIVE not in sys.path:
    sys.path.insert(0, FIVE)

import game  # noqa: E402
import solver  # noqa: E402
import split_rows  # noqa: E402

STAND_IN = "qqqqq"   # what a made-up string with a blocked run reads back as
SPELLED_KEYS = ("raw", "output")   # a Model's answer, where words may be spelled one letter at a time
WHOLE = re.compile(r"(?<![a-z0-9#])[a-z]{5}(?![a-z])")
BOARD = re.compile(r"(?<![a-z0-9])((?:[a-z][012]){5})(?![a-z0-9])")
SPELLED = re.compile(r"(?<![a-z])(?<![a-z] )[a-z](?: [a-z]){4}(?![a-z])(?! [a-z])")   # five letters, no more
TOKEN = re.compile(r"#([sb]?)([0-9a-f]{12})(?:/([012]{5}))?")


def digest12(s):
    return solver.digest(s)[:12]


class Rules:
    """keep(x): may a committed file spell out x. read(h): the string a token's digest stands for."""

    def __init__(self):
        words = os.path.join(FIVE, "words")
        self.valid_list = solver.read_words(os.path.join(words, "valid.txt"))
        self.valid = set(self.valid_list)
        hold = solver.read_hold(os.path.join(words, "hold.sha256"))
        self.held = {w for w in self.valid_list if solver.digest(w) in hold}
        # as fiveletter/team.py builds it
        self.near_held = {w[:i] + c + w[i + 1:] for w in self.held for i in range(game.SIZE) for c in game.LETTERS}
        self._keep = {}
        self._read = None

    def keep(self, x):
        if x not in self._keep:
            if x in self.valid:
                self._keep[x] = x not in self.held
            else:
                self._keep[x] = x not in self.near_held and not split_rows.blocked(x)
        return self._keep[x]

    def read(self, h):
        if self._read is None:
            self._read = {digest12(w): w for w in sorted(self.valid | self.near_held)}
        return self._read.get(h, STAND_IN)


def mask_text(s, key, rules):
    """s with every string keep() refuses replaced by its token."""
    def whole(m):
        x = m.group()
        return x if rules.keep(x) else "#" + digest12(x)

    def board(m):
        x = m.group(1)
        word, marks = x[0::2], x[1::2]
        return m.group() if rules.keep(word) else f"#b{digest12(word)}/{marks}"

    def spelled(m):
        x = m.group().replace(" ", "")
        return m.group() if rules.keep(x) else "#s" + digest12(x)

    s = BOARD.sub(board, s)
    if key in SPELLED_KEYS:
        s = SPELLED.sub(spelled, s)
    return WHOLE.sub(whole, s)


def mask(obj, rules, key=None):
    if isinstance(obj, str):
        return mask_text(obj, key, rules)
    if isinstance(obj, dict):
        return {k: mask(v, rules, k) for k, v in obj.items()}
    if isinstance(obj, list):
        return [mask(v, rules, key) for v in obj]
    return obj


def unmask(text, rules):
    """A text with its tokens read back: each as it was written, but STAND_IN for a blocked-run string."""
    def back(m):
        kind, h, marks = m.groups()
        x = rules.read(h)
        if kind == "s":
            return " ".join(x)
        if kind == "b":
            return "".join(a + b for a, b in zip(x, marks))
        return x
    return TOKEN.sub(back, text) if isinstance(text, str) else text


def spelled_out(obj, rules, key=None):
    """Every string keep() refuses that obj still spells out, found as mask_text finds them."""
    if isinstance(obj, str):
        return [] if mask_text(obj, key, rules) == obj else [obj]
    if isinstance(obj, dict):
        return [x for k, v in obj.items() for x in spelled_out(v, rules, k)]
    if isinstance(obj, list):
        return [x for v in obj for x in spelled_out(v, rules, key)]
    return []


def check_data(rules, data=DATA):
    """(files read, files that spell out a string keep() refuses)."""
    read, found = 0, []
    for dirpath, _, names in os.walk(data):
        for name in sorted(names):
            if not name.endswith((".json", ".jsonl")):
                continue
            path = os.path.join(dirpath, name)
            with open(path, encoding="utf-8") as f:
                text = f.read()
            objs = [json.loads(line) for line in text.splitlines() if line.strip()] if name.endswith(".jsonl") \
                else [json.loads(text)]
            read += 1
            if any(spelled_out(o, rules) for o in objs):
                found.append(os.path.relpath(path, data))
    return read, found


def main():
    read, found = check_data(Rules())
    if found:
        print("masking.py: these files spell out a string they should not: " + ", ".join(found), file=sys.stderr)
        return 1
    print(f"masking.py: {read} files, none spells out a held word, a near-held string or a blocked run")
    return 0


if __name__ == "__main__":
    sys.exit(main())
