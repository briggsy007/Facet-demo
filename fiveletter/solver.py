"""Our solver for the five-letter word game: one move for any board.

    python -I fiveletter/solver.py --stats
    python -I fiveletter/solver.py --board "l1u0n0a0r0 o1l2i0v0e2"
    python -I fiveletter/solver.py --board -        (reads the board from stdin)

The solver guesses only words of words/pool.txt. Its candidates for a board
are the pool words that fit every mark on it. Every secret word is in the
pool, so the secret word is always a candidate, and the candidates are
exactly the solver's legal moves. The solver sees only the board and the
whole pool, never which answer list a word is in.

How it picks a move:
  - One or two candidates: the first in alphabetical order.
  - More: each candidate g is scored by how it splits the candidates, that
    is by the groups of candidates c that give the same clue(g, c).
    More groups is better. On a tie, the smaller sum of squared group sizes
    wins. On a tie again, the word first in alphabetical order wins.

The rules come from game.py (clue and fits); this file does not restate them.
A clue is grouped as one base-3 number, first letter most significant.

--stats plays every pool word as the secret word, starting from the best
first move, and prints one JSON object. --board prints the solver's move for
a board in any format. Words in words/hold.sha256 are never guessed: the
pool must not hold them, and play() refuses them from any other policy.

Standard library only. The same lists always give the same output.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import game  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
WORDS = os.path.join(HERE, "words")
MAX_MOVES = 20            # safety stop: no game of ours should come near it
MAX_TABLE_BYTES = 50_000_000  # the clue table is pool size squared bytes

_WORD = re.compile(r"[a-z]{5}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
# Each clue as a base-3 number from 0 to 242: (m0, m1, m2, m3, m4) -> m0*81 + m1*27 + ...
_CODE = {marks: sum(m * 3 ** (4 - i) for i, m in enumerate(marks))
         for marks in itertools.product((0, 1, 2), repeat=5)}
SOLVED = _CODE[(2, 2, 2, 2, 2)]


def digest(word: str) -> str:
    """The sha256 hex digest that words/hold.sha256 stores for a word."""
    return hashlib.sha256(word.encode("ascii")).hexdigest()


class Solver:
    """The solver over one pool of words. Build it once; it caches the first move."""

    def __init__(self, pool, hold=()):
        words = sorted(set(pool))
        for w in words:
            if not isinstance(w, str) or not _WORD.fullmatch(w):
                raise ValueError(f"pool words must be 5 lowercase letters a-z: {w!r}")
        if not words:
            raise ValueError("the pool is empty")
        self.hold = frozenset(hold)
        held = [w for w in words if digest(w) in self.hold]
        if held:
            raise ValueError(f"{len(held)} pool word(s) are in the hold list")
        self.words = words
        self.index = {w: i for i, w in enumerate(words)}
        self._table = None    # bytes per guess: the clue code against every pool word
        self._openers = None  # the scored first moves, best first

    # Candidates and scores.

    def candidates(self, history):
        """The pool words that fit the board, in alphabetical order."""
        return [w for w in self.words if game.fits(w, history)]

    def _groups(self, g, cands):
        """Counter of clue codes for guess g over the candidate indices."""
        table = self._table
        if table is not None and g in self.index:
            row = table[self.index[g]]
            return Counter(row[c] for c in cands)
        clue, words = game.clue, self.words
        return Counter(_CODE[clue(g, words[c])] for c in cands)

    def _ranking(self, cands):
        """(word, groups, sum of squares) for every candidate, best first."""
        scored = []
        for c in cands:
            sizes = self._groups(self.words[c], cands).values()
            scored.append((self.words[c], len(sizes), sum(n * n for n in sizes)))
        scored.sort(key=lambda s: (-s[1], s[2], s[0]))
        return scored

    def _best(self, cands):
        if not cands:
            raise ValueError("no pool word fits this board")
        if len(cands) <= 2:
            return self.words[cands[0]]
        if len(cands) == len(self.words):
            return self._opening()[0][0]
        return self._ranking(cands)[0][0]

    def _indices(self, history):
        return [self.index[w] for w in self.candidates(history)]

    # The public moves.

    def best(self, history):
        """The solver's move for the board."""
        return self._best(self._indices(history))

    def best_of(self, candidates):
        """best() for a board whose fitting pool words are already known.

        candidates must be exactly the pool words that fit the board, as
        candidates(history) gives them; any order. A caller with a faster way
        to find them gets the same move as best(history).
        """
        return self._best(sorted(self.index[w] for w in candidates))

    def ranked(self, history, k):
        """The top k moves for the board, best first."""
        cands = self._indices(history)
        if len(cands) == len(self.words):
            return [s[0] for s in self._opening()[:k]]
        return [s[0] for s in self._ranking(cands)[:k]]

    def openers(self, k):
        """The top k first moves on the empty board, best first."""
        return [s[0] for s in self._opening()[:k]]

    def opener_scores(self, k):
        """The top k first moves with their number of groups and sum of squares."""
        return list(self._opening()[:k])

    def _opening(self):
        """Score the whole pool against itself once, and keep the clue table if it fits."""
        if self._openers is None:
            n = len(self.words)
            keep = n * n <= MAX_TABLE_BYTES
            clue, code, words = game.clue, _CODE, self.words
            rows = []
            scored = []
            for g in words:
                row = bytes([code[clue(g, w)] for w in words])
                if keep:
                    rows.append(row)
                sizes = Counter(row).values()
                scored.append((g, len(sizes), sum(s * s for s in sizes)))
            scored.sort(key=lambda s: (-s[1], s[2], s[0]))
            if keep:
                self._table = rows
            self._openers = scored
        return self._openers

    # Whole games.

    def play(self, answer, first=None, choose=None):
        """Play one game to the end and return its history, oldest guess first.

        Moves come from best(), except that first, if given, is the first
        move, and choose(history, candidates), if given, picks every other
        move. candidates is the list of pool words that fit the board. Any
        move must be five lowercase letters, fit the board and not be held.
        The game runs until the word is found; more than MAX_MOVES moves
        raises RuntimeError.
        """
        if answer not in self.index:
            raise ValueError(f"the secret word must be a pool word: {answer!r}")
        history = []
        cands = list(range(len(self.words)))
        while True:
            if len(history) == MAX_MOVES:
                raise RuntimeError(f"no solution for {answer!r} in {MAX_MOVES} moves")
            if not history and first is not None:
                move = first
            elif choose is not None:
                move = choose(list(history), [self.words[c] for c in cands])
            else:
                move = self._best(cands)
            self._check_move(move, history)
            marks = game.clue(move, answer)
            history.append((move, marks))
            if marks == (2, 2, 2, 2, 2):
                return history
            cands = self._narrow(cands, move, marks)

    def _check_move(self, move, history):
        if not isinstance(move, str) or not _WORD.fullmatch(move):
            raise ValueError(f"a move must be 5 lowercase letters a-z: {move!r}")
        if digest(move) in self.hold:
            raise ValueError("that move is in the hold list")
        if not game.fits(move, history):
            raise ValueError(f"{move!r} does not fit the board: {game.first_break(move, history)[1]}")

    def _narrow(self, cands, move, marks):
        """The candidates that also fit the newest guess."""
        if self._table is not None and move in self.index:
            row, k = self._table[self.index[move]], _CODE[marks]
            return [c for c in cands if row[c] == k]
        words = self.words
        return [c for c in cands if game.clue(move, words[c]) == marks]

    def stats(self, top=20):
        """Play every pool word as the secret word with best(), from the best first move."""
        opener = self.openers(1)[0]
        moves = [len(self.play(answer)) for answer in self.words]
        games = len(moves)
        hist = Counter(moves)
        return {
            "games": games,
            "mean_moves": round(sum(moves) / games, 4),
            "max_moves": max(moves),
            "histogram": {str(n): hist[n] for n in sorted(hist)},
            "solved_within_8": round(sum(1 for m in moves if m <= 8) / games, 4),
            "opener": opener,
            "openers": [{"word": w, "groups": g, "sum_squares": s}
                        for w, g, s in self.opener_scores(top)],
        }


# The lists on disk.

def read_words(path):
    """One lowercase five-letter word per line, sorted, no repeats; ValueError otherwise."""
    lines = _lines(path)
    for w in lines:
        if not _WORD.fullmatch(w):
            raise ValueError(f"{path}: not a 5-letter lowercase word: {w!r}")
    if lines != sorted(set(lines)):
        raise ValueError(f"{path}: words must be sorted with no repeats")
    return lines


def read_hold(path):
    """The set of sha256 hex digests in a hold file, one per line; lines that start with # are notes."""
    lines = [d for d in _lines(path) if not d.startswith("#")]
    for d in lines:
        if not _DIGEST.fullmatch(d):
            raise ValueError(f"{path}: not a sha256 hex digest: {d!r}")
    return set(lines)


def _lines(path):
    # newline="" keeps any CR, so a CRLF file fails the checks instead of passing quietly.
    with open(path, encoding="utf-8", newline="") as f:
        text = f.read()
    return [line for line in text.split("\n") if line != ""]


def load(words_dir=WORDS):
    """The solver over words_dir/pool.txt, holding back words_dir/hold.sha256."""
    return Solver(read_words(os.path.join(words_dir, "pool.txt")),
                  read_hold(os.path.join(words_dir, "hold.sha256")))


_default = None


def default():
    """The solver over the lists in words/, loaded once."""
    global _default
    if _default is None:
        _default = load()
    return _default


def candidates(history):
    return default().candidates(history)


def best(history):
    return default().best(history)


def ranked(history, k):
    return default().ranked(history, k)


def openers(k):
    return default().openers(k)


def play(answer, first=None, choose=None):
    return default().play(answer, first, choose)


def _write(text):
    """Write to standard output as UTF-8 bytes, so Windows keeps LF line ends."""
    buffer = getattr(sys.stdout, "buffer", None)
    if buffer is None:  # a text stream with no bytes underneath, as in the tests
        sys.stdout.write(text)
        return
    sys.stdout.flush()
    buffer.write(text.encode("utf-8"))
    buffer.flush()


def main(argv=None, solver=None):
    ap = argparse.ArgumentParser(description="Our solver for the five-letter word game.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stats", action="store_true",
                      help="play every pool word as the secret word and print one JSON object")
    mode.add_argument("--board", help='a board in any format; "-" reads it from stdin')
    args = ap.parse_args(argv)
    try:
        solver = solver or default()
    except (OSError, ValueError) as e:
        print(f"error: cannot load the word lists in {WORDS}: {e}", file=sys.stderr)
        return 1
    if args.stats:
        _write(json.dumps(solver.stats()) + "\n")
        return 0
    text = sys.stdin.read() if args.board == "-" else args.board
    try:
        history = game.parse(text)
        move = solver.best(history)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    _write(move + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
