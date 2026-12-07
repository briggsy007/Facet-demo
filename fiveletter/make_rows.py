"""Build the boards files for the five-letter word game.

    python -I fiveletter/make_rows.py           # write data/*.boards.jsonl and data/manifest.json
    python -I fiveletter/make_rows.py --check   # fail if a committed file differs from a rebuild

One game gives one board. Pick a secret word and a source policy, play until
the word is found, then cut the game at a random depth d: the board is the
first d guesses with their marks, and its move is the solver's move for it.

Source policies (the "source" field) for the guesses on a board:
  solver  our solver plays; its first move is one of its 20 best openers,
          drawn at random.
  common  every guess is a random pool word that fits the board so far.
  wide    every guess is a random word of valid.txt that fits the board so
          far, never a held word.

Depth: for train and valid, any of 0 to (game length - 1), 0 being the empty
board. For hidden, any of 1 to (game length - 1); a game of length 1 is
played again. So a board never holds its own secret word.

The files, built in this order so that no board (the same guesses with the
same marks, in the same order) is in two files, except the empty board:
  hidden.boards.jsonl  300 boards from answers_b.txt, each from a different
                       secret word, 100 from each source.
  valid.boards.jsonl   1,000 boards from answers_v.txt.
  train.boards.jsonl   20,000 boards from answers_a.txt.
Train and valid draw the source of each game 40% solver, 30% common, 30%
wide, and skip a board already taken. Every board in a file is distinct.
The empty board is the first board of every game, so it may appear once in
valid and once in train; hidden never has it.

fit_valid and fit_pool count the words of valid.txt and of pool.txt that fit
the board. Every move is checked with grader.py in both board formats.
manifest.json records the seeds, the counts, the sha256 of every data file
and word list, and the solver's stats.

The seeds are fixed below, so a rebuild gives the same bytes. Standard
library only.
"""

import argparse
import hashlib
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # python -I leaves the script's folder off sys.path

import game  # noqa: E402
import score  # noqa: E402
import solver  # noqa: E402

WORDS = os.path.join(HERE, "words")
DATA = os.path.join(HERE, "data")
LISTS = ("valid.txt", "pool.txt", "answers_a.txt", "answers_v.txt", "answers_b.txt", "hold.sha256")

SEEDS = {"hidden": 51, "valid": 52, "train": 53}
SOURCES = ("solver", "common", "wide")
MIX = {"solver": 0.4, "common": 0.3, "wide": 0.3}
OPENERS = 20
# (file name, answer list, boards, id prefix, id digits), in build order.
PLAN = (
    ("hidden", "answers_b.txt", 300, "h", 3),
    ("valid", "answers_v.txt", 1000, "v", 4),
    ("train", "answers_a.txt", 20000, "t", 5),
)
HIDDEN_PER_SOURCE = 100
HIDDEN_TRIES = 20  # games per secret word before hidden moves on to the next word


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def marks_text(marks):
    return "".join(str(m) for m in marks)


class Lexicon:
    """A word list with letter indexes, to find the words that fit a board fast.

    The indexes only narrow the search, with facts every fitting word must
    obey: a letter marked 2 is in that spot; a letter marked 1 or 0 is not in
    that spot; a letter marked 1 or 2 somewhere in the guess is in the word;
    a letter marked only 0 is not. game.fits makes the final call on every
    word left, so the rules stay in game.py.
    """

    def __init__(self, words):
        self.words = list(words)
        self.at = [{c: set() for c in game.LETTERS} for _ in range(game.SIZE)]
        self.has = {c: set() for c in game.LETTERS}
        for n, w in enumerate(self.words):
            for i, c in enumerate(w):
                self.at[i][c].add(n)
                self.has[c].add(n)

    def fitting(self, history):
        """The words that fit the board, in list order."""
        if not history:
            return list(self.words)
        keep = None
        for guess, marks in history:
            for i, (c, m) in enumerate(zip(guess, marks)):
                if m == 2:
                    keep = set(self.at[i][c]) if keep is None else keep & self.at[i][c]
            for c in dict.fromkeys(guess):
                if any(g == c and m > 0 for g, m in zip(guess, marks)):
                    keep = set(self.has[c]) if keep is None else keep & self.has[c]
            if keep is None:
                keep = set(range(len(self.words)))
            for i, (c, m) in enumerate(zip(guess, marks)):
                if m != 2:
                    keep -= self.at[i][c]
            for c in dict.fromkeys(guess):
                if not any(g == c and m > 0 for g, m in zip(guess, marks)):
                    keep -= self.has[c]
        return [self.words[n] for n in sorted(keep) if game.fits(self.words[n], history)]


class Builder:
    """The word lists, the solver and the grader, loaded once."""

    def __init__(self, words_dir=WORDS):
        read = solver.read_words
        self.valid_words = read(os.path.join(words_dir, "valid.txt"))
        self.pool_words = read(os.path.join(words_dir, "pool.txt"))
        self.answers = {name: read(os.path.join(words_dir, name))
                        for name in ("answers_a.txt", "answers_v.txt", "answers_b.txt")}
        self.solver = solver.load(words_dir)
        hold = self.solver.hold
        self.held = {w for w in self.valid_words if solver.digest(w) in hold}
        self.valid = Lexicon(self.valid_words)
        self.pool = Lexicon(self.pool_words)
        self.openers = self.solver.openers(OPENERS)
        if not os.path.exists(score.DEFAULT_GRADER):
            raise SystemExit("no grader.py; build it with python -I fiveletter/build_grader.py")
        self.grader = score.load_grader(score.DEFAULT_GRADER)

    def play(self, rng, answer, source):
        """One whole game, as a list of (guess, marks tuple), oldest first."""
        if source == "solver":
            first = rng.choice(self.openers)
            return [(g, tuple(m)) for g, m in self.solver.play(answer, first=first)]
        history = []
        while True:
            if source == "common":
                options = self.pool.fitting(history)
            else:
                options = [w for w in self.valid.fitting(history) if w not in self.held]
            move = rng.choice(options)
            marks = game.clue(move, answer)
            history.append((move, marks))
            if move == answer:
                return history

    def row(self, key, history, answer, source):
        """One board row; stops the build if a fact every row must hold is false."""
        # The same move as self.solver.best(history), which finds the pool
        # words that fit with game.fits over the whole pool; the Lexicon finds
        # the same words faster. test_rows.py checks the two agree.
        cands = self.pool.fitting(history)
        move = self.solver.best_of(cands)
        if answer in [g for g, _ in history]:
            raise SystemExit(f"{key}: the board holds its own secret word")
        if any(game.clue(g, answer) != tuple(m) for g, m in history):
            raise SystemExit(f"{key}: a mark on the board does not match the secret word")
        if move not in self.solver.index or not game.fits(move, history):
            raise SystemExit(f"{key}: the solver's move {move!r} does not fit")
        for fmt in game.FORMATS:
            ok, reason = self.grader.check({"input": game.render(history, fmt), "output": move})
            if not ok:
                raise SystemExit(f"{key}: grader.py fails the solver's move in {fmt}: {reason}")
        return {
            "id": key,
            "history": [[g, marks_text(m)] for g, m in history],
            "move": move,
            "answer": answer,
            "source": source,
            "depth": len(history),
            "fit_valid": len(self.valid.fitting(history)),
            "fit_pool": len(cands),
        }


def board_key(history):
    return tuple((g, marks_text(m)) for g, m in history)


def draw_source(rng):
    r = rng.random()
    for source in SOURCES:
        r -= MIX[source]
        if r < 0:
            return source
    return SOURCES[-1]


def build_hidden(b, rng, answers, n, prefix, digits, taken):
    """n boards, each from a different secret word, n / 3 from each source."""
    order = list(answers)
    rng.shuffle(order)
    plan = [s for s in SOURCES for _ in range(n // len(SOURCES))]
    rng.shuffle(plan)
    words = iter(order)
    rows, games = [], 0
    for source in plan:
        board = None
        while board is None:
            answer = next(words, None)
            if answer is None:
                raise SystemExit("hidden: ran out of secret words")
            for _ in range(HIDDEN_TRIES):
                history = b.play(rng, answer, source)
                games += 1
                if len(history) < 2:
                    continue
                cut = history[:rng.randint(1, len(history) - 1)]
                if board_key(cut) not in taken:
                    board = cut
                    break
        taken.add(board_key(board))
        rows.append(b.row(f"{prefix}{len(rows) + 1:0{digits}d}", board, answer, source))
    return rows, games


def build_drawn(b, rng, answers, n, prefix, digits, taken):
    """n boards from games with a random secret word and a source drawn from MIX."""
    rows, games = [], 0
    while len(rows) < n:
        answer = rng.choice(answers)
        source = draw_source(rng)
        history = b.play(rng, answer, source)
        games += 1
        cut = history[:rng.randint(0, len(history) - 1)]
        key = board_key(cut)
        if key in taken:
            continue
        taken.add(key)
        rows.append(b.row(f"{prefix}{len(rows) + 1:0{digits}d}", cut, answer, source))
    return rows, games


def to_jsonl(rows):
    return "".join(json.dumps(r) + "\n" for r in rows).encode("utf-8")


def counts(rows, field):
    out = {}
    for r in rows:
        out[r[field]] = out.get(r[field], 0) + 1
    return {str(k): out[k] for k in sorted(out)}


def fit_bins(rows):
    out = {}
    for r in rows:
        name = score.fit_bin(r["fit_valid"])
        out[name] = out.get(name, 0) + 1
    names = [name for name, _, _ in score.BINS] + ["other"]
    return {name: out[name] for name in names if name in out}


def build(words_dir=WORDS, log=None):
    """The bytes of every data file, by file name."""
    b = Builder(words_dir)
    taken = set()
    files, info, rows_by = {}, {}, {}
    for name, answers_file, n, prefix, digits in PLAN:
        start = time.monotonic()
        rng = random.Random(SEEDS[name])
        if name == "train":
            taken.discard(())  # the empty board may be in valid and in train
        make = build_hidden if name == "hidden" else build_drawn
        rows, games = make(b, rng, b.answers[answers_file], n, prefix, digits, taken)
        data = to_jsonl(rows)
        fname = f"{name}.boards.jsonl"
        files[fname] = data
        rows_by[name] = rows
        info[fname] = {
            "answers": answers_file,
            "rows": len(rows),
            "games_played": games,
            "sha256": sha256(data),
            "by_source": counts(rows, "source"),
            "by_depth": {k: v for k, v in sorted(counts(rows, "depth").items(), key=lambda kv: int(kv[0]))},
            "by_fit_valid": fit_bins(rows),
        }
        if log:
            log(f"{fname}: {len(rows)} boards from {games} games in {time.monotonic() - start:.1f} s")
    hidden_two = {board_key_text(r["history"][:2]) for r in rows_by["hidden"] if r["depth"] >= 2}
    shared = sum(1 for r in rows_by["train"]
                 if r["depth"] >= 2 and board_key_text(r["history"][:2]) in hidden_two)
    lists = {}
    for name in LISTS:
        with open(os.path.join(words_dir, name), "rb") as f:
            lists[name] = sha256(f.read())
    manifest = {
        "seeds": SEEDS,
        "mix": MIX,
        "openers": OPENERS,
        "files": info,
        "train_boards_sharing_first_two_guesses_with_a_hidden_board": shared,
        "word_lists": lists,
        "solver_stats": b.solver.stats(),
    }
    files["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    return files


def board_key_text(history):
    return tuple(tuple(pair) for pair in history)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the boards files for the five-letter word game.")
    ap.add_argument("--check", action="store_true",
                    help="rebuild in memory and fail if any committed file differs")
    args = ap.parse_args(argv)
    start = time.monotonic()
    files = build(log=lambda s: print(s, file=sys.stderr))
    bad = []
    if not args.check:
        os.makedirs(DATA, exist_ok=True)
    for name, data in files.items():
        path = os.path.join(DATA, name)
        if args.check:
            try:
                with open(path, "rb") as f:
                    same = f.read() == data
            except FileNotFoundError:
                same = False
            print(f"{name}: {'same' if same else 'DIFFERS'}")
            if not same:
                bad.append(name)
        else:
            with open(path, "wb") as f:
                f.write(data)
            print(f"wrote {name}: {len(data)} bytes, sha256 {sha256(data)}")
    print(f"took {time.monotonic() - start:.0f} s", file=sys.stderr)
    if bad:
        print("differs from the rebuild: " + ", ".join(bad), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
