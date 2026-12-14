"""Build the rows for whole games under the standard rules: the Proposer and the Reader.

    python -I fiveletter/play_rows.py           # write the five files below (about 9 minutes)
    python -I fiveletter/play_rows.py --check   # fail if a committed file differs from a rebuild

Under the standard rules the player has six guesses, a guess only has to be
a word in the list, and a guess need not fit the earlier marks. The rows of
split_rows.py come from the boards files, where every guess fits the board.
These rows come from whole games played under the standard rules, so the
boards look like the ones a team faces in a real game: some of them hold a
guess that did not fit.

Files, in data/:
  proposer.games.jsonl        GAMES_ROWS Proposer rows: one per board the player
                              faced at turns 2 to 6 of the walk (kinds first and
                              tried), plus OPENER_ROWS rows for the empty board.
  proposer.drill-strict.jsonl DRILL_PER_WORD rows for each word of answers_a.txt:
                              a board where that word is the only pool word that fits.
  proposer.drill-full.jsonl   the same for every word of pool.txt, the validation
                              and hidden secrets too. A Proposer trained on these
                              has seen every test secret as a word, so its games
                              won are not a held-out result.
  reader.games.jsonl          READER_GAMES Reader rows from the walk's boards,
                              those with a guess that did not fit first.
  play_manifest.json          seeds, settings, counts and sha256 of every file and input.

The walk. Games are played one after another with secrets from answers_a.txt
and a policy drawn by PLAY_MIX:
  solver  our solver: a random one of its OPENERS best first guesses, then its move.
  common  a random pool word that fits the board.
  wide    a random word of valid.txt that fits the board, never a held word.
  loose   on the empty board a random pool or valid word; then, with chance
          LOOSE_FIT, a random pool word that fits; else, with chance LOOSE_NEAR,
          a near word (a real word that fits every guess but one, and not the
          board); else a random real word that does not fit. Never a word
          already on the board.
A game stops at the secret or after MAX_GUESSES guesses. Before each guess at
turns 2 to 6, the board is offered as a row, unless it is a board of
valid.boards.jsonl or hidden.boards.jsonl (so the old validation and hidden
scores stay clean). The row's kind is drawn by GAME_KINDS; a board that
already has a first row gets a tried row. Tried words are drawn as in
split_rows.py, but never a word on the board: the team's loop skips those.
A row whose input (board and tried words) was already made is dropped.

Proposer rows have the fields of split_rows.py, plus "source" (the policy),
"secret", "unfit" (how many guesses on the board did not fit the board
before them), "target_set" and "game" (the walk game it came from):
  fit_pool  the targets are the pool words that fit the board (games rows).
  openers   the empty board: the targets are the solver's OPENERS best first
            guesses, not the whole pool, so the row teaches a good first move.
  pin       a drill row: the board fits exactly one pool word, the target.

Drill rows. For each pool word w, games with secret w are played in which the
player never guesses w (even tries: random pool words that fit; odd tries:
the solver's opener, then its best move other than w), each from
random.Random("drill:<w>:<try>"). The game is cut at the first board where w
is the only pool word that fits, if that is within DRILL_MAX_DEPTH guesses.
A board of the boards files, or one already kept for w, is skipped.

Mixes (mix_rows) are the training sets train_local.py and export.py build
from these files; see MIXES. No results are measured yet. The seeds are fixed
below, so a rebuild gives the same bytes. Standard library only.
"""

import argparse
import json
import os
import random
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # python -I leaves the script's folder off sys.path

import game  # noqa: E402
import solver  # noqa: E402
import split_rows  # noqa: E402
import team_rows  # noqa: E402
from make_rows import Lexicon  # noqa: E402
from team_rows import draw, history_of, read_jsonl, sha256, to_jsonl  # noqa: E402

WORDS = os.path.join(HERE, "words")
DATA = os.path.join(HERE, "data")

SEEDS = {"walk": 95, "openers": 96, "games_shuffle": 97, "reader_shuffle": 98}
MAX_GUESSES = 6
GAMES_ROWS = 12000     # all rows of proposer.games.jsonl, the opener rows included
OPENER_ROWS = 100
OPENERS = 20
GAME_KINDS = {"first": 0.6, "tried": 0.4}
PLAY_MIX = {"solver": 0.35, "common": 0.25, "wide": 0.15, "loose": 0.25}
LOOSE_FIT = 0.5        # chance a loose guess is a random fitting pool word
LOOSE_NEAR = 0.5       # else: chance it is a near word (fits every guess but one)
READER_GAMES = 4000
DRILL_PER_WORD = 2
DRILL_TRIES = 40
DRILL_MAX_DEPTH = 5
DRILL_ALL_FROM = 8000  # a mix of this size or more takes every drill row; smaller, rank 1 only
TRIED_MAX = split_rows.TRIED_MAX
TRIED_KINDS = split_rows.TRIED_KINDS
CACHE_BOARDS = 1500    # forget the per-board word lists past this many boards (memory only; same rows)

FILES = {"games": "proposer.games.jsonl", "drill-strict": "proposer.drill-strict.jsonl",
         "drill-full": "proposer.drill-full.jsonl", "reader": "reader.games.jsonl"}
PREFIX = {"games": "pg", "drill-strict": "ps", "drill-full": "pf", "reader": "ng"}
MANIFEST = "play_manifest.json"
POLICIES = tuple(PLAY_MIX)
SOURCES = POLICIES + ("openers",)
TARGET_SETS = ("fit_pool", "openers", "pin")
KINDS = ("first", "tried", "drill")

# The named training sets: name -> task. Sizes are counted in rows.
MIXES = {"games": "proposer", "games+drill-strict": "proposer", "games+drill-full": "proposer",
         "reader-games": "reader", "games+recover": "proposer"}
RECOVER_FILE = "proposer.recover.jsonl"  # built by recover_rows.py, not here; the mix games+recover reads it
DEFAULT_SIZE = {"proposer": 11000, "reader": 10000}
MIX_SIZES = {"games": (11000, 5000), "games+drill-strict": (11000, 5000), "games+drill-full": (11000, 5000),
             "reader-games": (10000,)}
INPUTS = ("words/valid.txt", "words/pool.txt", "words/hold.sha256", "words/answers_a.txt",
          "words/answers_v.txt", "words/answers_b.txt", "data/valid.boards.jsonl",
          "data/hidden.boards.jsonl", "data/reader.train.jsonl")


def board_key(history):
    """A board as a tuple of (guess, marks as digits)."""
    return tuple((g, "".join(str(m) for m in ms)) for g, ms in history)


class Context:
    """The lists, lexicons, solver and the boards of the boards files, loaded once."""

    def __init__(self, words_dir=WORDS, data_dir=DATA):
        self.w = team_rows.Words(words_dir, data_dir)
        self.ctx = split_rows.Boards(self.w)
        self.solver = self.ctx.solver
        self.pool_lexicon = self.ctx.pool_lexicon
        self.valid_lexicon = self.w.lexicon
        self.clean_lexicon = self.ctx.clean_lexicon
        self.answers = {k: solver.read_words(os.path.join(words_dir, f"answers_{k}.txt"))
                        for k in ("a", "v", "b")}
        self.openers = self.solver.openers(OPENERS)  # also builds the solver's clue table
        self.taken = set()
        for split in ("valid", "hidden"):
            for b in read_jsonl(os.path.join(data_dir, f"{split}.boards.jsonl")):
                if b["history"]:
                    self.taken.add(board_key(b["history"]))
        self.boards = {}  # board key -> board dict, at first sight in the walk

    def board(self, history, policy, secret, gid):
        """The board dict for a non-empty board, made at first sight."""
        key = board_key(history)
        b = self.boards.get(key)
        if b is None:
            fit = self.pool_lexicon.fitting(history)
            b = {"id": f"pb{len(self.boards) + 1:05d}", "history": [list(x) for x in key], "answer": secret,
                 "source": policy, "game": gid, "depth": len(history),
                 "fit_valid": len(self.valid_lexicon.fitting(history)), "fit_pool": len(fit),
                 "move": self.solver.best_of(fit), "unfit": unfit_count(history),
                 "left_out": key in self.taken}
            self.boards[key] = b
            self.ctx._fit[b["id"]] = fit
        return b

    def forget(self):
        """Drop the cached word lists of boards seen so far, to keep memory light. The rows stay the same."""
        if len(self.ctx._wrong) > CACHE_BOARDS:
            self.ctx._wrong.clear()
        if len(self.ctx._fit) > 4 * CACHE_BOARDS:
            self.ctx._fit.clear()


def unfit_count(history):
    """How many guesses on the board do not fit the board before them."""
    return sum(1 for k in range(len(history)) if not game.fits(history[k][0], history[:k]))


# The walk.

def walk_guess(c, rng, history, b, policy):
    """The next guess of a walk game under its policy."""
    if not history:
        if policy == "solver":
            return rng.choice(c.openers)
        if policy == "common":
            return rng.choice(c.w.pool_list)
        if policy == "wide":
            return rng.choice(c.w.clean)
        return rng.choice(c.w.pool_list) if rng.random() < 0.5 else rng.choice(c.w.clean)
    if policy == "solver":
        return b["move"]
    if policy == "common":
        return rng.choice(c.ctx.fit_pool(b))
    if policy == "wide":
        return rng.choice(c.clean_lexicon.fitting(history))
    if rng.random() < LOOSE_FIT:
        return rng.choice(c.ctx.fit_pool(b))
    on_board = {g for g, _ in history}
    near = [x for x in c.ctx.wrong(b)[0] if x not in on_board]
    if rng.random() < LOOSE_NEAR and near:
        return rng.choice(near)
    for _ in range(split_rows.SAFETY):
        x = rng.choice(c.w.clean)
        if x not in on_board and not game.fits(x, history):
            return x
    raise SystemExit(f"board {b['id']}: ran out of words that do not fit")


def game_row(c, rng, b, kind):
    """A Proposer row for a walk board: split_rows.proposer_row, with no tried word on the board."""
    tried, tried_kinds = [], []
    if kind == "tried":
        on_board = {g for g, _ in b["history"]}
        for _ in range(rng.randint(1, TRIED_MAX)):
            k, x = split_rows.rejected_word(c.ctx, rng, b, TRIED_KINDS, on_board | set(tried))
            tried.append(x)
            tried_kinds.append(k)
    targets = c.ctx.fit_pool(b)
    pick = rng.sample(targets, min(game.PROPOSER_LIST, len(targets)))
    return {"id": None, "board": b["id"], "kind": kind, "history": b["history"], "tried": tried,
            "tried_kinds": tried_kinds, "fix": None, "fix_kind": None, "fix_adds": 0,
            "random": pick, "az": sorted(targets)[:game.PROPOSER_LIST], "solver": b["move"],
            "targets": len(targets), "depth": b["depth"], "fit_valid": b["fit_valid"], "fit_pool": b["fit_pool"]}


def walk(c, board_rows, log=None):
    """Play walk games until board_rows rows are made. Returns (rows, stats)."""
    rng = random.Random(SEEDS["walk"])
    rows, seen, firsts = [], set(), set()
    turns = Counter()
    games, wins = Counter(), Counter()
    left_out = 0
    n = 0
    start = time.monotonic()
    while len(rows) < board_rows:
        n += 1
        gid = f"pw{n:05d}"
        secret = rng.choice(c.answers["a"])
        policy = draw(rng, PLAY_MIX)
        games[policy] += 1
        history = []
        for _ in range(MAX_GUESSES):
            turns[len(history)] += 1
            b = None
            if history:
                b = c.board(history, policy, secret, gid)
                if b["left_out"]:
                    left_out += 1
                elif len(rows) < board_rows:
                    key = board_key(history)
                    kind = draw(rng, GAME_KINDS)
                    if kind == "first" and key in firsts:
                        kind = "tried"
                    r = game_row(c, rng, b, kind)
                    seen_key = (json.dumps(r["history"]), tuple(r["tried"]))
                    if seen_key not in seen:
                        seen.add(seen_key)
                        if kind == "first":
                            firsts.add(key)
                        r.update(source=policy, secret=secret, unfit=b["unfit"], target_set="fit_pool", game=gid)
                        rows.append(r)
            g = walk_guess(c, rng, history, b, policy)
            history.append((g, game.clue(g, secret)))
            if g == secret:
                wins[policy] += 1
                break
        c.forget()
    if log:
        log(f"walk: {n} games, {len(rows)} board rows, {len(c.boards)} boards in {time.monotonic() - start:.1f} s")
    stats = {"games": n, "turns_by_depth": {str(d): turns[d] for d in range(MAX_GUESSES)},
             "games_by_policy": {p: games[p] for p in POLICIES}, "wins_by_policy": {p: wins[p] for p in POLICIES},
             "left_out_as_boards_files": left_out, "distinct_boards": len(c.boards)}
    return rows, stats


def opener_rows(c):
    rng = random.Random(SEEDS["openers"])
    rows = []
    for _ in range(OPENER_ROWS):
        rows.append({"id": None, "board": "openers", "kind": "first", "history": [], "tried": [], "tried_kinds": [],
                     "fix": None, "fix_kind": None, "fix_adds": 0, "random": rng.sample(c.openers, game.PROPOSER_LIST),
                     "az": sorted(c.openers)[:game.PROPOSER_LIST], "solver": c.openers[0], "targets": OPENERS,
                     "depth": 0, "fit_valid": len(c.w.valid_list), "fit_pool": len(c.w.pool_list),
                     "source": "openers", "secret": None, "unfit": 0, "target_set": "openers", "game": None})
    return rows


def number(rows, name):
    for k, r in enumerate(rows, 1):
        r["id"] = f"{PREFIX[name]}{k:05d}"
    return rows


def reader_game_rows(c, n):
    """Reader rows from the walk's boards: those with a guess that did not fit first, then the rest, in walk order."""
    boards = [b for b in c.boards.values() if not b["left_out"]]
    chosen = ([b for b in boards if b["unfit"] >= 1] + [b for b in boards if b["unfit"] == 0])[:n]
    if len(chosen) < n:
        raise SystemExit(f"reader games: only {len(chosen)} boards, {n} wanted")
    random.Random(SEEDS["reader_shuffle"]).shuffle(chosen)
    rows = [dict(split_rows.reader_row(b), unfit=b["unfit"], secret=b["answer"], game=b["game"]) for b in chosen]
    return number(rows, "reader")


# The drill.

def pin_board(c, w, rng, policy):
    """A board of a game with secret w where w is never guessed, cut where w is the only pool word that fits."""
    history = []
    while True:
        fit = c.pool_lexicon.fitting(history)
        if history and fit == [w]:
            return history
        if len(history) == DRILL_MAX_DEPTH:
            return None
        if policy == "common":
            g = rng.choice([x for x in fit if x != w])
        elif not history:
            g = rng.choice([o for o in c.openers if o != w])
        else:
            g = next(x for x in c.solver.ranked(history, 2) if x != w)
        history.append((g, game.clue(g, w)))


def drill_rows(c, words, log=None):
    """DRILL_PER_WORD rows for each word, a to z by word, then rank. Ids are not set."""
    start = time.monotonic()
    rows, tries, left_out = [], Counter(), 0
    for w in sorted(words):
        got = []
        for k in range(DRILL_TRIES):
            policy = "common" if k % 2 == 0 else "solver"
            h = pin_board(c, w, random.Random(f"drill:{w}:{k}"), policy)
            if h is None:
                continue
            key = board_key(h)
            if key in c.taken:
                left_out += 1
                continue
            if any(key == board_key(x) for x, _ in got):
                continue
            got.append((h, policy))
            if len(got) == DRILL_PER_WORD:
                tries[k + 1] += 1
                break
        if len(got) < DRILL_PER_WORD:
            raise SystemExit(f"drill: only {len(got)} boards for {w!r} in {DRILL_TRIES} tries")
        for rank, (h, policy) in enumerate(got, 1):
            rows.append({"id": None, "board": f"pin:{w}:{rank}", "kind": "drill", "history": [list(x) for x in board_key(h)],
                         "tried": [], "tried_kinds": [], "fix": None, "fix_kind": None, "fix_adds": 0,
                         "random": [w], "az": [w], "solver": w, "targets": 1, "depth": len(h),
                         "fit_valid": len(c.valid_lexicon.fitting(h)), "fit_pool": 1, "source": policy,
                         "secret": w, "unfit": 0, "rank": rank, "target_set": "pin"})
    if log:
        log(f"drill: {len(rows)} rows for {len(words)} words in {time.monotonic() - start:.1f} s")
    return rows, {"most_tries": max(tries) if tries else 0, "left_out_as_boards_files": left_out}


# Checks, run on every row at build time (and by the tests on the committed files).

def check_rows(c, name, rows, memo=None):
    """Raise SystemExit when a row of the named file breaks a rule.

    memo, a dict, keeps what the word lists say about each board between calls.
    """
    seen = set()
    memo = {} if memo is None else memo
    solver_moves, fits = memo.setdefault("solver", {}), memo.setdefault("fits", {})
    for r in rows:
        rid = r["id"]
        h = history_of(r)
        if name == "reader":
            if r["depth"] != len(h) or not 1 <= len(h) <= MAX_GUESSES - 1:
                raise SystemExit(f"row {rid}: depth is wrong")
        key = board_key(h)
        if key not in fits:  # worked out once per board, from the word lists
            fits[key] = (len(c.valid_lexicon.fitting(h)), c.pool_lexicon.fitting(h), unfit_count(h))
        fit_valid, fit, unfit = fits[key]
        if h and key in c.taken:
            raise SystemExit(f"row {rid}: the board is a board of the validation or hidden boards file")
        for g, ms in h:
            if g in c.w.held:
                raise SystemExit(f"row {rid}: a held word is on the board")
            if r["secret"] is not None and game.clue(g, r["secret"]) != ms:
                raise SystemExit(f"row {rid}: the marks do not follow from the secret")
            if g == r["secret"]:
                raise SystemExit(f"row {rid}: the secret is a guess on its own board")
        if r["unfit"] != unfit:
            raise SystemExit(f"row {rid}: unfit is wrong")
        if r["fit_valid"] != fit_valid or r["fit_pool"] != len(fit):
            raise SystemExit(f"row {rid}: fit counts are wrong")
        if name == "reader":
            if key in seen:
                raise SystemExit(f"row {rid}: the same board twice")
            seen.add(key)
            want = c.valid_lexicon.fitting(h)
            for wording in game.NOTE_WORDINGS:
                if game.fitting_by_notes(game.parse_notes(game.notes(h, wording)), c.valid_lexicon) != want:
                    raise SystemExit(f"row {rid}: the {wording} notes do not hold the board")
            continue
        split_rows.check_proposer_row(c.ctx, r)
        if r["fix"] is not None or r["kind"] not in KINDS:
            raise SystemExit(f"row {rid}: kind or fix is wrong")
        if r["az"] != sorted(r["az"]) or any(x in c.w.held for x in r["tried"]):
            raise SystemExit(f"row {rid}: az order or tried words are wrong")
        if any(g in r["tried"] for g, _ in h):
            raise SystemExit(f"row {rid}: a tried word is on the board")
        if r["target_set"] == "openers":
            ok = (not h and r["kind"] == "first" and not r["tried"] and r["depth"] == 0
                  and set(r["random"]) <= set(c.openers) and r["az"] == sorted(c.openers)[:game.PROPOSER_LIST]
                  and r["solver"] == c.openers[0] and r["targets"] == OPENERS)
        elif r["target_set"] == "pin":
            w = r["secret"]
            ok = (name != "games" and r["kind"] == "drill" and fit == [w] and r["random"] == r["az"] == [w]
                  and r["solver"] == w and r["targets"] == 1 and not r["tried"] and 1 <= len(h) <= DRILL_MAX_DEPTH)
        elif r["target_set"] == "fit_pool":
            if key not in solver_moves:
                solver_moves[key] = c.solver.best_of(fit)
            ok = (name == "games" and 1 <= len(h) <= MAX_GUESSES - 1 and r["depth"] == len(h)
                  and r["targets"] == len(fit) and r["az"] == fit[:game.PROPOSER_LIST]
                  and r["solver"] == solver_moves[key] and (r["kind"] == "first") == (not r["tried"]))
        else:
            ok = False
        if not ok or r["depth"] != len(h):
            raise SystemExit(f"row {rid}: the targets do not follow the {r['target_set']} rule")
        input_key = (json.dumps(r["history"]), tuple(r["tried"]))
        if input_key in seen and r["target_set"] != "openers":
            raise SystemExit(f"row {rid}: the same input twice")
        seen.add(input_key)


# Mixes.

def _mix(name, size, rows):
    """The rows of a named mix from {"games", "drill-strict", "drill-full", "reader", "reader-train": rows}."""
    if name not in MIXES:
        raise ValueError(f"unknown mix {name!r}; use one of {', '.join(MIXES)}")
    if not isinstance(size, int) or isinstance(size, bool):
        raise ValueError(f"the size of a mix is a whole number, not {size!r}")
    if name == "reader-games":
        reader, extra = rows["reader"], rows["reader-train"]
        if not len(reader) < size <= len(reader) + len(extra):
            raise ValueError(f"mix reader-games takes {len(reader) + 1} to {len(reader) + len(extra)} rows, not {size}")
        out = reader + extra[:size - len(reader)]
    elif name == "games+recover":
        games, recover = rows["games"], rows["recover"]
        n = size - len(recover)
        if not 1 <= n <= len(games):
            raise ValueError(f"mix {name} at {size} rows leaves {n} games rows; it takes 1 to {len(games)}")
        out = recover + games[:n]
    else:
        games = rows["games"]
        drill = []
        if name != "games":
            drill = rows[name.split("+", 1)[1]]
            if size < DRILL_ALL_FROM:
                drill = [r for r in drill if r["rank"] == 1]
        n = size - len(drill)
        if not 1 <= n <= len(games):
            raise ValueError(f"mix {name} at {size} rows leaves {n} games rows; it takes 1 to {len(games)}")
        if name == "games":
            return games[:n]
        out = drill + games[:n]
    out = list(out)
    random.Random(f"mix:{name}:{size}").shuffle(out)
    return out


def _mix_inputs(name, data_dir):
    names = {"games": ["games"], "games+drill-strict": ["games", "drill-strict"],
             "games+drill-full": ["games", "drill-full"], "reader-games": ["reader"],
             "games+recover": ["games"]}.get(name, [])
    rows = {k: read_jsonl(os.path.join(data_dir, FILES[k])) for k in names}
    if name == "reader-games":
        rows["reader-train"] = read_jsonl(os.path.join(data_dir, "reader.train.jsonl"))
    if name == "games+recover":
        rows["recover"] = read_jsonl(os.path.join(data_dir, RECOVER_FILE))
    return rows


def mix_rows(name, size, data_dir=DATA):
    """The rows of a named mix, built from the committed files.

    games                 the first size rows of proposer.games.jsonl.
    games+drill-strict    the drill rows of proposer.drill-strict.jsonl (all of them
    games+drill-full      when size >= DRILL_ALL_FROM, else rank 1 only), then the first
                          rows of proposer.games.jsonl up to size; shuffled.
    reader-games          every row of reader.games.jsonl, then the first rows of
                          reader.train.jsonl up to size; shuffled.
    games+recover         every row of proposer.recover.jsonl (recover_rows.py), then the
                          first rows of proposer.games.jsonl up to size; shuffled.
    ValueError for an unknown name or a size the files cannot fill.
    """
    if name not in MIXES:
        raise ValueError(f"unknown mix {name!r}; use one of {', '.join(MIXES)}")
    return _mix(name, size, _mix_inputs(name, data_dir))


# Statistics for the manifest.

def ordered_tally(values, keys):
    out = Counter(values)
    return {k: out[k] for k in keys if k in out}


def rows_info(rows, data=None, pool_list=None):
    n = len(rows)
    info = {"rows": n}
    if data is not None:
        info["sha256"] = sha256(data)
    info["by_depth"] = split_rows.by_depth(rows)
    info["by_fit_valid"] = split_rows.by_fit_valid(rows)
    info["by_source"] = ordered_tally((r["source"] for r in rows), SOURCES)
    info["unfit_share"] = round(sum(1 for r in rows if r.get("unfit", 0) >= 1) / n, 4) if n else None
    if "kind" in rows[0]:
        info["by_kind"] = ordered_tally((r["kind"] for r in rows), KINDS)
        info["by_target_set"] = ordered_tally((r["target_set"] for r in rows), TARGET_SETS)
        info["by_tried_kind"] = ordered_tally((k for r in rows for k in r["tried_kinds"]), split_rows.REJECT_KINDS)
        if pool_list is not None:
            info["target_cover"] = split_rows.target_cover(rows, pool_list)
    return info


def build(words_dir=WORDS, data_dir=DATA, log=None, games_rows=GAMES_ROWS, reader_rows=READER_GAMES,
          drill_words=None):
    """The bytes of every file, by file name. drill_words limits the drill to those words (for tests)."""
    if games_rows <= OPENER_ROWS or reader_rows < 1:
        raise ValueError(f"games_rows must be more than {OPENER_ROWS} and reader_rows 1 or more")
    c = Context(words_dir, data_dir)
    rows = {}
    board_rows, walk_stats = walk(c, games_rows - OPENER_ROWS, log)
    games = board_rows + opener_rows(c)
    random.Random(SEEDS["games_shuffle"]).shuffle(games)
    rows["games"] = number(games, "games")
    rows["reader"] = reader_game_rows(c, reader_rows)
    words = c.w.pool_list if drill_words is None else sorted(set(drill_words))
    for w in words:
        if w not in c.w.pool:
            raise ValueError(f"drill word {w!r} is not a pool word")
    drill, drill_stats = drill_rows(c, words, log)
    strict_words = set(c.answers["a"])
    rows["drill-strict"] = number([dict(r) for r in drill if r["secret"] in strict_words], "drill-strict")
    rows["drill-full"] = number([dict(r) for r in drill], "drill-full")
    start = time.monotonic()
    memo = {}
    for name in ("games", "drill-strict", "drill-full", "reader"):
        check_rows(c, name, rows[name], memo)
    held_out = set(c.answers["v"]) | set(c.answers["b"])
    if any(x in held_out for r in rows["drill-strict"] for x in r["random"] + r["az"] + [r["solver"]]):
        raise SystemExit("drill-strict: a validation or hidden secret is a target")
    if log:
        log(f"checks in {time.monotonic() - start:.1f} s")
    files, info = {}, {}
    for name in ("games", "drill-strict", "drill-full", "reader"):
        fname = FILES[name]
        files[fname] = to_jsonl(rows[name])
        info[fname] = rows_info(rows[name], files[fname], None if name == "reader" else c.w.pool_list)
        if name.startswith("drill"):
            info[fname]["words"] = len({r["secret"] for r in rows[name]})
    full = games_rows == GAMES_ROWS and reader_rows == READER_GAMES and drill_words is None
    mixes = None
    if full:
        rows["reader-train"] = read_jsonl(os.path.join(data_dir, "reader.train.jsonl"))
        mixes = {}
        for name, sizes in MIX_SIZES.items():
            for size in sizes:
                got = _mix(name, size, rows)
                m = {"rows": len(got), "from_file": dict(sorted(Counter(r["id"][:2] for r in got).items()))}
                m.update({k: v for k, v in rows_info(got, None, None if name == "reader-games"
                                                       else c.w.pool_list).items() if k != "rows"})
                mixes[f"{name}:{size}"] = m
    inputs = {}
    for name in INPUTS:
        folder, base = name.split("/")
        with open(os.path.join(words_dir if folder == "words" else data_dir, base), "rb") as f:
            inputs[name] = sha256(f.read())
    manifest = {
        "seeds": SEEDS,
        "max_guesses": MAX_GUESSES,
        "games_rows": games_rows,
        "opener_rows": OPENER_ROWS,
        "openers": c.openers,
        "game_kinds": GAME_KINDS,
        "play_mix": PLAY_MIX,
        "loose_fit": LOOSE_FIT,
        "loose_near": LOOSE_NEAR,
        "tried_kinds": TRIED_KINDS,
        "tried_max": TRIED_MAX,
        "list": game.PROPOSER_LIST,
        "reader_games": reader_rows,
        "drill_per_word": DRILL_PER_WORD,
        "drill_tries": DRILL_TRIES,
        "drill_max_depth": DRILL_MAX_DEPTH,
        "drill_all_from": DRILL_ALL_FROM,
        "walk": walk_stats,
        "drill": drill_stats,
        "files": info,
        "mixes": mixes,
        "split_blocked_runs_sha256": sha256("".join(d + "\n" for d in sorted(split_rows.SPLIT_BLOCKED_RUNS))
                                            .encode("ascii")),
        "inputs": inputs,
    }
    files[MANIFEST] = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    return files


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the Proposer and Reader rows for whole games.")
    ap.add_argument("--check", action="store_true",
                    help="rebuild in memory and fail if any committed file differs")
    args = ap.parse_args(argv)
    start = time.monotonic()
    files = build(log=lambda s: print(s, file=sys.stderr))
    bad = []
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
