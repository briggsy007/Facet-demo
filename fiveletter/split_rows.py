"""Build the rows for the split team: the Reader and the Proposer.

    python -I fiveletter/split_rows.py           # write data/reader.*.jsonl, data/proposer.*.jsonl, data/split_manifest.json
    python -I fiveletter/split_rows.py --check   # fail if a committed file differs from a rebuild

The split team divides the player's move in two. The Reader reads the board
and writes notes about it (game.notes). The Proposer reads the notes, and the
words already rejected, and lists common words that fit. The rows are
format-neutral, like the boards files; export.py writes them as upload rows
in one of the formats in game.READER_FORMATS or game.PROPOSER_FORMATS.

No new boards are made. Every row comes from a board of the three boards
files, and a row keeps the split of its board: train rows from
train.boards.jsonl, validation rows from valid.boards.jsonl, hidden rows from
hidden.boards.jsonl. make_rows.py already keeps every board in one file only
(the empty board may be in train and valid).

Reader rows: {"id", "board", "history", "depth", "fit_valid", "fit_pool", "source"}.
Its label is game.notes(history, wording, words), made by export.py.
  train   every train board of depth READER_DEEP or more, then the empty
          board, then shallower boards in a shuffled order until there are
          READER_TRAIN rows; then the rows are shuffled.
  valid, hidden   every board of the file, in file order.

Proposer rows: {"id", "board", "kind", "history", "tried", "tried_kinds",
"fix", "fix_kind", "fix_adds", "random", "az", "solver", "targets", "depth",
"fit_valid", "fit_pool"}. Kinds:
  first   nothing tried yet.
  tried   1 to TRIED_MAX words already rejected (none of them fits the board).
  repair  a rejected word to fix (fix), plus 0 to TRIED_MAX - 1 other
          rejected words; fix is in tried too.
The target set is the pool words that fit the board; on a repair row, only
those that match game.repair_pattern(facts, fix): the board's fixed letters,
plus the fix word's letters that the notes still need, where it has them.
Every row carries the targets of every variant:
  random  up to PROPOSER_LIST target words, drawn at random, in the order drawn.
  az      the first PROPOSER_LIST target words in a to z order.
  solver  the board's move (first and tried rows), or the solver's choice
          among the targets (repair rows).
targets is the size of the target set; fix_adds is how many letters the repair
pattern adds to the fixed ones (0 on first and tried rows).

A rejected word is drawn by kind (TRIED_KINDS for tried words, FIX_KINDS for
the fix word):
  near     a real word that fits every guess on the board but one.
  keep     a real word that keeps every letter marked 2, and does not fit.
  nonword  a one-letter change of a pool word that fits, not in valid.txt,
           that does not fit the board.
  random   a real word that does not fit, used when the kind drawn has no
           option left.
Train boards are drawn by weight, 1 + (fit_valid <= TIGHT) + (depth >= 3), so
tight and deep boards come up more often. Validation and hidden rows are
kind first, one per board, in file order.

No held word is ever a target, a tried word or a fix word. Every made-up
string is not in valid.txt, looks like a word, is never one letter away from
a held word, and holds none of team_rows.BLOCKED_RUNS or SPLIT_BLOCKED_RUNS. The seeds are fixed
below, so a rebuild gives the same bytes. No results are measured yet.
Standard library only.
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
import score  # noqa: E402
import solver  # noqa: E402
import team_rows  # noqa: E402
from make_rows import Lexicon  # noqa: E402
from team_rows import counts_for, draw, history_of, read_jsonl, sha256, to_jsonl  # noqa: E402

WORDS = os.path.join(HERE, "words")
DATA = os.path.join(HERE, "data")
LISTS = ("valid.txt", "pool.txt", "hold.sha256")
SPLITS = ("train", "valid", "hidden")
PREFIX = {"train": ("t", 5), "valid": ("v", 4), "hidden": ("h", 3)}

SEEDS = {"reader": {"train": 91}, "proposer": {"train": 92, "valid": 93, "hidden": 94}}
READER_TRAIN = 12000
READER_DEEP = 3        # every train board this deep or deeper is a Reader row
PROPOSER_TRAIN = 20000
PROPOSER_MIX = {"first": 0.40, "tried": 0.40, "repair": 0.20}
TRIED_KINDS = {"near": 0.6, "keep": 0.3, "nonword": 0.1}
FIX_KINDS = {"near": 0.7, "keep": 0.2, "nonword": 0.1}
TRIED_MAX = 16         # the most rejected words on a row
REPAIR_SPARE = 200     # extra boards drawn for repair rows, in case a board gives none
TIGHT = 5              # a board is tight when at most this many words of valid.txt fit it
TRIES = 50             # draws per made-up string, and per fix word
WEIGHT_RULE = "1 + (fit_valid <= 5) + (depth >= 3)"
TARGET_VARIANTS = ("list-random", "list-az", "one-random", "one-solver")
REJECT_KINDS = ("near", "keep", "nonword", "random")
SAFETY = 1_000_000     # safety stop for the random-word draw

# Crude letter runs no made-up string here may hold, beyond team_rows.BLOCKED_RUNS. Kept as
# sha256 digests, like words/hold.sha256, so the code never spells one out. They are kept
# here, not in team_rows.py, so the referee and word-check rows stay as they are.
SPLIT_BLOCKED_RUNS = frozenset((
    "83ebccea9fff4079ead732d05b9a762edbcda1cf3eab78bc7f3512abed918ab0",
))


def blocked(s):
    """True when s holds a run of team_rows.BLOCKED_RUNS or of SPLIT_BLOCKED_RUNS."""
    return team_rows.has_blocked_run(s) or any(
        solver.digest(s[i:i + n]) in SPLIT_BLOCKED_RUNS
        for n in team_rows.BLOCKED_RUN_SIZES for i in range(len(s) - n + 1))


def weight(board):
    return 1 + (board["fit_valid"] <= TIGHT) + (board["depth"] >= 3)


def keyed_draw(rng, boards, n, kind):
    """Board indexes drawn without replacement by weight, largest key first.

    Every eligible board, in file order, gets the key rng.random() ** (1 / weight);
    the n largest keys win, ties by file order. The empty board gets key 2.0 for
    first rows (always in) and is never drawn for tried or repair rows.
    """
    keyed = []
    for k, b in enumerate(boards):
        if not b["history"]:
            if kind == "first":
                keyed.append((2.0, k))
            continue
        keyed.append((rng.random() ** (1.0 / weight(b)), k))
    keyed.sort(key=lambda x: (-x[0], x[1]))
    return [k for _, k in keyed[:n]]


class Boards:
    """Per-board facts the rows need, worked out once per board."""

    def __init__(self, w):
        self.w = w
        self.pool_lexicon = Lexicon(w.pool_list)
        self.clean_lexicon = Lexicon(w.clean)
        self.solver = solver.load()
        self._fit = {}
        self._wrong = {}

    def fit_pool(self, b):
        """The pool words that fit the board, in a to z order."""
        key = b["id"]
        if key not in self._fit:
            fit = self.pool_lexicon.fitting(history_of(b))
            if len(fit) != b["fit_pool"]:
                raise SystemExit(f"board {key}: {len(fit)} pool words fit, the file says {b['fit_pool']}")
            self._fit[key] = fit
        return self._fit[key]

    def wrong(self, b):
        """(near, near pool words, keep) for the board: sorted lists of clean words that do not fit."""
        key = b["id"]
        if key not in self._wrong:
            h = history_of(b)
            fit = set(self.clean_lexicon.fitting(h))
            near = set()
            for j in range(len(h)):
                near.update(self.clean_lexicon.fitting(h[:j] + h[j + 1:]))
            near = sorted(near - fit)
            ids = None
            for i, c in enumerate(game.facts(h)["fixed"]):
                if c:
                    ids = set(self.clean_lexicon.at[i][c]) if ids is None else ids & self.clean_lexicon.at[i][c]
            keep = [] if ids is None else [x for x in (self.clean_lexicon.words[n] for n in sorted(ids))
                                           if x not in fit]
            self._wrong[key] = (near, [x for x in near if x in self.w.pool], keep)
        return self._wrong[key]


def choose(rng, options, taken):
    """A random word of options not in taken, or None when none is left."""
    if not options:
        return None
    x = rng.choice(options)
    if x not in taken:
        return x
    left = [y for y in options if y not in taken]
    return rng.choice(left) if left else None


def rejected_word(ctx, rng, b, kinds, taken):
    """(kind, word): a word that does not fit the board and is not in taken."""
    w = ctx.w
    h = history_of(b)
    kind = draw(rng, kinds)
    if kind == "near":
        near, near_pool, _ = ctx.wrong(b)
        x = None
        if near_pool and rng.random() < 0.5:
            x = choose(rng, near_pool, taken)
        if x is None:
            x = choose(rng, near, taken)
        if x is not None:
            return kind, x
    elif kind == "keep":
        x = choose(rng, ctx.wrong(b)[2], taken)
        if x is not None:
            return kind, x
    else:
        fit = ctx.fit_pool(b)
        for _ in range(TRIES):
            x = team_rows.change(rng, rng.choice(fit), 1)
            if (x not in w.valid and x not in w.near_held and w.looks_like_a_word(x)
                    and not blocked(x) and not game.fits(x, h) and x not in taken):
                return kind, x
    for _ in range(SAFETY):
        x = rng.choice(w.clean)
        if x not in taken and not game.fits(x, h):
            return "random", x
    raise SystemExit(f"board {b['id']}: ran out of rejected words")


def matches(word, pattern):
    return all(not c or word[i] == c for i, c in enumerate(pattern))


def repair_fix(ctx, rng, b):
    """(fix kind, fix, targets, letters added) for a repair row, or None when no fix word gives targets."""
    facts = game.facts(history_of(b))
    fixed = sum(1 for c in facts["fixed"] if c)
    fit = ctx.fit_pool(b)
    first = None
    for _ in range(TRIES):
        kind, fix = rejected_word(ctx, rng, b, FIX_KINDS, set())
        pattern = game.repair_pattern(facts, fix)
        targets = [x for x in fit if matches(x, pattern)]
        if not targets:
            continue
        adds = sum(1 for c in pattern if c) - fixed
        if adds > 0:
            return kind, fix, targets, adds
        if first is None:
            first = (kind, fix, targets, adds)
    return first


def proposer_row(ctx, rng, b, kind):
    """One proposer row for the board, or None (a repair row with no fix word that gives targets)."""
    tried, tried_kinds, fix, fix_kind, fix_adds = [], [], None, None, 0
    targets = list(ctx.fit_pool(b))
    if kind == "tried":
        for _ in range(rng.randint(1, TRIED_MAX)):
            k, x = rejected_word(ctx, rng, b, TRIED_KINDS, set(tried))
            tried.append(x)
            tried_kinds.append(k)
    elif kind == "repair":
        got = repair_fix(ctx, rng, b)
        if got is None:
            return None
        fix_kind, fix, targets, fix_adds = got
        pairs = [(fix_kind, fix)]
        for _ in range(rng.randint(0, TRIED_MAX - 1)):
            pairs.append(rejected_word(ctx, rng, b, TRIED_KINDS, {x for _, x in pairs}))
        rng.shuffle(pairs)
        tried_kinds = [k for k, _ in pairs]
        tried = [x for _, x in pairs]
    pick = rng.sample(targets, min(game.PROPOSER_LIST, len(targets)))
    best = ctx.solver.best_of(targets) if kind == "repair" else b["move"]
    return {"id": None, "board": b["id"], "kind": kind, "history": b["history"], "tried": tried,
            "tried_kinds": tried_kinds, "fix": fix, "fix_kind": fix_kind, "fix_adds": fix_adds,
            "random": pick, "az": sorted(targets)[:game.PROPOSER_LIST], "solver": best,
            "targets": len(targets), "depth": b["depth"], "fit_valid": b["fit_valid"], "fit_pool": b["fit_pool"]}


def check_proposer_row(ctx, r):
    """Raise SystemExit when a row breaks a rule; build() runs it on every row it makes."""
    h = history_of(r)
    w = ctx.w
    for x in r["tried"]:
        if game.fits(x, h) or x in w.held:
            raise SystemExit(f"row {r['id']}: tried word {x!r} fits the board or is held")
        if x not in w.valid and (x in w.near_held or blocked(x) or not w.looks_like_a_word(x)):
            raise SystemExit(f"row {r['id']}: made-up string {x!r} breaks a rule")
    for x in r["random"] + r["az"] + [r["solver"]]:
        if x not in w.pool or x in w.held or x in r["tried"] or not game.fits(x, h):
            raise SystemExit(f"row {r['id']}: target {x!r} is not a pool word that fits and was not tried")
    if r["kind"] == "repair":
        pattern = game.repair_pattern(game.facts(h), r["fix"])
        if r["fix"] not in r["tried"] or not all(matches(x, pattern) for x in r["random"] + r["az"] + [r["solver"]]):
            raise SystemExit(f"row {r['id']}: repair row does not keep the fix word's letters")
    if len(set(r["random"])) != len(r["random"]) or len(r["random"]) != min(game.PROPOSER_LIST, r["targets"]):
        raise SystemExit(f"row {r['id']}: random list is wrong")


def number(rows, task, split):
    prefix, digits = PREFIX[split]
    letter = "n" if task == "reader" else "p"
    for k, r in enumerate(rows, 1):
        r["id"] = f"{letter}{prefix}{k:0{digits}d}"
    return rows


def reader_row(b):
    return {"id": None, "board": b["id"], "history": b["history"], "depth": b["depth"],
            "fit_valid": b["fit_valid"], "fit_pool": b["fit_pool"], "source": b["source"]}


def reader_rows(boards, split):
    if split != "train":
        return number([reader_row(b) for b in boards], "reader", split)
    rng = random.Random(SEEDS["reader"]["train"])
    deep = [b for b in boards if b["depth"] >= READER_DEEP]
    empty = [b for b in boards if not b["history"]]
    rest = [b for b in boards if b["history"] and b["depth"] < READER_DEEP]
    rng.shuffle(rest)
    chosen = deep + (empty + rest)[:READER_TRAIN - len(deep)]
    rng.shuffle(chosen)
    return number([reader_row(b) for b in chosen], "reader", split)


def proposer_rows(ctx, boards, split, total, log=None):
    rng = random.Random(SEEDS["proposer"][split])
    if split != "train":
        rows = [proposer_row(ctx, rng, b, "first") for b in boards]
    else:
        rows = []
        for kind, n in counts_for(total, PROPOSER_MIX).items():
            start = time.monotonic()
            spare = REPAIR_SPARE if kind == "repair" else 0
            picked = keyed_draw(rng, boards, n + spare, kind)
            if kind != "repair":
                picked = sorted(picked)  # rows in file order; repair rows in key order
            made = 0
            for k in picked:
                if made == n:
                    break
                r = proposer_row(ctx, rng, boards[k], kind)
                if r is not None:
                    rows.append(r)
                    made += 1
            if made < n:
                raise SystemExit(f"proposer train: only {made} {kind} rows, {n} wanted")
            if log:
                log(f"proposer train: {made} {kind} rows in {time.monotonic() - start:.1f} s")
        rng.shuffle(rows)
    seen = set()
    for r in rows:
        key = (json.dumps(r["history"]), tuple(r["tried"]), r["fix"])
        if key in seen:
            raise SystemExit(f"proposer {split}: the same input twice, board {r['board']}")
        seen.add(key)
    number(rows, "proposer", split)
    for r in rows:
        check_proposer_row(ctx, r)
    return rows


# Statistics for the manifest.

def by_depth(rows):
    out = Counter(r["depth"] for r in rows)
    return {str(d): out[d] for d in sorted(out)}


def by_fit_valid(rows):
    out = Counter(score.fit_bin(r["fit_valid"]) for r in rows)
    return {name: out[name] for name, _, _ in score.BINS if name in out}


def ordered_tally(values, keys):
    out = Counter(values)
    return {k: out[k] for k in keys if k in out}


def target_counts(rows, variant):
    out = Counter()
    for r in rows:
        if variant == "list-random":
            out.update(r["random"])
        elif variant == "list-az":
            out.update(r["az"])
        elif variant == "one-random":
            out[r["random"][0]] += 1
        else:
            out[r["solver"]] += 1
    return out


def target_cover(rows, pool_list):
    """For each variant: how often each pool word is a target (min, p5, median, max, never)."""
    cover = {}
    for variant in TARGET_VARIANTS:
        counts = target_counts(rows, variant)
        vals = sorted(counts[x] for x in pool_list)
        cover[variant] = {"min": vals[0], "p5": vals[len(vals) // 20], "median": vals[len(vals) // 2],
                          "max": vals[-1], "never": sum(1 for v in vals if v == 0)}
    return cover


def reader_info(rows, data):
    return {"rows": len(rows), "sha256": sha256(data), "by_depth": by_depth(rows), "by_fit_valid": by_fit_valid(rows)}


def proposer_info(rows, data, pool_list):
    n = len(rows)
    return {
        "rows": n,
        "sha256": sha256(data),
        "by_kind": ordered_tally((r["kind"] for r in rows), PROPOSER_MIX),
        "by_depth": by_depth(rows),
        "by_fit_valid": by_fit_valid(rows),
        "tight_share": round(sum(1 for r in rows if r["fit_valid"] <= TIGHT) / n, 4),
        "deep_share": round(sum(1 for r in rows if r["depth"] >= 3) / n, 4),
        "by_tried_kind": ordered_tally((k for r in rows for k in r["tried_kinds"]), REJECT_KINDS),
        "by_fix_kind": ordered_tally((r["fix_kind"] for r in rows if r["fix_kind"]), REJECT_KINDS),
        "by_fix_adds": {str(k): v for k, v in sorted(Counter(r["fix_adds"] for r in rows if r["fix"]).items())},
        "target_cover": target_cover(rows, pool_list),
    }


def build(words_dir=WORDS, data_dir=DATA, log=None, proposer_train=PROPOSER_TRAIN):
    """The bytes of every data file, by file name."""
    w = team_rows.Words(words_dir, data_dir)
    ctx = Boards(w)
    boards = {s: read_jsonl(os.path.join(data_dir, f"{s}.boards.jsonl")) for s in SPLITS}
    files, reader, proposer = {}, {}, {}
    for split in SPLITS:
        start = time.monotonic()
        rows = reader_rows(boards[split], split)
        name = f"reader.{split}.jsonl"
        files[name] = to_jsonl(rows)
        reader[name] = reader_info(rows, files[name])
        rows = proposer_rows(ctx, boards[split], split, proposer_train, log)
        name = f"proposer.{split}.jsonl"
        files[name] = to_jsonl(rows)
        proposer[name] = proposer_info(rows, files[name], w.pool_list)
        if log:
            log(f"{split}: reader and proposer rows in {time.monotonic() - start:.1f} s")
    inputs = {}
    for name in LISTS:
        with open(os.path.join(words_dir, name), "rb") as f:
            inputs[f"words/{name}"] = sha256(f.read())
    for split in ("train", "valid", "hidden"):
        with open(os.path.join(data_dir, f"{split}.boards.jsonl"), "rb") as f:
            inputs[f"data/{split}.boards.jsonl"] = sha256(f.read())
    manifest = {
        "seeds": SEEDS,
        "reader": {
            "train_rule": (f"every train board of depth {READER_DEEP} or more, then the empty board, then "
                           f"shallower boards in shuffled order, to {READER_TRAIN} rows; then shuffled"),
            "files": reader,
        },
        "proposer": {
            "mix": PROPOSER_MIX,
            "tried_kinds": TRIED_KINDS,
            "fix_kinds": FIX_KINDS,
            "tried_max": TRIED_MAX,
            "list": game.PROPOSER_LIST,
            "weight": WEIGHT_RULE,
            "split_blocked_runs_sha256": sha256("".join(d + "\n" for d in sorted(SPLIT_BLOCKED_RUNS)).encode("ascii")),
            "files": proposer,
        },
        "inputs": inputs,
    }
    files["split_manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    return files


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the Reader and Proposer rows.")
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
