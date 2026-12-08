"""Build the rows for the team's two checkers: the referee and the word check.

    python -I fiveletter/team_rows.py           # write data/referee.*.jsonl, data/wordcheck.*.jsonl, data/team_manifest.json
    python -I fiveletter/team_rows.py --check   # fail if a committed file differs from a rebuild

The referee reads one guess and one candidate word and gives the marks the
guess would get if the candidate were the secret word. The word check reads
five letters and says whether they spell a real word (one of words/valid.txt).
The rows are format-neutral, like the boards files; export.py writes them as
upload rows in format spaced or hyphen.

    referee    {"id", "guess", "word", "marks", "kind"}   marks = game.referee_answer(guess, word)
    word check {"id", "letters", "answer", "kind"}        answer = "yes" if letters is in valid.txt else "no"

The split goes by the candidate: the referee's word and the word check's
letters. Every five-letter string gets the split the answer lists use:
int(sha256("fiveletter-split-v1:" + s)) % 10, 0 or 1 hidden, 2 valid, 3 to 9
train. So no candidate in the hidden or validation rows is ever a candidate in
training. The guess is not restricted. No (guess, word) pair is in two rows.

Referee kinds, chosen to look like what the team's loop asks:
  game     a guess from a board of the same split family (train boards for
           train rows and so on), and a word the player might propose there:
           the board's move, its secret word, another word that fits the
           board, or a near miss (a word that breaks exactly one guess on the
           board, in at most two spots; that guess is the one asked).
  random   a guess and a word of valid.txt drawn at random. An all-zero pair
           is kept only half the time, so all-zero rows stay a small share.
  repeat   one of the two words has a letter twice or more, and the other
           word has that letter too: where the marking rule is hardest.
  nonword  a guess from a board, and as the word a one-letter change of a
           word that fits that board, not in valid.txt.

Word-check kinds:
  common       yes: a word of pool.txt. In train each one is used two or three
               times, so common words are half of the yes rows.
  other        yes: a word of valid.txt that is not in pool.txt.
  one_change   no: a word with one letter changed (a vowel for a vowel, a
               consonant for a consonant).
  two_changes  no: two letters changed the same way.
  shuffle      no: the letters of a word in another order.

Every "no" string and every nonword candidate is not in valid.txt, looks like
a word, is never a held word nor one letter away from one, and holds none of
the crude letter runs in BLOCKED_RUNS (kept as digests). Looks like a
word: it has a vowel (y counts), each pair of neighbouring letters is found in
the same spots in at least LOOKS_MIN_PAIR words of valid.txt, and each run of
three letters in at least LOOKS_MIN_TRIPLE words. No held
word is ever a guess, a word or a "yes" string.

Validation and hidden word-check rows never repeat a string. The seeds are
fixed below, so a rebuild gives the same bytes. Standard library only.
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
import solver  # noqa: E402
from make_rows import Lexicon  # noqa: E402

WORDS = os.path.join(HERE, "words")
DATA = os.path.join(HERE, "data")
LISTS = ("valid.txt", "pool.txt", "hold.sha256")

SPLIT_SALT = "fiveletter-split-v1:"
SPLITS = ("hidden", "valid", "train")
PREFIX = {"hidden": ("h", 3), "valid": ("v", 4), "train": ("t", 5)}
SEEDS = {
    "referee": {"hidden": 61, "valid": 62, "train": 63},
    "wordcheck": {"hidden": 71, "valid": 72, "train": 73},
}
REFEREE_ROWS = {"hidden": 500, "valid": 1000, "train": 20000}
WORDCHECK_ROWS = {"hidden": 500, "valid": 1000, "train": 12000}
REFEREE_MIX = {"game": 0.50, "random": 0.25, "repeat": 0.15, "nonword": 0.10}
GAME_MIX = {"move": 0.2, "secret": 0.2, "fit": 0.3, "near": 0.3}
WORDCHECK_MIX = {"common": 0.25, "other": 0.25, "one_change": 0.35, "two_changes": 0.075, "shuffle": 0.075}
ZERO_KEEP = 0.5        # chance a random pair with all-zero marks is kept
NEAR_SPOTS = 2         # a near miss's marks differ from the board's in at most this many spots
NEAR_TRIES = 400       # random words tried per near miss
LOOKS_MIN_PAIR = 5     # a pair of neighbouring letters must be in this many words of valid.txt, in the same spots
LOOKS_MIN_TRIPLE = 2   # and a run of three letters in this many
VOWELS = "aeiou"
TRIES = 1_000_000      # safety stop for any draw loop

# sha256 hex digests of short letter runs (three to five letters) that no string our code
# makes up may contain: slurs, obscenities and crude terms. A run is kept as a digest, the
# way words/hold.sha256 keeps a held word, so this file never spells one out. The rule is
# only for made-up strings (the "no" strings and the nonword candidates); which real words
# are used is decided by hold.sha256 alone.
BLOCKED_RUNS = frozenset((
    "095080134d6cf49aaf01e28d77cf9999d13eb5634bf828f5e5e7a473bed9ff5d",
    "0be9b885f4a35a18f6af6b1ac0acd7fa4b19993999c3fbf66dd1e3e0c4c753c8",
    "1802d081455e60cd8a4e1b5d38d3f8c613662dee16f790e26a2a7a5332764780",
    "216aaecd180a793bb6c9892c0c2f51cadbe3a490500740da17b07b0a3328e8e6",
    "2189c0ed714f0c54ea91fc1d8355e3b1d68723a4fb580e99b088651c80a50f26",
    "2a6937d721b14cdd7331c1ad1caf6a3cfa37a266650807101d44cdcd0acb132f",
    "34b14e32823e90fe23253847e4a6ddb8b0e973717ca231d675921337a850b606",
    "3b1e0d7c5dd45583867e897943e37a940a7e7321022317dd3deea01963ee365e",
    "4426e54cf6f33618511f06c7d2efb39ce8b76e97eaf0f3d4c27e7b654e9528f1",
    "504a44983bdbea73932af4ec1acb566ad376194f4c0df721013b3211939f078e",
    "544fc8545c8d08c5bf4b4cf3b3138adb5b407aa8316313a67fe940232a53fe14",
    "566f532d486c947709d3d0e6b7575af8380248db66dada211d58eb00ad585297",
    "586acb3c6bac489308c0938f762da702573a714dfdf3a729dcb40758b4c363ae",
    "594810adcbee20bd1d6f8e4cee51efdf1a235691e9d08fe96ce944d7fde34fd6",
    "59cc3cb8a42973019cddacdee59e0aa7746ba6c203af78cefb453cb3a1b6610d",
    "619bc82e0d200e4ad4e6bd13e7b068c7da60e10b794565db20ff8caa43e38081",
    "65961619eae0bfcd043bbc8f7035c36285d82baf20fc35a11fc0043415e9a6d6",
    "6ac3c336e4094835293a3fed8a4b5fedde1b5e2626d9838fed50693bba00af0e",
    "70aafb4266950c0d17c383c4aac35d9f52b14414cd0b66cdc4e8c45f9da2f656",
    "737dd1bca21d67a7c158ed425276b04581e3c2b1f209e25a7cff37d8cb333f0f",
    "7902e27065cfa96f685ba02d8168505328e5046a6d39390fb24c0e5d780efa56",
    "796e43a5a8cdb73b92b5f59eb50610cea3efa8ce229cd7f0557983091b2b4552",
    "7bc671151cbfaee7f32cd56e86a87b0be30fde8dc72c7f236d3ab2ce42cddbd5",
    "7d2969e37aa4ff6030ee5b5b9e60f8689a5bab0a4a24b432d7ee4be157e5f6bd",
    "82e695c9e75f5bc67deea8c67acb1c7bce3f633d533f9785804b500206348b89",
    "83621b34ec5955e56c07c5b2ed2c87ed8050c3884cd89a1527d06579711e8906",
    "85fc17f7069acd39a5c636cd0a6530651096128da447959f5e250824857dc559",
    "886d51e97ad7931d0d2af8439ca6d9e4887e3c2b469ed247cbd68ceb3649ccde",
    "89133bc00e9b3eb8698d9b7660f45f0eb060a8d7272db6c99af712699bfcc71f",
    "8c5c04391361cbf4afd74c5ed8101ea4af881c4ee3b3df1d5b3716a19b1a834d",
    "954bafccc8afa13db7e106a919051fc24727aeb4dfb11f5dbceda1d64bcc117c",
    "98b52c4b6b7d1f48e7477a5ccc10955dd195d0ac5a38c8281bfeb08762634909",
    "98d44e13f455d916674d38424d39e1cb01b2a9132aacbb7b97a6f8bb7feb2544",
    "9915ba2d822280f22c283df4e76584a40e0119fc58f73c5f84d4fdb04d04fa6f",
    "ad505b0be8a49b89273e307106fa42133cbd804456724c5e7635bd953215d92a",
    "affc875700667e07a53bea72fdd1d946561a523a0bee0170daedc79151ad0526",
    "bb0689e399cca9d90283112d73aa6c899953c4c3cbd39a3c087b63de39f304aa",
    "be80bd0bca128860ddf51a3b4e2b1abfa7559551563a97f495fdb9185b5b337f",
    "c2c3b68b48832afd9a4dbdd474c1b6c81c8baecdb71446f9947dac72dd0fe93d",
    "c3de533e9b7fe63b79f648687a30d2861edd92fe7c3cd1f2c485e0a605367624",
    "cbbd0f71af28b3bf363e4382bb5cf80fdd92ef595e3fc6a745d07b897c066f56",
    "cc02032349c833ac5e97bac094560ed40e09acf34cb1978ab7a9840b9bf15b4d",
    "dd92623b0a4b255f87cc4aaee7990ee182d91db49189df6229ce65b5e9d960da",
    "ddaac836a2b41fb30eca78d111eadaf461acaa70f67a6a59c662ae2b3ee0eb83",
    "e7b98c6aa5b944e0b315d350d423f895ac9e44fb84f1534b18c2572370a67b9e",
    "e99d55248f67be7623332be8dabcd143ce2495eb923860b4ed0d963621ece901",
    "ee5a869b5ace6905c18930b814171beef8a7968dbc619a692d966c69464a0971",
    "f9d0d9b18ae9033a5ea36df19bf279b059e887a9ae785db81117bceaecc95933",
))
BLOCKED_RUN_SIZES = (3, 4, 5)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def split_of(s):
    """The split of any five-letter string, by the rule the answer lists use."""
    n = int(hashlib.sha256((SPLIT_SALT + s).encode("ascii")).hexdigest(), 16) % 10
    return "hidden" if n < 2 else "valid" if n == 2 else "train"


def counts_for(total, mix):
    """Whole-row counts for each kind; the rounding remainder goes to the largest kind."""
    out = {k: int(total * share) for k, share in mix.items()}
    largest = max(mix, key=lambda k: mix[k])
    out[largest] += total - sum(out.values())
    return out


def draw(rng, mix):
    r = rng.random()
    for k, share in mix.items():
        r -= share
        if r < 0:
            return k
    return k


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def runs(words, n):
    """(spot, run of n letters) -> the number of words of the list with that run in that spot."""
    out = {}
    for w in words:
        for i in range(game.SIZE - n + 1):
            key = (i, w[i:i + n])
            out[key] = out.get(key, 0) + 1
    return out


class Words:
    """The lists, the held words and the indexes, loaded once."""

    def __init__(self, words_dir=WORDS, data_dir=DATA):
        self.valid_list = solver.read_words(os.path.join(words_dir, "valid.txt"))
        self.valid = set(self.valid_list)
        self.pool_list = solver.read_words(os.path.join(words_dir, "pool.txt"))
        self.pool = set(self.pool_list)
        hold = solver.read_hold(os.path.join(words_dir, "hold.sha256"))
        self.held = {w for w in self.valid_list if solver.digest(w) in hold}
        self.near_held = set()
        for w in sorted(self.held):
            for i in range(game.SIZE):
                for c in game.LETTERS:
                    self.near_held.add(w[:i] + c + w[i + 1:])
        self.clean = [w for w in self.valid_list if w not in self.held]
        self.by_split = {s: [w for w in self.clean if split_of(w) == s] for s in SPLITS}
        self.pool_by_split = {s: [w for w in self.pool_list if split_of(w) == s] for s in SPLITS}
        self.other_by_split = {s: [w for w in self.by_split[s] if w not in self.pool] for s in SPLITS}
        self.has = {c: [w for w in self.clean if c in w] for c in game.LETTERS}
        self.has_by_split = {s: {c: [w for w in self.by_split[s] if c in w] for c in game.LETTERS}
                             for s in SPLITS}
        self.repeats = [w for w in self.clean if len(set(w)) < game.SIZE]
        self.repeats_by_split = {s: [w for w in self.by_split[s] if len(set(w)) < game.SIZE] for s in SPLITS}
        self.pairs = runs(self.valid_list, 2)
        self.triples = runs(self.valid_list, 3)
        self.lexicon = Lexicon(self.valid_list)
        self.boards = {s: [b for b in read_jsonl(os.path.join(data_dir, f"{s}.boards.jsonl")) if b["history"]]
                       for s in SPLITS}

    def looks_like_a_word(self, s):
        if not any(c in VOWELS + "y" for c in s):
            return False
        return (all(self.pairs.get((i, s[i:i + 2]), 0) >= LOOKS_MIN_PAIR for i in range(game.SIZE - 1))
                and all(self.triples.get((i, s[i:i + 3]), 0) >= LOOKS_MIN_TRIPLE for i in range(game.SIZE - 2)))

    def good_nonword(self, s, split):
        """A string fit to be a "no" row or a nonword candidate in this split."""
        return (s not in self.valid and s not in self.near_held and split_of(s) == split
                and self.looks_like_a_word(s) and not has_blocked_run(s))


def has_blocked_run(s):
    """True when s contains a run of letters whose digest is in BLOCKED_RUNS."""
    return any(solver.digest(s[i:i + n]) in BLOCKED_RUNS
               for n in BLOCKED_RUN_SIZES for i in range(len(s) - n + 1))


def same_class(rng, c):
    """Another letter of the same class: a vowel for a vowel, a consonant for a consonant."""
    group = VOWELS if c in VOWELS else "".join(x for x in game.LETTERS if x not in VOWELS)
    return rng.choice([x for x in group if x != c])


def change(rng, word, spots):
    """word with `spots` different spots changed, each to a letter of the same class."""
    out = list(word)
    for i in sorted(rng.sample(range(game.SIZE), spots)):
        out[i] = same_class(rng, out[i])
    return "".join(out)


def shuffle(rng, word):
    letters = list(word)
    rng.shuffle(letters)
    return "".join(letters)


def history_of(board):
    return [(g, tuple(int(m) for m in ms)) for g, ms in board["history"]]


# The referee.

class Referee:
    def __init__(self, w, split, rng):
        self.w, self.split, self.rng = w, split, rng
        self.seen = set()
        self.boards = w.boards[split]
        self.order = list(range(len(self.boards)))
        rng.shuffle(self.order)
        self.next_board = 0
        self.fitting = {}
        self.game_kinds = {k: 0 for k in GAME_MIX}

    def take(self, guess, word):
        """True (and remember the pair) when the pair is new and fit to use."""
        key = (guess, word)
        if key in self.seen or guess in self.w.held or word in self.w.held or split_of(word) != self.split:
            return False
        self.seen.add(key)
        return True

    def board(self):
        """The next board of this split family, cycling through them in a fixed shuffled order."""
        n = self.order[self.next_board % len(self.order)]
        self.next_board += 1
        return n, self.boards[n]

    def fits(self, n, history):
        if n not in self.fitting:
            self.fitting[n] = self.w.lexicon.fitting(history)
        return self.fitting[n]

    def game_pair(self, n, board, kind):
        rng, history = self.rng, history_of(board)
        guess = rng.choice(history)[0]
        if kind == "move":
            return guess, board["move"]
        if kind == "secret":
            return guess, board["answer"]
        if kind == "fit":
            options = [x for x in self.fits(n, history)
                       if split_of(x) == self.split and x not in self.w.held
                       and x not in (board["move"], board["answer"]) and (guess, x) not in self.seen]
            return (guess, rng.choice(options)) if options else None
        k = rng.randrange(len(history))
        guess, marks = history[k]
        options = self.w.lexicon.fitting(history[:k] + history[k + 1:])
        for _ in range(NEAR_TRIES):
            x = rng.choice(options)
            got = game.clue(guess, x)
            spots = sum(1 for a, b in zip(got, marks) if a != b)
            if (0 < spots <= NEAR_SPOTS and split_of(x) == self.split and x not in self.w.held
                    and (guess, x) not in self.seen):
                return guess, x
        return None

    def game(self):
        for _ in range(TRIES):
            n, board = self.board()
            first = draw(self.rng, GAME_MIX)
            kinds = [first] + [k for k in GAME_MIX if k != first]
            for kind in kinds:
                pair = self.game_pair(n, board, kind)
                if pair and self.take(*pair):
                    self.game_kinds[kind] += 1
                    return pair
        raise SystemExit(f"referee {self.split}: ran out of game pairs")

    def random(self):
        rng = self.rng
        for _ in range(TRIES):
            guess, word = rng.choice(self.w.clean), rng.choice(self.w.by_split[self.split])
            if game.clue(guess, word) == (0,) * game.SIZE and rng.random() >= ZERO_KEEP:
                continue
            if self.take(guess, word):
                return guess, word
        raise SystemExit(f"referee {self.split}: ran out of random pairs")

    def repeat(self):
        rng, w = self.rng, self.w
        for _ in range(TRIES):
            if rng.random() < 0.5:
                guess = rng.choice(w.repeats)
                c = rng.choice(sorted({x for x in guess if guess.count(x) > 1}))
                word = rng.choice(w.has_by_split[self.split][c])
            else:
                word = rng.choice(w.repeats_by_split[self.split])
                c = rng.choice(sorted({x for x in word if word.count(x) > 1}))
                guess = rng.choice(w.has[c])
            if self.take(guess, word):
                return guess, word
        raise SystemExit(f"referee {self.split}: ran out of repeat pairs")

    def nonword(self):
        rng, w = self.rng, self.w
        for _ in range(TRIES):
            n, board = self.board()
            history = history_of(board)
            base = rng.choice([x for x in self.fits(n, history) if x not in w.held])
            word = change(rng, base, 1)
            guess = rng.choice(history)[0]
            if w.good_nonword(word, self.split) and self.take(guess, word):
                return guess, word
        raise SystemExit(f"referee {self.split}: ran out of nonword pairs")


def referee_rows(w, split):
    rng = random.Random(SEEDS["referee"][split])
    ref = Referee(w, split, rng)
    plan = counts_for(REFEREE_ROWS[split], REFEREE_MIX)
    made = []
    for kind, n in plan.items():
        make = getattr(ref, kind)
        made.extend((kind,) + make() for _ in range(n))
    rng.shuffle(made)
    prefix, digits = PREFIX[split]
    rows = [{"id": f"r{prefix}{k:0{digits}d}", "guess": g, "word": x,
             "marks": game.referee_answer(g, x), "kind": kind}
            for k, (kind, g, x) in enumerate(made, 1)]
    return rows, ref.game_kinds


# The word check.

def wordcheck_rows(w, split):
    rng = random.Random(SEEDS["wordcheck"][split])
    plan = counts_for(WORDCHECK_ROWS[split], WORDCHECK_MIX)
    yes = plan["common"] + plan["other"]
    pool = list(w.pool_by_split[split])
    if split == "train":
        common = []
        while len(common) < plan["common"]:
            batch = list(pool)
            rng.shuffle(batch)
            common.extend(batch)
        common = common[:plan["common"]]
    else:
        common = rng.sample(pool, min(plan["common"], len(pool)))
    other = rng.sample(w.other_by_split[split], yes - len(common))
    made = [("common", x) for x in common] + [("other", x) for x in other]
    seen = set(other) | set(common)
    bases = w.pool_list, w.clean
    for kind in ("one_change", "two_changes", "shuffle"):
        for _ in range(plan[kind]):
            for _ in range(TRIES):
                base = rng.choice(bases[rng.random() < 0.5])
                s = shuffle(rng, base) if kind == "shuffle" else change(rng, base, 1 if kind == "one_change" else 2)
                if s not in seen and w.good_nonword(s, split):
                    break
            else:
                raise SystemExit(f"wordcheck {split}: ran out of {kind} strings")
            seen.add(s)
            made.append((kind, s))
    rng.shuffle(made)
    prefix, digits = PREFIX[split]
    return [{"id": f"w{prefix}{k:0{digits}d}", "letters": s,
             "answer": "yes" if s in w.valid else "no", "kind": kind}
            for k, (kind, s) in enumerate(made, 1)]


# Statistics for the manifest.

def tally(rows, field):
    out = {}
    for r in rows:
        out[r[field]] = out.get(r[field], 0) + 1
    return out


def ordered(d, keys):
    return {k: d[k] for k in keys if k in d}


def referee_stats(rows):
    patterns = tally(rows, "marks")
    nonzero = {}
    for r in rows:
        k = str(sum(1 for m in r["marks"] if m != "0"))
        nonzero[k] = nonzero.get(k, 0) + 1
    zero = patterns.get("00000", 0)
    return {
        "all_zero": zero,
        "all_zero_share": round(zero / len(rows), 4),
        "by_nonzero_marks": {str(k): nonzero.get(str(k), 0) for k in range(game.SIZE + 1)},
        "patterns_seen": len(patterns),
        "by_pattern": {k: patterns[k] for k in sorted(patterns)},
        "words_not_in_valid": sum(1 for r in rows if r["kind"] == "nonword"),
        "distinct_words": len({r["word"] for r in rows}),
        "distinct_guesses": len({r["guess"] for r in rows}),
    }


def to_jsonl(rows):
    return "".join(json.dumps(r) + "\n" for r in rows).encode("utf-8")


def build(words_dir=WORDS, data_dir=DATA, log=None):
    """The bytes of every data file, by file name."""
    w = Words(words_dir, data_dir)
    files, ref_info, wc_info = {}, {}, {}
    for split in SPLITS:
        start = time.monotonic()
        rows, game_kinds = referee_rows(w, split)
        name = f"referee.{split}.jsonl"
        files[name] = to_jsonl(rows)
        ref_info[name] = {"rows": len(rows), "sha256": sha256(files[name]),
                          "by_kind": ordered(tally(rows, "kind"), REFEREE_MIX),
                          "game_by_word": game_kinds, **referee_stats(rows)}
        rows = wordcheck_rows(w, split)
        name = f"wordcheck.{split}.jsonl"
        files[name] = to_jsonl(rows)
        by_kind = ordered(tally(rows, "kind"), WORDCHECK_MIX)
        yes = sum(1 for r in rows if r["answer"] == "yes")
        wc_info[name] = {"rows": len(rows), "sha256": sha256(files[name]), "by_kind": by_kind,
                         "by_answer": ordered(tally(rows, "answer"), game.WORDCHECK_ANSWERS),
                         "common_share_of_yes": round(by_kind.get("common", 0) / yes, 4),
                         "distinct_strings": len({r["letters"] for r in rows})}
        if log:
            log(f"{split}: referee and word check in {time.monotonic() - start:.1f} s")
    inputs = {}
    for name in LISTS:
        with open(os.path.join(words_dir, name), "rb") as f:
            inputs[f"words/{name}"] = sha256(f.read())
    for split in SPLITS:
        with open(os.path.join(data_dir, f"{split}.boards.jsonl"), "rb") as f:
            inputs[f"data/{split}.boards.jsonl"] = sha256(f.read())
    manifest = {
        "split_rule": ('int(sha256(("fiveletter-split-v1:" + candidate).encode()).hexdigest(), 16) % 10: '
                       "0 or 1 hidden, 2 valid, 3 to 9 train"),
        "seeds": SEEDS,
        "referee": {
            "mix": REFEREE_MIX,
            "game_mix": GAME_MIX,
            "random_all_zero_kept": ZERO_KEEP,
            "near_miss_spots": NEAR_SPOTS,
            "files": ref_info,
        },
        "wordcheck": {
            "mix": WORDCHECK_MIX,
            "files": wc_info,
        },
        "looks_min_pair": LOOKS_MIN_PAIR,
        "looks_min_triple": LOOKS_MIN_TRIPLE,
        "blocked_runs_sha256": sha256("".join(d + "\n" for d in sorted(BLOCKED_RUNS)).encode("ascii")),
        "inputs": inputs,
    }
    files["team_manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    return files


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the referee and word-check rows.")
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
