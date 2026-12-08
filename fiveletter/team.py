"""A team of narrow Models plays the five-letter word game: one move per board.

    python fiveletter/team.py --simulate --player-valid 0.3 --referee-acc 0.98 --wordcheck-acc 0.95 --k 8
    python fiveletter/team.py --simulate --grid
    python fiveletter/team.py --backend local --boards valid --limit 200 --k 8 \\
        --player-adapter fiveletter/runs/player-pairs-2000/adapter \\
        --referee-adapter fiveletter/runs/referee-spaced-8000/adapter \\
        --wordcheck-adapter fiveletter/runs/wordcheck-spaced-6000/adapter
    python -I fiveletter/team.py --backend endpoint --base-url https://api.example.com/v1 \\
        --player-model five-player --referee-model five-referee --wordcheck-model five-wordcheck

The Models:
  player     the board -> one five-letter word
  referee    one guess and one candidate word -> the five marks the guess
             would get if the candidate were the secret word
  wordcheck  five letters -> yes or no: is this a real English word

The loop is plain code with no game knowledge. It asks the player for up to
k different candidates. For each candidate, in order: if the word check is
in the team and does not say yes, the candidate is out; then the referee is
asked once per guess on the board, and its answer is compared with the marks
the board shows for that guess, as text. The first candidate that passes
every check is the move. If none passes, the move is the player's first
candidate, and the fallback is recorded. The code never computes a mark or
looks a word up while playing: the Models do. The scorer, afterwards, uses
the real rules (score.py and grader.py).

--team picks who plays: player (the player alone, one greedy answer),
player+referee, or player+referee+wordcheck. So each Model's share of the
result can be measured.

Backends answer ask(task, format, input, n=1) with a list of up to n
different answers:
  LocalBackend     the base on this machine, with one saved LoRA adapter per
                   task (train_local.py writes them), switched per call. torch
                   is imported only when this backend is made. Run without -I.
  EndpointBackend  an OpenAI-compatible chat-completions endpoint. Standard
                   library only.
  FakeBackend      answers from the real rules with set error rates, from a
                   seeded generator, for tests and --simulate.
The first answer to a question is greedy (temperature 0). When the player is
asked for more, the backend samples at --temperature with seeds 1, 2, ...,
drops repeats, and stops at n different answers or after --tries calls per
answer wanted.

The referee's and the word check's answers are kept by input, so a question
asked again (on another board or for another candidate) is not sent again.
A kept answer is still the Model's answer. --no-cache turns this off.

Writes into --out (default fiveletter/runs/team-<team>-<backend>-<boards>):
  predictions.jsonl  one {"id", "output"} per board, scored by score.py
  moves.jsonl        per board: the candidates, each one's checks, the move
  trace.jsonl        one line per Model call, in order: board, candidate,
                     task, input, output, seconds, tokens when known, and
                     whether the answer was a kept one
  summary.json       the share of valid moves and what the loop did
predictions.jsonl and moves.jsonl grow one line per board as it is played,
so a run that stops early keeps the boards it finished; summary.json is
written at the end.

--simulate plays the validation boards with FakeBackend and prints the
summary; --grid prints a table over player and referee accuracy. Nothing is
written.

The split teams divide the player in two (no results measured yet):

    python -I fiveletter/team.py --simulate --team reader+proposer+referee --boards hidden
    python fiveletter/team.py --backend local --team reader+proposer+referee+wordcheck \\
        --reader-adapter fiveletter/runs/reader-pairs-notes-10000/adapter \\
        --proposer-adapter fiveletter/runs/proposer-notes-list-random-2000/adapter \\
        --referee-adapter fiveletter/runs/referee-spaced-8000/adapter \\
        --wordcheck-adapter fiveletter/runs/wordcheck-spaced-6000/adapter

  reader     the board -> short notes: the known spots, the letters the word
             still needs, the spots each letter cannot take, and the letters
             that are out (game.py's notes)
  proposer   the notes and the words already tried -> a list of common words
             that fit the notes (or one word, by --proposer-format)

--team reader+proposer+referee or reader+proposer+referee+wordcheck. The
Reader writes the notes once per board. The Proposer is asked once, greedily;
its words are checked in order, each against the original board by the
referee (newest guess first, its answer compared with the board's marks as
text). The first word that passes is the move. With the word check in the
team, the passing words are put to it at once, and the first one it says yes
to is the move; it orders and never vetoes, so if it says no to every passing
word of an answer, the first passing word is the move. When no word passes,
the Proposer is asked again with the rejected words as "tried" (--retries,
sampled at --temperature), then asked to repair one rejected word at a time
(--repairs, greedy by default): it keeps that word's letters the notes still
need. At most --max-proposer-calls Proposer calls per board; then the move
falls back to the first word of the first answer.

While a split team plays, code only joins Model text with fixed separators,
adds the words already rejected, spells a word with spaces, writes a spelled
word without its spaces, compares two strings, splits a list on spaces, drops
repeats, counts, and keeps Model answers by input. It never works out a mark
or the notes, looks a word up in a list, or filters or ranks words by their
letters. --gold-notes is a test mode
that breaks this on purpose: code writes the notes in place of the Reader, to
test the Proposer alone; its result is not a team result.

Spelled formats (--player-format pairs-spelled, --proposer-format
notes-list-random-spelled, ...): the player or the Proposer writes each word
one letter per token, "g l o b e", a list as "g l o b e, s l o p e". The loop
writes each spelled word without its spaces (game.unspell), then goes on
exactly as with the plain format. The fake backend draws the same words as
for the plain format and spells them.
"""

import argparse
import concurrent.futures
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # python -I leaves the script's folder off sys.path

import game  # noqa: E402
import score as scoring  # noqa: E402

DATA = os.path.join(HERE, "data")
WORDS = os.path.join(HERE, "words")
BOARD_FILES = {"valid": "valid.boards.jsonl", "hidden": "hidden.boards.jsonl"}
TASKS = ("player", "referee", "wordcheck")
TEAMS = ("player", "player+referee", "player+referee+wordcheck")
SPLIT_TASKS = game.SPLIT_TASKS  # ("reader", "proposer")
SPLIT_TEAMS = ("reader+proposer+referee", "reader+proposer+referee+wordcheck")
ALL_TEAMS = TEAMS + SPLIT_TEAMS
SPLIT_FORMATS = {"reader": "pairs-notes", "proposer": "notes-list-random", "referee": "spaced", "wordcheck": "spaced"}
MAX_TOKENS = {"player": 8, "referee": 8, "wordcheck": 4,
              "reader": game.READER_MAX_TOKENS, "proposer": game.PROPOSER_MAX_TOKENS}
# For a spelled format: one token per letter and comma with the base's tokenizer (5 for one word, 47
# for 8 words), with room to spare for a tokenizer that splits it more finely.
SPELLED_MAX_TOKENS = {"player": 12, "proposer": 96}
WORD = re.compile(r"[a-z]{5}")

GRID_PLAYER = (0.1, 0.3, 0.5, 0.7)
GRID_REFEREE = (0.9, 0.95, 0.98, 0.995)

# Final failures, one per move that is not valid.
FAILURES = {
    "no_valid_candidate": "no valid candidate was proposed",
    "referee_passed_bad": "the referee passed a word that breaks a mark",
    "wordcheck_passed_nonword": "the word check passed a non-word",
    "nonword_unchecked": "a non-word passed, with no word check in the team",
    "rejected_every_valid": "the checks rejected every valid candidate",
    "not_five_letters": "the move is not five lowercase letters",
}


# Final failures of a split team, one per move that is not valid.
SPLIT_FAILURES = {
    "not_five_letters": "the move is not five lowercase letters",
    "reader_wrong": "fell back, no valid word was proposed, and the Reader's notes were not the gold notes",
    "no_valid_proposed": "fell back and no valid word was proposed, with exact or gold notes",
    "rejected_every_valid": "fell back although a valid word was proposed: the referee rejected every valid one",
    "referee_passed_bad": "the move is a real word that breaks a mark",
    "wordcheck_passed_nonword": "the move is a non-word the word check said yes to",
    "nonword_no_yes": "the move is a non-word played with no yes: the word check said no to every passing word",
    "nonword_unchecked": "the move is a non-word, with no word check in the team",
}
GOLD_NOTES_TEST_MODE = ("gold notes: code wrote the notes in place of the Reader; this breaks the loop's rule "
                        "on purpose to test the Proposer, and is not a team result")


def team_models(team):
    if team not in TEAMS:
        raise ValueError(f"unknown team {team!r}; use one of {TEAMS}")
    return team.split("+")


def split_models(team):
    if team not in SPLIT_TEAMS:
        raise ValueError(f"unknown split team {team!r}; use one of {SPLIT_TEAMS}")
    return team.split("+")


def marks_text(marks):
    """The marks a board shows, as the five digits a referee writes."""
    return "".join(str(m) for m in marks)


# The trace: one line per Model call.

class Trace:
    """Every Model call, in order. Writes JSONL when given a path; keeps the current move's lines."""

    def __init__(self, path=None):
        self.f = open(path, "w", encoding="utf-8", newline="\n") if path else None
        self.context = {}
        self.count = 0
        self.move = []

    def start(self, board_id):
        self.context = {"board": board_id, "candidate": None}
        self.move = []

    def call(self, task, fmt, text, output, seconds=None, tokens_in=None, tokens_out=None, cached=False, **extra):
        self.count += 1
        line = {"call": self.count, **self.context, "task": task, "format": fmt, "input": text,
                "output": output, "seconds": None if seconds is None else round(seconds, 4),
                "tokens_in": tokens_in, "tokens_out": tokens_out, "cached": cached, **extra}
        self.move.append(line)
        if self.f:
            self.f.write(json.dumps(line, ensure_ascii=False) + "\n")
        return line

    def close(self):
        if self.f:
            self.f.close()
            self.f = None


# Backends.

class Backend:
    """ask(task, fmt, text, n=1) -> up to n different answers.

    A subclass gives calls(task, fmt, text, temperature, seeds): one answer
    per seed (seed None at temperature 0), each call recorded with record().
    """

    def __init__(self, temperature=1.0, tries=2):
        if tries < 1:
            raise ValueError("tries must be 1 or more")
        self.temperature, self.tries = temperature, tries
        self.trace = None

    def record(self, *args, **kwargs):
        if self.trace is not None:
            self.trace.call(*args, **kwargs)

    def calls(self, task, fmt, text, temperature, seeds):
        raise NotImplementedError

    def ask(self, task, fmt, text, n=1):
        answers = self.calls(task, fmt, text, 0.0, [None])
        unique = list(dict.fromkeys(answers))
        made, budget, seed = 1, n * self.tries, 1
        while len(unique) < n and made < budget:
            want = min(n - len(unique), budget - made)
            seeds = list(range(seed, seed + want))
            seed += want
            made += want
            for a in self.calls(task, fmt, text, self.temperature, seeds):
                if a not in unique:
                    unique.append(a)
        return unique[:n]


class FakeWorld:
    """The word lists and, per board, the words a fake player draws from. Loaded once, shared.

    For the split teams it also keeps the pool words a fake Proposer may say
    (pool.txt with no held word and no blocked run), Lexicons over them and
    over valid.txt, and per notes text the word sets a fake Proposer draws
    from (notes_info).
    """

    def __init__(self, words_dir=WORDS):
        import solver
        import team_rows
        from make_rows import Lexicon
        self.valid_list = solver.read_words(os.path.join(words_dir, "valid.txt"))
        self.valid = set(self.valid_list)
        hold = solver.read_hold(os.path.join(words_dir, "hold.sha256"))
        self.held = {w for w in self.valid_list if solver.digest(w) in hold}
        self.near_held = {w[:i] + c + w[i + 1:] for w in self.held for i in range(game.SIZE) for c in game.LETTERS}
        self.clean = [w for w in self.valid_list if w not in self.held]
        self.lexicon = Lexicon(self.clean)
        self._boards = {}
        self.has_blocked_run = team_rows.has_blocked_run
        self.pool_all = solver.read_words(os.path.join(words_dir, "pool.txt"))
        self.pool = set(self.pool_all)
        self.pool_list = [w for w in self.pool_all if w not in self.held and not self.has_blocked_run(w)]
        self.pool_lexicon = Lexicon(self.pool_list)
        self.valid_lexicon = Lexicon(self.valid_list)
        self._notes = {}

    def notes_info(self, notes):
        """What a fake Proposer needs for a notes text, or None when the text is not notes.

        parsed: parse_notes. tight: at most 5 valid words fit the notes.
        keep: pool words that keep the fixed letters; obey: those that also
        obey has and bans; full: those that fit the notes. Lists in pool order.
        """
        if notes not in self._notes:
            try:
                parsed = game.parse_notes(notes)
            except ValueError:
                self._notes[notes] = None
                return None
            lex = self.pool_lexicon
            keep = set(range(len(lex.words)))
            for i, c in enumerate(parsed["fixed"]):
                if c:
                    keep &= lex.at[i][c]
            keep_words = [lex.words[n] for n in sorted(keep)]
            obey = [w for w in keep_words if all(game.obeys_notes(w, parsed).values())]
            self._notes[notes] = {
                "parsed": parsed,
                "tight": len(game.fitting_by_notes(parsed, self.valid_lexicon)) <= 5,
                "keep": keep_words,
                "obey": obey,
                "full": game.fitting_by_notes(parsed, lex),
            }
        return self._notes[notes]

    def made_up(self, rng, bases, parsed, fit, exclude, spots=None):
        """A one-letter change of a word in bases that is not a word and fits the notes (fit) or not.

        Never a word of valid.txt, one letter from a held word, a string with
        a blocked run, or a string in exclude. spots: where to change (default
        any). None after 100 tries.
        """
        if not bases:
            return None
        for _ in range(100):
            base = rng.choice(bases)
            i = rng.choice(spots) if spots else rng.randrange(game.SIZE)
            s = base[:i] + rng.choice(game.LETTERS) + base[i + 1:]
            if s in self.valid or s in self.near_held or s in exclude or self.has_blocked_run(s):
                continue
            if game.fits_notes(s, parsed) == fit:
                return s
        return None

    def board(self, text):
        """(fitting words, near misses) for a board text; never a held word.

        A near miss is a real word that fits every guess on the board but one.
        On an empty board every word fits and there are no near misses.
        """
        if text not in self._boards:
            history = game.parse(text)
            fitting = self.lexicon.fitting(history)
            near = []
            if history:
                fit = set(fitting)
                near_set = set()
                for j in range(len(history)):
                    near_set.update(self.lexicon.fitting(history[:j] + history[j + 1:]))
                near = [w for w in self.clean if w in near_set and w not in fit]
                if not near:
                    near = [w for w in self.clean if w not in fit]
            self._boards[text] = (fitting, near)
        return self._boards[text]

    def nonword(self, rng, base):
        """A one-letter change of base that is not a word, never a held word or one letter from one."""
        for _ in range(200):
            i = rng.randrange(game.SIZE)
            s = base[:i] + rng.choice(game.LETTERS) + base[i + 1:]
            if s not in self.valid and s not in self.near_held:
                return s
        return None


class FakeBackend(Backend):
    """Answers from the real rules with set error rates. For tests and --simulate only.

    player: each answer is, with chance player_valid, a random real word that
    fits the board. Otherwise it is a non-word one letter from a word that
    fits (chance nonword_share), or else a near miss: a real word that fits
    every guess but one. Draws come from one generator seeded with seed.

    referee: right with chance referee_acc; otherwise one spot of the true
    marks is changed to another mark. wordcheck: right with chance
    wordcheck_acc, else the other answer. Checker errors are fixed per input
    (seeded by the input), as a model decoding greedily would give the same
    answer to the same question every time.

    reader: the gold notes with chance reader_acc; otherwise the board's
    notes with one item dropped (an out letter, a has copy, a spot ban, a
    fixed letter or an exact count) or one letter added to out that is in no
    guess, half and half. Fixed per input.

    proposer: per board (per notes text) a quality q drawn from a beta
    distribution with mean proposer_q_tight or proposer_q_wide (tight: at
    most 5 valid words fit the notes) and concentration proposer_kappa. Each
    listed word is, with chance proposer_nonword_*, a made-up string (one
    that fits the notes with chance proposer_fit_nonword); else, with chance
    q, a pool word that obeys the notes' fixed letters, has and bans, and
    with chance proposer_out_* also keeps out the out letters and exact
    counts (so it fits); else a pool word that keeps the fixed letters. On a
    repair every set keeps the repaired word's letters. Never a tried word,
    a held word or a blocked run. Fixed per input and call (greedy or seed).
    """

    def __init__(self, world, player_valid=0.3, referee_acc=0.98, wordcheck_acc=0.95, nonword_share=0.2,
                 seed=0, temperature=1.0, tries=2, reader_acc=0.99, proposer_q_wide=0.8, proposer_q_tight=0.6,
                 proposer_kappa=1.0, proposer_out_wide=0.7, proposer_out_tight=0.6, proposer_nonword_wide=0.03,
                 proposer_nonword_tight=0.05, proposer_fit_nonword=0.3):
        super().__init__(temperature, tries)
        self.world = world
        self.player_valid, self.referee_acc, self.wordcheck_acc = player_valid, referee_acc, wordcheck_acc
        self.nonword_share, self.seed = nonword_share, seed
        self.rng = random.Random(seed)
        self.reader_acc = reader_acc
        self.proposer_q = {"wide": proposer_q_wide, "tight": proposer_q_tight}
        self.proposer_kappa = proposer_kappa
        self.proposer_out = {"wide": proposer_out_wide, "tight": proposer_out_tight}
        self.proposer_nonword = {"wide": proposer_nonword_wide, "tight": proposer_nonword_tight}
        self.proposer_fit_nonword = proposer_fit_nonword

    def _player(self, text):
        rng, world = self.rng, self.world
        fitting, near = world.board(text)
        if rng.random() < self.player_valid:
            return rng.choice(fitting)
        if near and rng.random() >= self.nonword_share:
            return rng.choice(near)
        return world.nonword(rng, rng.choice(fitting)) or rng.choice(near or fitting)

    def _checker_rng(self, task, text):
        return random.Random(f"{self.seed}:{task}:{text}")

    def _referee(self, text):
        guess, word = game.parse_referee(text)
        truth = game.referee_answer(guess, word)
        rng = self._checker_rng("referee", text)
        if rng.random() < self.referee_acc:
            return truth
        i = rng.randrange(game.SIZE)
        return truth[:i] + rng.choice([m for m in "012" if m != truth[i]]) + truth[i + 1:]

    def _wordcheck(self, text):
        truth = "yes" if game.parse_wordcheck(text) in self.world.valid else "no"
        if self._checker_rng("wordcheck", text).random() < self.wordcheck_acc:
            return truth
        return "no" if truth == "yes" else "yes"

    def _reader(self, fmt, text):
        _, wording, words = game.reader_format_parts(fmt)
        rng = random.Random(f"{self.seed}:reader:{fmt}:{text}")
        try:
            history = game.parse(text)
        except ValueError:
            return ""
        if rng.random() < self.reader_acc:
            return game.notes(history, wording, words)
        f = game.facts(history)
        if not words:
            f["words"] = None
        drops = ([("out", j) for j in range(len(f["out"]))] + [("has", j) for j in range(len(f["has"]))]
                 + [("bans", i, j) for i in range(game.SIZE) for j in range(len(f["bans"][i]))]
                 + [("fixed", i) for i in range(game.SIZE) if f["fixed"][i]]
                 + [("only", j) for j in range(len(f["only"]))])
        seen = {c for g, _ in history for c in g}
        adds = [c for c in game.LETTERS if c not in seen]
        drop = rng.random() < 0.5
        if not drops:
            drop = False
        if not adds:
            drop = True
        if not drop:
            f["out"] = f["out"] + (rng.choice(adds),)
            return game.render_notes(f, wording)
        item = rng.choice(drops)
        if item[0] == "bans":
            _, i, j = item
            bans = list(f["bans"])
            bans[i] = bans[i][:j] + bans[i][j + 1:]
            f["bans"] = tuple(bans)
        elif item[0] == "fixed":
            fixed = list(f["fixed"])
            fixed[item[1]] = None
            f["fixed"] = tuple(fixed)
        else:
            key, j = item
            f[key] = f[key][:j] + f[key][j + 1:]
        return game.render_notes(f, wording)

    @staticmethod
    def _pick(rng, words, exclude):
        """A random word of words not in exclude, or None."""
        if not words:
            return None
        for _ in range(20):
            w = rng.choice(words)
            if w not in exclude:
                return w
        left = [w for w in words if w not in exclude]
        return rng.choice(left) if left else None

    def _proposer(self, fmt, text, call):
        world = self.world
        _, _, target = game.proposer_format_parts(fmt)
        count = game.PROPOSER_LIST if target.startswith("list") else 1
        rng = random.Random(f"{self.seed}:proposer:{fmt}:{text}:{call}")
        try:
            notes, fix, tried = game.parse_proposer(text)
        except ValueError:
            notes, fix, tried = None, None, []
        info = world.notes_info(notes) if notes is not None else None
        exclude = set(tried)
        drawn = []
        if info is None:  # not notes: random pool words
            for _ in range(count):
                w = self._pick(rng, world.pool_list, exclude)
                if w is None:
                    break
                drawn.append(w)
                exclude.add(w)
            return " ".join(drawn)
        parsed = info["parsed"]
        kind = "tight" if info["tight"] else "wide"
        m = self.proposer_q[kind]
        q_rng = random.Random(f"{self.seed}:proposer-q:{notes}")
        q = m if m in (0, 1) else q_rng.betavariate(m * self.proposer_kappa, (1 - m) * self.proposer_kappa)
        keep, obey, full = info["keep"], info["obey"], info["full"]
        if fix is not None:
            pattern = game.repair_pattern(parsed, fix)

            def matches(w):
                return all(p is None or w[i] == p for i, p in enumerate(pattern))

            keep = [w for w in keep if matches(w)]
            obey = [w for w in obey if matches(w)]
            full = [w for w in full if matches(w)]
            open_spots = [i for i, p in enumerate(pattern) if p is None]
        else:
            open_spots = [i for i, p in enumerate(parsed["fixed"]) if p is None]
        for _ in range(count):
            w = None
            if rng.random() < self.proposer_nonword[kind]:
                fit = rng.random() < self.proposer_fit_nonword
                bases = full or keep or world.pool_list
                w = world.made_up(rng, bases, parsed, fit, exclude, open_spots if fit else None)
                if w is None:
                    w = self._pick(rng, world.pool_list, exclude)
            elif rng.random() < q and obey:
                w = self._pick(rng, full if rng.random() < self.proposer_out[kind] else obey, exclude)
                w = w or self._pick(rng, obey, exclude)
            if w is None:
                w = self._pick(rng, keep, exclude) or self._pick(rng, world.pool_list, exclude)
            if w is None:
                break
            drawn.append(w)
            exclude.add(w)
        return " ".join(drawn)

    def calls(self, task, fmt, text, temperature, seeds):
        if task not in ("player", "referee", "wordcheck", "reader", "proposer"):
            raise KeyError(task)
        answer = {"player": self._player, "referee": self._referee, "wordcheck": self._wordcheck}.get(task)
        # A spelled format draws exactly what its base format draws, then spells it.
        base, spelled = game.spelled_base(fmt) if task in ("player", "proposer") else (fmt, False)
        out = []
        for seed in seeds:
            if task == "reader":
                a = self._reader(fmt, text)
            elif task == "proposer":
                a = self._proposer(base, text, "greedy" if temperature == 0 else seed)
            else:
                a = answer(text)
            if spelled:
                a = game.spell_words(a.split(" ")) if a else ""
            self.record(task, fmt, text, a, seconds=0.0, temperature=temperature, seed=seed)
            out.append(a)
        return out


class EndpointBackend(Backend):
    """An OpenAI-compatible chat-completions endpoint, one model name per task.

    Each call sends one user message, the input, and only these fields:
    model, messages, max_tokens, temperature, and seed when temperature is
    above 0. One answer per call: the player's extra candidates are separate
    calls at --temperature with different seeds, sent side by side. A Model
    served this way already holds its rules, so no system message is sent;
    send_rules adds the rules text as one, for an endpoint that serves a bare
    model. Calls answered 429 or 503 are tried again after the Retry-After
    time; calls that get no answer (a timeout, a dropped connection) are tried
    again after 1, 2, 4, ... seconds. The API key is read from the environment variable named by
    api_key_env.
    """

    def __init__(self, base_url, models, api_key_env="FACET_API_KEY", temperature=1.0, tries=2,
                 concurrency=8, timeout=60.0, retries=6, send_rules=False, sleep=time.sleep):
        super().__init__(temperature, tries)
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.models = dict(models)
        key = os.environ.get(api_key_env)
        if not key:
            raise SystemExit(f"set the API key in the environment variable {api_key_env}")
        self.key = key
        self.concurrency, self.timeout, self.retries = concurrency, timeout, retries
        self.send_rules, self.sleep = send_rules, sleep

    def body(self, task, fmt, text, temperature, seed):
        if task not in self.models:
            raise ValueError(f"no model name for {task}")
        messages = [{"role": "user", "content": text}]
        if self.send_rules:
            import train_local
            messages.insert(0, {"role": "system", "content": train_local.rules(task, fmt)})
        spelled = task in SPELLED_MAX_TOKENS and game.spelled_base(fmt)[1]
        body = {"model": self.models[task], "messages": messages,
                "max_tokens": SPELLED_MAX_TOKENS[task] if spelled else MAX_TOKENS[task], "temperature": temperature}
        if temperature > 0 and seed is not None:
            body["seed"] = seed
        return body

    def post(self, body):
        data = json.dumps(body).encode("utf-8")
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(self.url, data=data, method="POST", headers={
                "Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                if e.code not in (429, 503) or attempt == self.retries:
                    detail = e.read().decode("utf-8", "replace")[:300]
                    raise RuntimeError(f"{self.url} answered {e.code}: {detail}") from None
                wait = e.headers.get("Retry-After")
                try:
                    wait = float(wait)
                except (TypeError, ValueError):
                    wait = 2.0 ** attempt
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                # No answer at all: a timeout, a dropped connection, a name lookup that failed.
                if attempt == self.retries:
                    raise RuntimeError(f"{self.url} gave no answer: {e}") from None
                wait = 2.0 ** attempt
            self.sleep(min(max(wait, 0.0), 60.0))
        raise AssertionError("not reached")

    def _one(self, task, fmt, text, temperature, seed):
        t0 = time.time()
        reply = self.post(self.body(task, fmt, text, temperature, seed))
        seconds = time.time() - t0
        content = reply["choices"][0]["message"].get("content") or ""
        usage = reply.get("usage") or {}
        return content.strip(), seconds, usage.get("prompt_tokens"), usage.get("completion_tokens")

    def calls(self, task, fmt, text, temperature, seeds):
        if len(seeds) == 1:
            results = [self._one(task, fmt, text, temperature, seeds[0])]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(self.concurrency, len(seeds)))) as ex:
                results = list(ex.map(lambda s: self._one(task, fmt, text, temperature, s), seeds))
        out = []
        for seed, (answer, seconds, tin, tout) in zip(seeds, results):
            self.record(task, fmt, text, answer, seconds=seconds, tokens_in=tin, tokens_out=tout,
                        temperature=temperature, seed=seed)
            out.append(answer)
        return out


class LocalBackend(Backend):
    """The base on this machine with one saved LoRA adapter per task, switched per call.

    adapters maps a task to an adapter folder, or to "base" for the plain
    base. The rules text for the task and format is the system message, as in
    training. Decoding is held to the task's shape. The player's extra
    candidates are sampled in one batch per round, seeded with the round's
    first seed; each is one trace line, with the batch's seconds shared out.
    """

    def __init__(self, adapters, temperature=1.0, tries=2, log=print):
        super().__init__(temperature, tries)
        import train_local
        self.tl = train_local
        self.lm = train_local.LocalModel(log)
        self.names = {}
        load = {}
        for task, path in adapters.items():
            if path == train_local.BASE_ADAPTER:
                self.names[task] = train_local.BASE_ADAPTER
            else:
                self.names[task] = task
                load[task] = path
        if load:
            self.lm.load_adapters(load)
        else:
            self.lm.to_device()
        self._prompts = {}

    def calls(self, task, fmt, text, temperature, seeds):
        if task not in self.names:
            raise ValueError(f"no adapter for {task}")
        key = (task, fmt, text)
        if key not in self._prompts:
            if len(self._prompts) > 20000:
                self._prompts.clear()
            self._prompts[key] = self.lm.prompt_ids(self.tl.rules(task, fmt), text)
        prompt = self._prompts[key]
        shape = self.tl.shape_key(task, fmt)  # the output shape: the task itself for the first three Models
        t0 = time.time()
        if temperature > 0:
            seqs = self.lm.generate(shape, [prompt], adapter=self.names[task], temperature=temperature,
                                    seed=seeds[0], n=len(seeds))[0]
        else:
            seqs = [self.lm.generate(shape, [prompt], adapter=self.names[task])[0][0] for _ in seeds]
        seconds = (time.time() - t0) / len(seeds)
        out = []
        for m, (answer, used) in enumerate(seqs):
            self.record(task, fmt, text, answer, seconds=seconds, tokens_in=len(prompt), tokens_out=used,
                        temperature=temperature, seed=seeds[0], sample=m)
            out.append(answer)
        return out


# The loop.

def play_move(history, backends, k=8, team=TEAMS[-1], formats=None, trace=None, cache=None):
    """One move on a board: what the team plays, and why.

    history: the board's guesses and their marks, oldest first. backends: one
    Backend for all three tasks, or {task: Backend}. k: the most candidates
    asked of the player (the player alone asks for one). formats: {task:
    format}; default pairs for the player, spaced for the checkers. cache: a
    dict to keep checker answers by input, or None.

    A spelled player format (pairs-spelled) shows the board in its base
    format; each answer, "s l o p e", is written without its spaces
    (game.unspell) and the loop goes on as before. record["raw"] holds those
    plain answers and record["spelled"] the answers as the player wrote them.
    """
    models = team_models(team)
    formats = {"player": "pairs", "referee": "spaced", "wordcheck": "spaced", **(formats or {})}
    board_fmt, spelled = game.spelled_base(formats["player"])
    if not isinstance(backends, dict):
        backends = {t: backends for t in TASKS}
    if trace is None:
        trace = Trace()
    for t in models:
        backends[t].trace = trace

    def check(task, text):
        key = (task, formats[task], text)
        if cache is not None and key in cache:
            trace.call(task, formats[task], text, cache[key], seconds=0.0, tokens_in=0, tokens_out=0, cached=True)
            return cache[key]
        answer = backends[task].ask(task, formats[task], text, 1)[0]
        if cache is not None:
            cache[key] = answer
        return answer

    board = game.render(history, board_fmt)
    raw = backends["player"].ask("player", formats["player"], board, 1 if models == ["player"] else k)
    written = raw
    if spelled:
        raw = [game.unspell(a) for a in written]
    candidates = list(dict.fromkeys(a for a in raw if isinstance(a, str) and WORD.fullmatch(a)))
    record = {"raw": raw, "candidates": candidates, "checks": [], "chosen": None, "fallback": False}
    if spelled:
        record["spelled"] = written
    if models == ["player"]:
        record["move"] = raw[0] if raw else ""
        record["chosen"] = 0 if candidates and raw[0] == candidates[0] else None
        return record
    for i, c in enumerate(candidates):
        trace.context["candidate"] = i
        result = {"candidate": c, "wordcheck": None, "referee": [], "passed": False, "why": None}
        record["checks"].append(result)
        if "wordcheck" in models:
            result["wordcheck"] = check("wordcheck", game.render_wordcheck(c, formats["wordcheck"]))
            if result["wordcheck"] != "yes":
                result["why"] = "the word check did not say yes"
                continue
        for n, (guess, marks) in enumerate(history, 1):
            said = check("referee", game.render_referee(guess, c, formats["referee"]))
            result["referee"].append(said)
            if said != marks_text(marks):
                result["why"] = f"guess {n}: the referee gave {said}, the board shows {marks_text(marks)}"
                break
        else:
            result["passed"] = True
            record["chosen"] = i
            record["move"] = c
            break
    trace.context["candidate"] = None
    if record["chosen"] is None:
        record["fallback"] = True
        record["move"] = candidates[0] if candidates else (raw[0] if raw else "")
    return record


def play_boards(boards, backends, k, team, formats=None, trace=None, cache=None, done=None):
    """play_move on every board; each record also holds its board id and its trace lines.

    done, when given, is called with each record as soon as its board is played.
    """
    trace = trace or Trace()
    records = []
    for b in boards:
        trace.start(b["id"])
        r = play_move(b["history"], backends, k, team, formats, trace, cache)
        r["id"] = b["id"]
        r["calls"] = trace.move
        records.append(r)
        if done:
            done(r)
    return records


# Scoring afterwards, with the real rules.

def judge(boards, records, team, fmt, valid_words, grader=None):
    """The summary of a run: the share of valid moves and what the loop did."""
    models = team_models(team)
    grader = grader or scoring.load_grader()
    lines = [json.dumps({"id": r["id"], "output": r["move"]}, ensure_ascii=False) + "\n" for r in records]
    result = scoring.score(boards, lines, fmt, grader)
    n = len(records)

    def ok(word, history):
        return isinstance(word, str) and word in valid_words and game.fits(word, history)

    failures = dict.fromkeys(FAILURES, 0)
    first_valid = changed = changed_to_valid = fell_back = any_valid = 0
    calls = {t: 0 for t in models}
    kept = {t: 0 for t in models}
    tokens = {"in": 0, "out": 0, "known": True}
    seconds = 0.0
    for b, r in zip(boards, records):
        h = [(g, tuple(int(m) for m in ms)) for g, ms in b["history"]]
        valid_cands = [c for c in r["candidates"] if ok(c, h)]
        first = r["raw"][0] if r["raw"] else None
        first_valid += ok(first, h)
        any_valid += bool(valid_cands)
        fell_back += r["fallback"]
        if not r["fallback"] and r["move"] != first:
            changed += 1
            changed_to_valid += ok(r["move"], h) and not ok(first, h)
        for line in r["calls"]:
            if line["cached"]:
                kept[line["task"]] += 1
                continue
            calls[line["task"]] += 1
            seconds += line["seconds"] or 0.0
            if line["tokens_in"] is None or line["tokens_out"] is None:
                tokens["known"] = False
            else:
                tokens["in"] += line["tokens_in"]
                tokens["out"] += line["tokens_out"]
        move = r["move"]
        if ok(move, h):
            continue
        if not (isinstance(move, str) and WORD.fullmatch(move)):
            kind = "not_five_letters"
        elif r["fallback"] or models == ["player"]:
            kind = "rejected_every_valid" if valid_cands else "no_valid_candidate"
        elif move not in valid_words:
            kind = "wordcheck_passed_nonword" if "wordcheck" in models else "nonword_unchecked"
        else:
            kind = "referee_passed_bad"
        failures[kind] += 1
    if result["valid"] != n - sum(failures.values()):
        raise AssertionError("the grader and the rules disagree on a move")

    def per_move(x):
        return round(x / n, 3) if n else None

    return {
        "team": team,
        "boards": n,
        "valid": result["valid"],
        "share": result["share"],
        "wilson95": result["wilson95"],
        "first_candidate_valid": {"moves": first_valid, "share": per_move(first_valid),
                                  "wilson95": scoring.wilson(first_valid, n)},
        "some_candidate_valid": any_valid,
        "loop_changed_move": changed,
        "changed_to_valid": changed_to_valid,
        "fell_back": fell_back,
        "candidates_per_move": per_move(sum(len(r["candidates"]) for r in records)),
        "calls_per_move": {**{t: per_move(c) for t, c in calls.items()}, "all": per_move(sum(calls.values()))},
        "kept_answers_per_move": {t: per_move(c) for t, c in kept.items() if t != "player"},
        "tokens_per_move": ({"in": per_move(tokens["in"]), "out": per_move(tokens["out"])}
                            if tokens["known"] else None),
        "seconds_per_move": per_move(seconds),
        "failures": failures,
        "failure_meaning": FAILURES,
        "score": result,
    }


def read_boards(which, limit=0, data_dir=DATA):
    boards = scoring.read_boards(os.path.join(data_dir, BOARD_FILES[which]))
    return boards[:limit] if limit else boards


def simulate(boards, world, team, k, player_valid, referee_acc, wordcheck_acc, seed=0, grader=None, cache=True,
             player_format="pairs"):
    """Play the boards with FakeBackend and judge the run. player_format may be spelled (pairs-spelled)."""
    fake = FakeBackend(world, player_valid, referee_acc, wordcheck_acc, seed=seed)
    formats = None if player_format == "pairs" else {"player": player_format}
    records = play_boards(boards, fake, k, team, formats, cache={} if cache else None)
    return judge(boards, records, team, "pairs", world.valid, grader)


def grid(boards, world, k, wordcheck_acc, seed=0, out=print):
    grader = scoring.load_grader()
    alone_share = {}
    head = "| player valid | alone | " + " | ".join(f"referee {a}" for a in GRID_REFEREE) + " |"
    for team in ("player+referee", "player+referee+wordcheck"):
        title = "player + referee" if team == "player+referee" else f"player + referee + word check ({wordcheck_acc})"
        out(f"\n{title}, k = {k}, {len(boards)} validation boards: share of valid moves\n")
        out(head)
        out("|---" * (len(GRID_REFEREE) + 2) + "|")
        for p in GRID_PLAYER:
            if p not in alone_share:
                alone_share[p] = simulate(boards, world, "player", k, p, 1.0, 1.0, seed, grader)["share"]
            alone = alone_share[p]
            cells = [simulate(boards, world, team, k, p, a, wordcheck_acc, seed, grader)["share"]
                     for a in GRID_REFEREE]
            out(f"| {p} | {alone:.3f} | " + " | ".join(f"{c:.3f}" for c in cells) + " |")


# The split teams: a Reader writes notes, a Proposer lists words, the checkers pick one.

NO_YES = ("play", "ask-again")  # when no word that passed the referee got a yes from the word check

def play_split_move(history, backends, team, formats=None, trace=None, cache=None, gold_notes=False, retries=1,
                    repairs=4, max_proposer_calls=6, temperature=1.0, repair_temperature=0.0, no_yes="play"):
    """One move of a split team on a board: what it plays, and why.

    history: the board's guesses and their marks, oldest first. backends: one
    Backend for every task, or {task: Backend}. formats: {task: format},
    merged over SPLIT_FORMATS; the Reader's notes form must equal the
    Proposer's. cache: a dict to keep greedy answers by input, or None.
    gold_notes: test mode, code writes the notes and the Reader is not asked.
    no_yes: what to do when words passed the referee but the word check said
    yes to none of them. "play" plays the first of them at once. "ask-again"
    keeps them as a last resort, tells the Proposer they were tried, and asks
    it again while calls remain.

    Every step here is string work on Model answers: render the board, join
    the notes with the tried words, write a spelled answer's words without
    their spaces, split an answer on spaces, compare a referee answer with the
    board's marks as text, count calls.
    """
    models = split_models(team)
    formats = {**SPLIT_FORMATS, **(formats or {})}
    wording, with_words, _ = game.proposer_format_parts(formats["proposer"])
    spelled = game.spelled_base(formats["proposer"])[1]
    form = game.notes_form(wording, with_words)
    if not gold_notes:
        board_fmt, reader_wording, reader_words = game.reader_format_parts(formats["reader"])
        if game.notes_form(reader_wording, reader_words) != form:
            raise ValueError(f"the reader format {formats['reader']} writes notes the proposer format "
                             f"{formats['proposer']} does not read")
    if max_proposer_calls < 1 or retries < 0 or repairs < 0:
        raise ValueError("max_proposer_calls must be 1 or more, retries and repairs 0 or more")
    if no_yes not in NO_YES:
        raise ValueError(f"no_yes must be one of {NO_YES}")
    again = no_yes == "ask-again"
    used = [t for t in models if not (gold_notes and t == "reader")]
    if not isinstance(backends, dict):
        backends = {t: backends for t in used}
    if trace is None:
        trace = Trace()
    for t in used:
        backends[t].trace = trace
    trace.context.update(candidate=None, proposer_call=None, proposer_kind=None)

    def ask(task, text, temp=0.0, seed=None):
        fmt = formats[task]
        key = (task, fmt, text)
        keep = cache is not None and temp == 0 and seed is None
        if keep and key in cache:
            trace.call(task, fmt, text, cache[key], seconds=0.0, tokens_in=0, tokens_out=0, cached=True)
            return cache[key]
        answer = backends[task].calls(task, fmt, text, temp, [seed])[0]
        if keep:
            cache[key] = answer
        return answer

    record = {"notes": None, "notes_source": "gold" if gold_notes else "reader", "proposer_calls": [],
              "checks": [], "move": None, "chosen": None, "fallback": False, "proposer_calls_used": 0}
    if gold_notes:
        notes = game.notes(history, wording, with_words)  # test mode only: code writes the notes
    else:
        notes = ask("reader", game.render(history, board_fmt))
    record["notes"] = notes
    checked = []  # every word checked on this board, in order
    failed = []   # the words the referee rejected, in check order
    held = []     # ask-again only: indexes of words that passed the referee but got a no

    def check(n, words):
        """Check the new words of call n in order; the index in checks of the move, or None."""
        first_passing = None
        for w in words:
            i = len(record["checks"])
            trace.context["candidate"] = i
            checked.append(w)
            result = {"word": w, "call": n, "referee": [], "passed": False, "why": None, "wordcheck": None}
            record["checks"].append(result)
            for g in range(len(history), 0, -1):  # newest guess first
                guess, marks = history[g - 1]
                said = ask("referee", game.render_referee(guess, w, formats["referee"]))
                result["referee"].append({"guess": g, "said": said})
                if said != marks_text(marks):
                    result["why"] = f"guess {g}: the referee gave {said}, the board shows {marks_text(marks)}"
                    break
            else:
                result["passed"] = True
            if not result["passed"]:
                failed.append(w)
                continue
            if "wordcheck" not in models:
                return i
            result["wordcheck"] = ask("wordcheck", game.render_wordcheck(w, formats["wordcheck"]))
            if result["wordcheck"] == "yes":
                return i
            result["why"] = "the word check said no"
            if again:
                held.append(i)
            elif first_passing is None:
                first_passing = i
        return first_passing  # "play": the word check orders and never vetoes; "ask-again": None

    def propose(kind, fix, temp, seed):
        n = len(record["proposer_calls"]) + 1
        trace.context.update(candidate=None, proposer_call=n, proposer_kind=kind)
        # The words to tell the Proposer not to repeat: the ones the referee
        # rejected and, in ask-again mode, the ones the word check said no to.
        tried = [c["word"] for c in record["checks"] if not c["passed"] or c["wordcheck"] == "no"] if again else list(failed)
        text = game.render_proposer(notes, tried, fix)
        raw = ask("proposer", text, temp, seed)
        words = game.split_words(game.unspell(raw) if spelled else raw)
        new = [w for w in words if w not in checked]
        record["proposer_calls"].append({"n": n, "kind": kind, "input": text, "raw": raw, "words": words,
                                         "new": new, "fix": fix, "temperature": temp, "seed": seed})
        chosen = check(n, new)
        trace.context["candidate"] = None
        return chosen

    chosen = propose("first", None, 0.0, None)
    tries = 0
    while chosen is None and tries < retries and len(record["proposer_calls"]) < max_proposer_calls:
        tries += 1
        chosen = propose("retry", None, temperature, tries)
    fixes = []
    while chosen is None and len(fixes) < repairs and len(record["proposer_calls"]) < max_proposer_calls:
        fix = next((w for w in failed if w not in fixes), None)
        if fix is None:
            break
        fixes.append(fix)
        chosen = propose("repair", fix, repair_temperature,
                         None if repair_temperature == 0 else 100 + len(fixes))
    trace.context.update(candidate=None, proposer_call=None, proposer_kind=None)
    record["proposer_calls_used"] = len(record["proposer_calls"])
    if again:
        record["last_resort"] = chosen is None and len(held) > 0
        if record["last_resort"]:
            chosen = held[0]  # nothing got a yes: play the first word that passed the referee
    record["chosen"] = chosen
    if chosen is not None:
        record["move"] = record["checks"][chosen]["word"]
        return record
    record["fallback"] = True
    first = record["proposer_calls"][0]
    if first["words"]:
        record["move"] = first["words"][0]
    elif record["checks"]:
        record["move"] = record["checks"][0]["word"]
    else:
        record["move"] = first["raw"] if isinstance(first["raw"], str) else ""
    return record


def play_split_boards(boards, backends, team, formats=None, trace=None, cache=None, done=None, **loop_options):
    """play_split_move on every board; each record also holds its board id and its trace lines.

    done, when given, is called with each record as soon as its board is played.
    """
    trace = trace or Trace()
    records = []
    for b in boards:
        trace.start(b["id"])
        r = play_split_move(b["history"], backends, team, formats, trace, cache, **loop_options)
        r["id"] = b["id"]
        r["calls"] = trace.move
        records.append(r)
        if done:
            done(r)
    return records


def judge_split(boards, records, team, valid_words, pool_words, grader=None, formats=None, gold_notes=False):
    """The summary of a split team's run, scored afterwards with the real rules."""
    from make_rows import Lexicon
    models = split_models(team)
    formats = {**SPLIT_FORMATS, **(formats or {})}
    grader = grader or scoring.load_grader()
    lines = [json.dumps({"id": r["id"], "output": r["move"]}, ensure_ascii=False) + "\n" for r in records]
    result = scoring.score(boards, lines, "pairs", grader)
    n = len(records)
    lexicon = None if gold_notes else Lexicon(sorted(valid_words))
    if not gold_notes:
        _, reader_wording, reader_words = game.reader_format_parts(formats["reader"])

    def ok(word, history):
        return isinstance(word, str) and word in valid_words and game.fits(word, history)

    def wilson(k, m):
        return {"boards": m, "share": round(k / m, 4) if m else None, "wilson95": scoring.wilson(k, m)}

    failures = dict.fromkeys(SPLIT_FAILURES, 0)
    recall = recall_first = first_word = fell_back = checked = 0
    tight = {"boards": 0, "valid": 0, "recall": 0}
    by_depth, by_fit = {}, {}
    used_hist = {}
    notes_stats = {"boards": 0, "exact": 0, "too_strict": 0, "too_loose": 0, "unreadable": 0}
    listed = {"words": 0, "pool": 0, "real": 0, "fits": 0, "valid": 0}
    calls = {t: 0 for t in models}
    kept = {t: 0 for t in models}
    tokens = {"in": 0, "out": 0, "known": True}
    seconds = 0.0
    for b, r in zip(boards, records):
        h = [(g, tuple(int(m) for m in ms)) for g, ms in b["history"]]
        all_words = list(dict.fromkeys(w for c in r["proposer_calls"] for w in c["words"]))
        first_words = r["proposer_calls"][0]["words"] if r["proposer_calls"] else []
        any_valid = any(ok(w, h) for w in all_words)
        recall += any_valid
        recall_first += any(ok(w, h) for w in first_words)
        first_word += bool(first_words) and ok(first_words[0], h)
        for c in r["proposer_calls"]:
            for w in c["words"]:
                listed["words"] += 1
                listed["pool"] += w in pool_words
                listed["real"] += w in valid_words
                listed["fits"] += game.fits(w, h)
                listed["valid"] += ok(w, h)
        fell_back += r["fallback"]
        checked += len(r["checks"])
        used_hist[r["proposer_calls_used"]] = used_hist.get(r["proposer_calls_used"], 0) + 1
        move_ok = ok(r["move"], h)
        depth = b.get("depth", len(h))
        for groups, key in ((by_depth, str(depth)), (by_fit, scoring.fit_bin(b.get("fit_valid")))):
            g = groups.setdefault(key, {"boards": 0, "valid": 0, "recall": 0})
            g["boards"] += 1
            g["valid"] += move_ok
            g["recall"] += any_valid
        if isinstance(b.get("fit_valid"), int) and b["fit_valid"] <= 5:
            tight["boards"] += 1
            tight["valid"] += move_ok
            tight["recall"] += any_valid
        exact = True
        if not gold_notes:
            gold = game.notes(h, reader_wording, reader_words)
            exact = r["notes"] == gold
            notes_stats["boards"] += 1
            notes_stats["exact"] += exact
            if not exact:
                try:
                    parsed = game.parse_notes(r["notes"])
                except ValueError:
                    notes_stats["unreadable"] += 1
                else:
                    a = set(game.fitting_by_notes(parsed, lexicon))
                    want = set(lexicon.fitting(h))
                    notes_stats["too_strict"] += bool(want - a)
                    notes_stats["too_loose"] += bool(a - want)
        for line in r["calls"]:
            if line["cached"]:
                kept[line["task"]] += 1
                continue
            calls[line["task"]] += 1
            seconds += line["seconds"] or 0.0
            if line["tokens_in"] is None or line["tokens_out"] is None:
                tokens["known"] = False
            else:
                tokens["in"] += line["tokens_in"]
                tokens["out"] += line["tokens_out"]
        if move_ok:
            continue
        move = r["move"]
        if not (isinstance(move, str) and WORD.fullmatch(move)):
            kind = "not_five_letters"
        elif r["fallback"]:
            kind = ("rejected_every_valid" if any_valid else "no_valid_proposed" if exact else "reader_wrong")
        elif move not in valid_words:
            if "wordcheck" not in models:
                kind = "nonword_unchecked"
            else:
                said = r["checks"][r["chosen"]]["wordcheck"]
                kind = "wordcheck_passed_nonword" if said == "yes" else "nonword_no_yes"
        else:
            kind = "referee_passed_bad"
        failures[kind] += 1
    if result["valid"] != n - sum(failures.values()):
        raise AssertionError("the grader and the rules disagree on a move")

    def per_move(x):
        return round(x / n, 3) if n else None

    def share(k, m):
        return round(k / m, 4) if m else None

    top = max([6] + list(used_hist))
    return {
        "team": team,
        "gold_notes": bool(gold_notes),
        "test_mode": GOLD_NOTES_TEST_MODE if gold_notes else None,
        "boards": n,
        "valid": result["valid"],
        "share": result["share"],
        "wilson95": result["wilson95"],
        "recall": wilson(recall, n),
        "recall_first_call": wilson(recall_first, n),
        "first_word_valid": wilson(first_word, n),
        "tight": {"boards": tight["boards"], "valid": tight["valid"], "share": share(tight["valid"], tight["boards"]),
                  "recall": share(tight["recall"], tight["boards"])},
        "by_depth": {k: {"boards": v["boards"], "valid": v["valid"], "recall": share(v["recall"], v["boards"])}
                     for k, v in sorted(by_depth.items(), key=lambda kv: int(kv[0]))},
        "by_fit_valid": {name: {"boards": by_fit[name]["boards"], "valid": by_fit[name]["valid"],
                                "recall": share(by_fit[name]["recall"], by_fit[name]["boards"])}
                         for name in [x for x, _, _ in scoring.BINS] + ["other"] if name in by_fit},
        "fell_back": fell_back,
        "words_checked_per_move": per_move(checked),
        "proposer_calls_used": {"mean": per_move(sum(k * v for k, v in used_hist.items())),
                                "histogram": {str(k): used_hist.get(k, 0) for k in range(1, top + 1)}},
        "listed_words": {"words": listed["words"],
                         **{k: share(listed[k], listed["words"]) for k in ("pool", "real", "fits", "valid")}},
        "calls_per_move": {**{t: per_move(c) for t, c in calls.items()}, "all": per_move(sum(calls.values()))},
        "kept_answers_per_move": {t: per_move(c) for t, c in kept.items()},
        "tokens_per_move": ({"in": per_move(tokens["in"]), "out": per_move(tokens["out"])}
                            if tokens["known"] else None),
        "seconds_per_move": per_move(seconds),
        "reader_notes": None if gold_notes else {
            "boards": notes_stats["boards"], "exact": notes_stats["exact"],
            "share": share(notes_stats["exact"], notes_stats["boards"]),
            "too_strict": notes_stats["too_strict"], "too_loose": notes_stats["too_loose"],
            "unreadable": notes_stats["unreadable"]},
        "failures": failures,
        "failure_meaning": SPLIT_FAILURES,
        "score": result,
    }


def simulate_split(boards, world, team, formats=None, seed=0, grader=None, cache=True, gold_notes=False, loop=None,
                   **fake_options):
    """Play the boards with FakeBackend and judge the run. loop: options for play_split_move."""
    fake = FakeBackend(world, seed=seed, **fake_options)
    records = play_split_boards(boards, fake, team, formats, cache={} if cache else None, gold_notes=gold_notes,
                                **(loop or {}))
    return judge_split(boards, records, team, world.valid, world.pool, grader, formats, gold_notes)


def main(argv=None):
    ap = argparse.ArgumentParser(description="A team of narrow Models plays one move per board.")
    ap.add_argument("--boards", default="valid", choices=sorted(BOARD_FILES), help="which boards (default valid)")
    ap.add_argument("--limit", type=int, default=0, help="play the first N boards (default: all)")
    ap.add_argument("--k", type=int, default=8, help="the most candidates asked of the player (default 8)")
    ap.add_argument("--team", default=TEAMS[-1], choices=ALL_TEAMS,
                    help="who plays (default player+referee+wordcheck)")
    ap.add_argument("--backend", default="local", choices=("local", "endpoint", "fake"))
    ap.add_argument("--player-format", default="pairs", choices=game.FORMATS + game.PLAYER_SPELLED_FORMATS,
                    help="the board format (default pairs); with -spelled, the player writes its word spelled")
    ap.add_argument("--referee-format", default="spaced", choices=game.TEAM_FORMATS,
                    help="the referee's input format (default spaced)")
    ap.add_argument("--wordcheck-format", default="spaced", choices=game.TEAM_FORMATS,
                    help="the word check's input format (default spaced)")
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="for the player's extra candidates, or a split team's retry calls (default 1.0)")
    ap.add_argument("--tries", type=int, default=2, help="player calls per candidate wanted, at most (default 2)")
    ap.add_argument("--no-cache", action="store_true", help="send every checker question, even one asked before")
    ap.add_argument("--out", help="output folder (default fiveletter/runs/team-<team>-<backend>-<boards>)")
    split = ap.add_argument_group("split teams (reader+proposer+referee[+wordcheck])")
    split.add_argument("--reader-format", default=SPLIT_FORMATS["reader"], choices=game.READER_FORMATS,
                       help=f"the Reader's format, board then notes (default {SPLIT_FORMATS['reader']})")
    split.add_argument("--proposer-format", default=SPLIT_FORMATS["proposer"],
                       choices=game.PROPOSER_FORMATS + game.PROPOSER_SPELLED_FORMATS,
                       help=f"the Proposer's format, notes then answer (default {SPLIT_FORMATS['proposer']}); "
                            "with -spelled, it writes its words spelled")
    split.add_argument("--gold-notes", action="store_true",
                       help="test mode: code writes the notes in place of the Reader; not a team result")
    split.add_argument("--retries", type=int, default=1, help="Proposer calls with the tried words (default 1)")
    split.add_argument("--repairs", type=int, default=4, help="Proposer calls that repair a word (default 4)")
    split.add_argument("--no-yes", default="play", choices=NO_YES,
                       help="when words passed the referee but the word check said yes to none: play the first "
                            "(default), or ask-again while Proposer calls remain and keep them as a last resort")
    split.add_argument("--max-proposer-calls", type=int, default=6, help="Proposer calls per board, at most (default 6)")
    split.add_argument("--repair-temperature", type=float, default=0.0, help="for repair calls (default 0, greedy)")
    loc = ap.add_argument_group("local backend")
    for t in TASKS + SPLIT_TASKS:
        loc.add_argument(f"--{t}-adapter", help=f"the {t}'s saved LoRA folder, or base for the plain base")
    end = ap.add_argument_group("endpoint backend")
    end.add_argument("--base-url", help="e.g. https://api.example.com/v1")
    end.add_argument("--api-key-env", default="FACET_API_KEY", help="the environment variable with the key")
    for t in TASKS + SPLIT_TASKS:
        end.add_argument(f"--{t}-model", help=f"the {t}'s model name; pin a version where the endpoint allows it")
    end.add_argument("--concurrency", type=int, default=8, help="player calls in flight at once (default 8)")
    end.add_argument("--send-rules", action="store_true", help="send the rules text as a system message")
    fake = ap.add_argument_group("fake backend and simulation")
    fake.add_argument("--simulate", action="store_true", help="play the boards with the fake backend; print only")
    fake.add_argument("--grid", action="store_true", help="with --simulate: print the table over accuracies")
    fake.add_argument("--player-valid", type=float, default=0.3, help="chance a candidate is valid (default 0.3)")
    fake.add_argument("--referee-acc", type=float, default=0.98, help="referee accuracy (default 0.98)")
    fake.add_argument("--wordcheck-acc", type=float, default=0.95, help="word check accuracy (default 0.95)")
    fake.add_argument("--seed", type=int, default=0, help="the fake backend's seed (default 0)")
    fake.add_argument("--reader-acc", type=float, default=0.99, help="chance the fake Reader is right (default 0.99)")
    fake.add_argument("--proposer-q-wide", type=float, default=0.8,
                      help="mean chance a fake Proposer word obeys the notes, on a wide board (default 0.8)")
    fake.add_argument("--proposer-q-tight", type=float, default=0.6,
                      help="the same on a tight board, at most 5 valid words (default 0.6)")
    fake.add_argument("--proposer-kappa", type=float, default=1.0,
                      help="how much that chance varies from board to board: lower varies more (default 1.0)")
    fake.add_argument("--proposer-out-wide", type=float, default=0.7,
                      help="chance an obeying word also keeps out the out letters, wide board (default 0.7)")
    fake.add_argument("--proposer-out-tight", type=float, default=0.6, help="the same, tight board (default 0.6)")
    fake.add_argument("--proposer-nonword-wide", type=float, default=0.03,
                      help="chance a fake Proposer word is made up, wide board (default 0.03)")
    fake.add_argument("--proposer-nonword-tight", type=float, default=0.05,
                      help="the same, tight board (default 0.05)")
    fake.add_argument("--proposer-fit-nonword", type=float, default=0.3,
                      help="chance a made-up word fits the notes (default 0.3)")
    args = ap.parse_args(argv)
    if args.k < 1 or args.limit < 0 or args.tries < 1:
        ap.error("--k and --tries must be 1 or more, --limit 0 or more")
    if args.team in SPLIT_TEAMS:
        return split_main(ap, args)
    if args.gold_notes:
        ap.error("--gold-notes is for the split teams only")
    boards = read_boards(args.boards, args.limit)
    models = team_models(args.team)

    if args.simulate:
        world = FakeWorld()
        if args.grid:
            grid(boards, world, args.k, args.wordcheck_acc, args.seed)
            return 0
        s = simulate(boards, world, args.team, args.k, args.player_valid, args.referee_acc, args.wordcheck_acc,
                     args.seed, cache=not args.no_cache, player_format=args.player_format)
        s.pop("score")
        s.pop("failure_meaning")
        sys.stdout.buffer.write((json.dumps(s, indent=2) + "\n").encode("utf-8"))
        return 0

    formats = {"player": args.player_format, "referee": args.referee_format, "wordcheck": args.wordcheck_format}
    if args.backend == "local":
        adapters = {}
        for t in models:
            path = getattr(args, f"{t}_adapter")
            if not path:
                ap.error(f"--backend local needs --{t}-adapter (a folder, or base)")
            adapters[t] = path
        backend = LocalBackend(adapters, args.temperature, args.tries)
    elif args.backend == "endpoint":
        names = {t: getattr(args, f"{t}_model") for t in models}
        if not args.base_url or not all(names.values()):
            ap.error("--backend endpoint needs --base-url and a --<task>-model for each Model in the team")
        backend = EndpointBackend(args.base_url, names, args.api_key_env, args.temperature, args.tries,
                                  args.concurrency, send_rules=args.send_rules)
    else:
        backend = FakeBackend(FakeWorld(), args.player_valid, args.referee_acc, args.wordcheck_acc,
                              seed=args.seed, temperature=args.temperature, tries=args.tries)

    out = args.out or os.path.join(HERE, "runs", f"team-{args.team.replace('+', '-')}-{args.backend}-{args.boards}")
    os.makedirs(out, exist_ok=True)
    trace = Trace(os.path.join(out, "trace.jsonl"))
    # predictions.jsonl and moves.jsonl get one line per board as it is played, so a run
    # that stops early keeps the boards it finished.
    preds = open(os.path.join(out, "predictions.jsonl"), "w", encoding="utf-8", newline="\n")
    moves = open(os.path.join(out, "moves.jsonl"), "w", encoding="utf-8", newline="\n")

    def done(r):
        preds.write(json.dumps({"id": r["id"], "output": r["move"]}, ensure_ascii=False) + "\n")
        moves.write(json.dumps({k: v for k, v in r.items() if k != "calls"}, ensure_ascii=False) + "\n")
        preds.flush()
        moves.flush()

    t0 = time.time()
    try:
        records = play_boards(boards, backend, args.k, args.team, formats, trace,
                              None if args.no_cache else {}, done)
    finally:
        trace.close()
        preds.close()
        moves.close()
    took = time.time() - t0
    import solver
    valid_words = set(solver.read_words(os.path.join(WORDS, "valid.txt")))
    summary = judge(boards, records, args.team, game.spelled_base(args.player_format)[0], valid_words)
    summary["run"] = {"backend": args.backend, "boards_file": args.boards, "k": args.k, "formats": formats,
                      "temperature": args.temperature, "tries": args.tries, "cache": not args.no_cache,
                      "seconds": round(took, 1)}
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(summary, indent=2) + "\n")
    print(f"share valid: {summary['valid']}/{summary['boards']} = {summary['share']} (95% {summary['wilson95']}); "
          f"first candidate valid {summary['first_candidate_valid']['share']}; fell back {summary['fell_back']}")
    print("calls per move:", json.dumps(summary["calls_per_move"]))
    print("failures:", json.dumps({k: v for k, v in summary["failures"].items() if v}))
    print(f"wrote {out}")
    return 0


def split_main(ap, args):
    """main() for a split team: args are main's parsed arguments."""
    if args.grid:
        ap.error("--grid is for the player teams only")
    if args.retries < 0 or args.repairs < 0 or args.max_proposer_calls < 1:
        ap.error("--retries and --repairs must be 0 or more, --max-proposer-calls 1 or more")
    formats = {"reader": args.reader_format, "proposer": args.proposer_format, "referee": args.referee_format,
               "wordcheck": args.wordcheck_format}
    wording, with_words, _ = game.proposer_format_parts(args.proposer_format)
    _, reader_wording, reader_words = game.reader_format_parts(args.reader_format)
    if not args.gold_notes and game.notes_form(reader_wording, reader_words) != game.notes_form(wording, with_words):
        ap.error(f"--reader-format {args.reader_format} writes notes --proposer-format {args.proposer_format} "
                 "does not read")
    models = [t for t in split_models(args.team) if not (args.gold_notes and t == "reader")]
    loop = {"retries": args.retries, "repairs": args.repairs, "max_proposer_calls": args.max_proposer_calls,
            "temperature": args.temperature, "repair_temperature": args.repair_temperature,
            "no_yes": args.no_yes}
    fake_options = {"referee_acc": args.referee_acc, "wordcheck_acc": args.wordcheck_acc,
                    "reader_acc": args.reader_acc, "proposer_q_wide": args.proposer_q_wide,
                    "proposer_q_tight": args.proposer_q_tight, "proposer_kappa": args.proposer_kappa,
                    "proposer_out_wide": args.proposer_out_wide, "proposer_out_tight": args.proposer_out_tight,
                    "proposer_nonword_wide": args.proposer_nonword_wide,
                    "proposer_nonword_tight": args.proposer_nonword_tight,
                    "proposer_fit_nonword": args.proposer_fit_nonword}
    boards = read_boards(args.boards, args.limit)

    if args.simulate:
        world = FakeWorld()
        s = simulate_split(boards, world, args.team, formats, args.seed, cache=not args.no_cache,
                           gold_notes=args.gold_notes, loop=loop, **fake_options)
        s.pop("score")
        s.pop("failure_meaning")
        sys.stdout.buffer.write((json.dumps(s, indent=2) + "\n").encode("utf-8"))
        return 0

    if args.backend == "local":
        adapters = {}
        for t in models:
            path = getattr(args, f"{t}_adapter")
            if not path:
                ap.error(f"--backend local needs --{t}-adapter (a folder, or base)")
            adapters[t] = path
        backend = LocalBackend(adapters, args.temperature, args.tries)
    elif args.backend == "endpoint":
        names = {t: getattr(args, f"{t}_model") for t in models}
        if not args.base_url or not all(names.values()):
            ap.error("--backend endpoint needs --base-url and a --<task>-model for each Model in the team")
        backend = EndpointBackend(args.base_url, names, args.api_key_env, args.temperature, args.tries,
                                  args.concurrency, send_rules=args.send_rules)
    else:
        backend = FakeBackend(FakeWorld(), seed=args.seed, temperature=args.temperature, tries=args.tries,
                              **fake_options)

    name = f"team-{args.team.replace('+', '-')}-{args.backend}-{args.boards}" + ("-gold" if args.gold_notes else "")
    out = args.out or os.path.join(HERE, "runs", name)
    os.makedirs(out, exist_ok=True)
    trace = Trace(os.path.join(out, "trace.jsonl"))
    preds = open(os.path.join(out, "predictions.jsonl"), "w", encoding="utf-8", newline="\n")
    moves = open(os.path.join(out, "moves.jsonl"), "w", encoding="utf-8", newline="\n")

    def done(r):
        preds.write(json.dumps({"id": r["id"], "output": r["move"]}, ensure_ascii=False) + "\n")
        moves.write(json.dumps({k: v for k, v in r.items() if k != "calls"}, ensure_ascii=False) + "\n")
        preds.flush()
        moves.flush()

    t0 = time.time()
    try:
        records = play_split_boards(boards, backend, args.team, formats, trace, None if args.no_cache else {}, done,
                                    gold_notes=args.gold_notes, **loop)
    finally:
        trace.close()
        preds.close()
        moves.close()
    took = time.time() - t0
    import solver
    valid_words = set(solver.read_words(os.path.join(WORDS, "valid.txt")))
    pool_words = set(solver.read_words(os.path.join(WORDS, "pool.txt")))
    summary = judge_split(boards, records, args.team, valid_words, pool_words, formats=formats,
                          gold_notes=args.gold_notes)
    summary["run"] = {"backend": args.backend, "boards_file": args.boards, "formats": formats, **loop,
                      "cache": not args.no_cache, "seconds": round(took, 1)}
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(summary, indent=2) + "\n")
    if args.gold_notes:
        print("TEST MODE: gold notes from code; not a team result")
    print(f"share valid: {summary['valid']}/{summary['boards']} = {summary['share']} (95% {summary['wilson95']}); "
          f"recall {summary['recall']['share']}; first word valid {summary['first_word_valid']['share']}; "
          f"fell back {summary['fell_back']}")
    print("calls per move:", json.dumps(summary["calls_per_move"]))
    print("failures:", json.dumps({k: v for k, v in summary["failures"].items() if v}))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
