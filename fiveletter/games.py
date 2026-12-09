"""Whole games under the standard rules: a team of Models plays from the empty board, six guesses.

    python -I fiveletter/games.py --simulate --team reader+proposer+referee --secrets valid
    python -I fiveletter/games.py --yardstick --secrets hidden
    python fiveletter/games.py --backend local --team reader+proposer+referee --secrets valid \\
        --reader-adapter fiveletter/runs/reader-pairs-notes-10000/adapter \\
        --proposer-adapter fiveletter/runs/proposer-notes-list-random-spelled-11000/adapter \\
        --referee-adapter fiveletter/runs/referee-spaced-8000/adapter
    python fiveletter/games.py --backend local --team proposer+referee --secrets valid --limit 100 \\
        --proposer-adapter fiveletter/runs/proposer-notes-list-random-spelled-11000/adapter \\
        --referee-adapter fiveletter/runs/referee-spaced-8000/adapter
    python fiveletter/games.py --backend local --team player+referee \\
        --player-adapter fiveletter/runs/player-pairs-5000/adapter \\
        --referee-adapter fiveletter/runs/referee-spaced-8000/adapter

The rules of this mode are the standard five-letter game rules:
  - The secret is a common word (words/pool.txt). The player has six guesses.
  - A guess must be a word of the game's list (words/valid.txt). The game
    itself refuses any other string, and a refused string does not use a
    guess.
  - A guess does not have to fit the earlier marks. Fitting them is good
    play, not a rule.
  - Each accepted guess gets its five marks. The player wins when a guess
    equals the secret within six guesses.
  - The measure is games won within six guesses, with the count of guesses,
    over whole games from the empty board.
The old "valid move" mode (team.py, score.py) is unchanged beside it.

The Game object holds the secret and the word list. It has four doors for
the team: accepts(word) says whether the game takes a word (a refusal uses
no guess), guess(word) plays it and gives its marks as five digits,
history() gives the board, and over says the game has ended.

The core rule of the loop, for this mode:

While a team plays a game, code may pass text between Models, join the notes
with the tried words, write a spelled word without its spaces, split a list,
compare two strings, count, keep Model answers by input, ask the game whether
it accepts a word, and submit a guess to the game to get its marks. Code may
not work out a mark for a candidate, read a word list, filter or rank words
by their letters, or edit a Model's answer. The Game object is the only thing
that knows the secret and the word list. Scoring, after the game, uses the
real rules.

Gold-notes test mode (--team proposer+referee) breaks the rule on purpose in
one place: code writes the notes. Its result is never a team result.

The teams:
  player                   the player reads the board and writes one word;
                           the first word the game accepts is played
  player+referee           the referee checks each accepted word against
                           every guess on the board; the first that passes
                           is played
  proposer+referee         gold-notes test mode: code writes the notes, the
                           Proposer lists words, the referee checks them
  reader+proposer+referee  the Reader writes the notes, the Proposer lists
                           words, the referee checks them

One turn of a split team: the Reader writes the notes for the board (once per
board, kept by input). The Proposer is asked with "tried -", greedily, then
again, sampled with seeds 1, 2, ..., with the words tried this turn (the last
--tried-show of them), up to --proposer-calls calls. Each word it lists, in
order: a word already on the board or already tried this turn is skipped; the
game is asked whether it accepts the word; an accepted word is put to the
referee once per guess on the board, newest first, and its answer is compared
with the board's marks as text. The first word that passes is played. If none
passes, the first word the game accepted is played. If the game accepted no
word at all, the turn is stuck and the game ends, lost.

The player teams work the same way, one word per player call, up to
--player-calls calls a turn. There is no word check and no repair step in
this mode: the game answers "is this a word" itself.

Writes into --out (default fiveletter/runs/games-<team>-<backend>-<secrets>,
with -gold for the gold-notes test mode):
  games.jsonl   one line per game, written as each game ends: the turns, the
                offers, the words played and their marks, and what went wrong
  trace.jsonl   one line per Model call, with its game and turn
  summary.json  games won within six guesses and what the team did
--simulate plays with fake Models and prints the summary; nothing is written.
--yardstick prints how code players do on the same secrets, as a yardstick.
No results measured yet.
"""

import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # python -I leaves the script's folder off sys.path

import game  # noqa: E402
import score as scoring  # noqa: E402
import solver  # noqa: E402
import team  # noqa: E402
from make_rows import Lexicon  # noqa: E402

_MARKS = game.clue  # the Game's own copy of the marking rule, taken at import
MAX_GUESSES = 6
WORDS = os.path.join(HERE, "words")
SECRET_FILES = {"valid": "answers_v.txt", "hidden": "answers_b.txt", "train": "answers_a.txt"}
STD_TEAMS = ("player", "player+referee", "proposer+referee", "reader+proposer+referee")
GOLD_TEAM = "proposer+referee"  # the gold-notes test mode
STD_FORMATS = {"player": "pairs", "reader": "pairs-notes",
               "proposer": "notes-list-random-spelled", "referee": "spaced"}
PLAYER_FORMATS = game.FORMATS + game.PLAYER_SPELLED_FORMATS
PROPOSER_LIST_FORMATS = tuple(f for f in game.PROPOSER_FORMATS + game.PROPOSER_SPELLED_FORMATS if "-list-" in f)
PROPOSER_MIXES = ("games", "games+drill-strict", "games+drill-full", "split-rows", "other")
TIGHT = 5  # a board is tight when at most this many common words fit it
SOLVED = "22222"
HOWS = ("passed", "accepted", "first_accepted")
MODE = ("standard rules: six guesses; the game refuses a word not in its list without using a guess; "
        "a guess need not fit the marks")


def mode_text(max_guesses=MAX_GUESSES):
    """The summary's mode line: MODE for six guesses; another count is said plainly, as not the standard six."""
    if max_guesses == MAX_GUESSES:
        return MODE
    word = "guess" if max_guesses == 1 else "guesses"
    return (f"standard rules but {max_guesses} {word}, not the standard six; the game refuses a word not in its "
            "list without using a guess; a guess need not fit the marks")

# Why a game was lost: exactly one per lost game, the first that holds, in this order.
FAILURES = {
    "stuck": "a turn had no word the game accepts, so the game ended",
    "referee_rejected_secret": "the secret was offered and accepted, and the referee failed it",
    "secret_listed_late": "the secret was listed in a turn, but a word before it was played",
    "notes_wrong": "the secret was never listed, and the Reader's notes were wrong on some turn",
    "unfit_guesses": "the secret was never listed, and at least one played word did not fit the board",
    "never_listed_tight": ("every played word fit, the secret was never listed, and on some turn at most "
                           f"{TIGHT} common words fit"),
    "never_listed_wide": ("every played word fit and the secret was never listed; more than "
                          f"{TIGHT} common words fit on every turn"),
}
YARDSTICK_LABEL = "code players, not Models: computed by code from the word lists, as a yardstick"
DRILL_FULL_CAVEAT = ("The Proposer was trained on drill-full rows, which hold every validation and hidden secret "
                     "as the answer to a pinned board. This is not a held-out result.")
TRAIN_SECRETS_CAVEAT = ("The train secrets are the secrets of the Proposer's training games. "
                        "This is not a held-out result.")


# The game.

class Game:
    """One game under the standard rules. The only thing that knows the secret and the word list.

    accepts(word): True when word is in the list; each False counts one
    refusal and uses no guess. guess(word): plays an accepted word and gives
    its marks as five digits ("12002"). history(): copies of [word, marks],
    oldest first. over: won, or every guess used.
    """

    def __init__(self, secret, words, max_guesses=MAX_GUESSES):
        words = frozenset(words)
        if not isinstance(secret, str) or secret not in words:
            raise ValueError("the secret must be a word of the list")
        if isinstance(max_guesses, bool) or not isinstance(max_guesses, int) or max_guesses < 1:
            raise ValueError("max_guesses must be 1 or more")
        self.__words = words
        self.__secret = secret
        self.__history = []
        self.__refused = 0
        self.max_guesses = max_guesses

    def accepts(self, word):
        """Whether the game takes this word as a guess. A refusal uses no guess."""
        ok = isinstance(word, str) and word in self.__words
        if not ok:
            self.__refused += 1
        return ok

    def guess(self, word):
        """Play a word the game accepts; its five marks as digits. ValueError when over or not in the list."""
        if self.over:
            raise ValueError("the game is over")
        if not (isinstance(word, str) and word in self.__words):
            raise ValueError("not a word of the list; ask accepts() first")
        marks = "".join(map(str, _MARKS(word, self.__secret)))
        self.__history.append([word, marks])
        return marks

    def history(self):
        """The board: a new list of new [word, marks] lists, oldest first."""
        return [list(x) for x in self.__history]

    @property
    def guesses_used(self):
        return len(self.__history)

    @property
    def won(self):
        return bool(self.__history) and self.__history[-1][1] == SOLVED

    @property
    def over(self):
        return self.won or len(self.__history) >= self.max_guesses

    @property
    def refused(self):
        return self.__refused

    def __repr__(self):
        return f"Game({self.guesses_used} of {self.max_guesses} guesses)"


# One whole game.

def play_game(host, backends, team_name, formats=None, trace=None, cache=None,
              proposer_calls=6, player_calls=8, temperature=1.0, tried_show=16):
    """One whole game, played through the game's four doors; returns {"turns", "stuck"}.

    host: a Game (or anything with accepts, guess, history and over).
    backends: one team.Backend for every task, or {task: Backend}. formats:
    merged over STD_FORMATS. cache: a dict to keep greedy answers by input, or
    None. Every step is string work on Model answers and the game's answers.
    """
    if team_name not in STD_TEAMS:
        raise ValueError(f"unknown team {team_name!r}; use one of {STD_TEAMS}")
    if proposer_calls < 1 or player_calls < 1 or tried_show < 1:
        raise ValueError("proposer_calls, player_calls and tried_show must be 1 or more")
    models = team_name.split("+")
    gold = team_name == GOLD_TEAM
    split = "proposer" in models
    with_referee = "referee" in models
    formats = {**STD_FORMATS, **(formats or {})}
    if split:
        if formats["proposer"] not in PROPOSER_LIST_FORMATS:
            raise ValueError(f"the proposer format must be a list format, one of {PROPOSER_LIST_FORMATS}")
        wording, with_words, _ = game.proposer_format_parts(formats["proposer"])
        spelled = game.spelled_base(formats["proposer"])[1]
        if not gold:
            board_fmt, reader_wording, reader_words = game.reader_format_parts(formats["reader"])
            if game.notes_form(reader_wording, reader_words) != game.notes_form(wording, with_words):
                raise ValueError(f"the reader format {formats['reader']} writes notes the proposer format "
                                 f"{formats['proposer']} does not read")
    else:
        if formats["player"] not in PLAYER_FORMATS:
            raise ValueError(f"unknown player format {formats['player']!r}; use one of {PLAYER_FORMATS}")
        board_fmt, spelled = game.spelled_base(formats["player"])
    if not isinstance(backends, dict):
        backends = {t: backends for t in models}
    if trace is None:
        trace = team.Trace()
    for t in models:
        backends[t].trace = trace

    def ask(task, text, temp=0.0, seed=None):
        """(answer, kept): greedy answers are kept by input when there is a cache."""
        fmt = formats[task]
        key = (task, fmt, text)
        keep = cache is not None and temp == 0 and seed is None
        if keep and key in cache:
            trace.call(task, fmt, text, cache[key], seconds=0.0, tokens_in=0, tokens_out=0, cached=True)
            return cache[key], True
        answer = backends[task].calls(task, fmt, text, temp, [seed])[0]
        if keep:
            cache[key] = answer
        return answer, False

    def referee(board, word, offer):
        """Ask the referee once per guess on the board, newest first; stop at the first answer that differs."""
        for g in range(len(board), 0, -1):
            guess, marks = board[g - 1]
            said, _ = ask("referee", game.render_referee(guess, word, formats["referee"]))
            offer["referee"].append({"guess": g, "said": said})
            if said != marks:
                offer["why"] = f"guess {g}: the referee gave {said}, the board shows {marks}"
                return False
        return True

    def offer_word(turn, word, n):
        """Offer a word to the game; the offer's record, its accepted field set."""
        offer = {"word": word, "call": n, "accepted": False, "referee": [], "passed": None, "why": None}
        turn["offers"].append(offer)
        if host.accepts(word):
            offer["accepted"] = True
        else:
            offer["why"] = "the game refused it"
        return offer

    def split_turn(board, on_board, turn):
        if gold:
            notes = game.notes(board, wording, with_words)  # test mode only: code writes the notes
        else:
            notes, _ = ask("reader", game.render(board, board_fmt))
        turn["notes"], turn["notes_source"] = notes, ("gold" if gold else "reader")
        tried, first_ok = [], None
        for n in range(1, proposer_calls + 1):
            text = game.render_proposer(notes, tried[-tried_show:])
            temp, seed = (0.0, None) if n == 1 else (temperature, n - 1)
            raw, kept = ask("proposer", text, temp, seed)
            words = game.split_words(game.unspell(raw) if spelled else raw)
            turn["calls"].append({"n": n, "task": "proposer", "input": text, "raw": raw, "words": words,
                                  "temperature": temp, "seed": seed, "cached": kept})
            for w in words:
                if w in tried or w in on_board:
                    continue
                offer = offer_word(turn, w, n)
                if not offer["accepted"]:
                    tried.append(w)
                    continue
                if first_ok is None:
                    first_ok = w
                offer["passed"] = referee(board, w, offer)
                if offer["passed"]:
                    return w, "passed"
                tried.append(w)
        if first_ok is not None:
            return first_ok, "first_accepted"
        return None, "stuck"

    def player_turn(board, on_board, turn):
        text = game.render(board, board_fmt)
        offered, first_ok = [], None
        for n in range(1, player_calls + 1):
            temp, seed = (0.0, None) if n == 1 else (temperature, n - 1)
            raw, kept = ask("player", text, temp, seed)
            plain = game.unspell(raw) if spelled else raw
            word = plain if isinstance(plain, str) and team.WORD.fullmatch(plain) else None
            turn["calls"].append({"n": n, "task": "player", "input": text, "raw": raw,
                                  "words": [] if word is None else [word],
                                  "temperature": temp, "seed": seed, "cached": kept})
            if word is None or word in offered or word in on_board:
                continue
            offered.append(word)
            offer = offer_word(turn, word, n)
            if not offer["accepted"]:
                continue
            if not with_referee:
                return word, "accepted"
            if first_ok is None:
                first_ok = word
            offer["passed"] = referee(board, word, offer)
            if offer["passed"]:
                return word, "passed"
        if first_ok is not None:
            return first_ok, "first_accepted"
        return None, "stuck"

    turns = []
    stuck = False
    n_turn = 0
    while not host.over:
        n_turn += 1
        trace.context["turn"] = n_turn
        board = host.history()
        on_board = [g for g, _ in board]
        turn = {"turn": n_turn, "notes": None, "notes_source": None, "calls": [], "offers": [],
                "played": None, "how": None, "marks": None}
        turns.append(turn)
        played, how = (split_turn if split else player_turn)(board, on_board, turn)
        turn["how"] = how
        if played is None:
            stuck = True  # no word the game accepts: the team cannot go on
            break
        turn["played"] = played
        turn["marks"] = host.guess(played)
    trace.context["turn"] = None
    return {"turns": turns, "stuck": stuck}


# The harness: one Game per secret.

def secrets_for(which, limit=0, words_dir=WORDS):
    """The secrets of answers_v/b/a.txt, shuffled with random.Random(f"secrets:{which}"); the first limit (0: all)."""
    if which not in SECRET_FILES:
        raise ValueError(f"unknown secrets {which!r}; use one of {tuple(SECRET_FILES)}")
    words = solver.read_words(os.path.join(words_dir, SECRET_FILES[which]))
    random.Random(f"secrets:{which}").shuffle(words)
    return words[:limit] if limit else words


def read_valid(words_dir=WORDS):
    """The game's word list, words/valid.txt, as a frozenset."""
    return frozenset(solver.read_words(os.path.join(words_dir, "valid.txt")))


def play_games(secrets, words, backends, team_name, formats=None, trace=None, cache=None, done=None,
               max_guesses=MAX_GUESSES, lex=None, **loop):
    """One Game per secret, ids g0001, g0002, ... in order.

    Each record gets id, secret, end, won, guesses_used, guesses, refused,
    stuck, turns, calls (its trace lines) and seconds (wall clock). With lex
    (a Lex), score_game adds what the real rules say before done(record) is
    called. loop: options for play_game.
    """
    words = frozenset(words)
    trace = trace or team.Trace()
    records = []
    for i, secret in enumerate(secrets, 1):
        gid = f"g{i:04d}"
        trace.context = {"game": gid, "turn": None}
        trace.move = []
        t0 = time.monotonic()
        host = Game(secret, words, max_guesses)
        played = play_game(host, backends, team_name, formats, trace, cache, **loop)
        end = "won" if host.won else ("stuck" if played["stuck"] else "lost")
        record = {"id": gid, "secret": secret, "end": end, "won": host.won, "guesses_used": host.guesses_used,
                  "guesses": host.history(), "refused": host.refused, "stuck": played["stuck"],
                  "turns": played["turns"], "calls": trace.move,
                  "seconds": round(time.monotonic() - t0, 4)}
        if lex is not None:
            score_game(record, secret, lex, team_name, formats)
        records.append(record)
        if done:
            done(record)
    return records


# Scoring afterwards, with the real rules.

class Lex:
    """The lists the scoring reads, loaded once: Lexicons over pool.txt and valid.txt."""

    def __init__(self, words_dir=WORDS):
        self.pool = Lexicon(solver.read_words(os.path.join(words_dir, "pool.txt")))
        self.valid = Lexicon(solver.read_words(os.path.join(words_dir, "valid.txt")))


def _ints(board):
    return [(g, tuple(int(m) for m in ms)) for g, ms in board]


def _count_lines(lines, models):
    """(calls, kept) by Model: the trace lines sent to a Model, and those answered from the cache."""
    calls = {t: 0 for t in models}
    kept = {t: 0 for t in models}
    for x in lines:
        counts = kept if x["cached"] else calls
        counts[x["task"]] = counts.get(x["task"], 0) + 1
    return calls, kept


def score_game(record, secret, lex, team_name, formats=None):
    """Add what the real rules say about a played game to its record, in place; returns the record.

    Per turn: board (the guesses before it, in pairs), fit, fit_pool,
    fit_valid, secret_listed, notes_exact, calls_by_model, kept_by_model.
    Per game: failure, calls_by_model, kept_by_model, tokens, model_seconds.
    """
    formats = {**STD_FORMATS, **(formats or {})}
    models = team_name.split("+")
    has_reader = "reader" in models
    if has_reader:
        _, reader_wording, reader_words = game.reader_format_parts(formats["reader"])
    lines = record.get("calls") or []
    board = []
    for turn in record["turns"]:
        h = _ints(board)
        played = turn["played"]
        turn["board"] = game.render(h, "pairs")
        turn["fit"] = None if played is None else game.fits(played, h)
        turn["fit_pool"] = len(lex.pool.fitting(h))
        turn["fit_valid"] = len(lex.valid.fitting(h))
        turn["secret_listed"] = any(secret in c["words"] for c in turn["calls"])
        turn["notes_exact"] = (turn["notes"] == game.notes(h, reader_wording, reader_words)) if has_reader else None
        turn["calls_by_model"], turn["kept_by_model"] = _count_lines(
            [x for x in lines if x.get("turn") == turn["turn"]], models)
        if played is not None:
            board = board + [[played, turn["marks"]]]
    turns = record["turns"]
    if record["won"]:
        failure = None
    elif record["stuck"]:
        failure = "stuck"
    elif any(o["word"] == secret and o["accepted"] and o["passed"] is False for t in turns for o in t["offers"]):
        failure = "referee_rejected_secret"
    elif any(t["secret_listed"] for t in turns):
        failure = "secret_listed_late"
    elif has_reader and any(t["notes_exact"] is False for t in turns):
        failure = "notes_wrong"
    elif any(t["fit"] is False for t in turns):
        failure = "unfit_guesses"
    elif any(t["fit_pool"] <= TIGHT for t in turns):
        failure = "never_listed_tight"
    else:
        failure = "never_listed_wide"
    record["failure"] = failure
    record["calls_by_model"], record["kept_by_model"] = _count_lines(lines, models)
    fresh = [x for x in lines if not x["cached"]]
    if all(x["tokens_in"] is not None and x["tokens_out"] is not None for x in fresh):
        record["tokens"] = {"in": sum(x["tokens_in"] for x in fresh), "out": sum(x["tokens_out"] for x in fresh)}
    else:
        record["tokens"] = None
    record["model_seconds"] = round(sum(x["seconds"] or 0.0 for x in fresh), 4)
    return record


def _block(guesses, max_guesses):
    """games, wins, win share, Wilson interval and guesses of won games, from one count per game (None: lost)."""
    games = len(guesses)
    won = [g for g in guesses if g is not None]
    return {"games": games, "wins": len(won), "win_share": round(len(won) / games, 4) if games else None,
            "wilson95": scoring.wilson(len(won), games),
            "guesses_won": {str(k): sum(1 for g in won if g == k) for k in range(1, max_guesses + 1)},
            "mean_guesses_won": round(sum(won) / len(won), 3) if won else None}


def caveat_for(mix, secrets):
    if mix == "games+drill-full" and secrets in ("valid", "hidden"):
        return DRILL_FULL_CAVEAT
    if mix in ("games", "games+drill-strict", "games+drill-full") and secrets == "train":
        return TRAIN_SECRETS_CAVEAT
    return None


def summarize(records, team_name, max_guesses=MAX_GUESSES, secrets=None, mix=None):
    """The summary of a run of scored games (section names as in summary.json)."""
    models = team_name.split("+")
    n = len(records)
    block = _block([r["guesses_used"] if r["won"] else None for r in records], max_guesses)
    t = {"turns": 0, "played": 0, "played_fit": 0, "refused": 0, "generator_calls": 0, "no_pass_turns": 0,
         "secret_listed_turns": 0, "referee_passed_unfit": 0, "referee_failed_fit": 0}
    by_how = dict.fromkeys(HOWS, 0)
    notes = {"turns": 0, "exact": 0}
    calls = {m: 0 for m in models}
    kept = {m: 0 for m in models}
    failures = dict.fromkeys(FAILURES, 0)
    tokens = {"in": 0, "out": 0}
    tokens_known = True
    seconds = model_seconds = 0.0
    for r in records:
        if r["failure"] is not None:
            failures[r["failure"]] += 1
        for m in models:
            calls[m] += r["calls_by_model"].get(m, 0)
            kept[m] += r["kept_by_model"].get(m, 0)
        if r["tokens"] is None:
            tokens_known = False
        else:
            tokens["in"] += r["tokens"]["in"]
            tokens["out"] += r["tokens"]["out"]
        seconds += r["seconds"]
        model_seconds += r["model_seconds"]
        for turn in r["turns"]:
            h = _ints(game.parse(turn["board"]))
            t["turns"] += 1
            t["generator_calls"] += len(turn["calls"])
            t["refused"] += sum(1 for o in turn["offers"] if not o["accepted"])
            t["secret_listed_turns"] += turn["secret_listed"]
            if turn["played"] is not None:
                t["played"] += 1
                t["played_fit"] += bool(turn["fit"])
                by_how[turn["how"]] += 1
            if "referee" in models and turn["how"] in ("first_accepted", "stuck"):
                t["no_pass_turns"] += 1
            t["referee_passed_unfit"] += turn["how"] == "passed" and turn["fit"] is False
            t["referee_failed_fit"] += sum(1 for o in turn["offers"]
                                           if o["accepted"] and o["passed"] is False and game.fits(o["word"], h))
            if turn["notes_exact"] is not None:
                notes["turns"] += 1
                notes["exact"] += turn["notes_exact"]
    wins = block["wins"]
    stuck = sum(1 for r in records if r["stuck"])
    lost_after_max = n - wins - stuck
    if sum(failures.values()) != n - wins:
        raise AssertionError("every lost game needs exactly one failure")

    def per(x, m):
        return round(x / m, 3) if m else None

    return {
        "mode": mode_text(max_guesses),
        "team": team_name,
        "test_mode": team.GOLD_NOTES_TEST_MODE if team_name == GOLD_TEAM else None,
        "caveat": caveat_for(mix, secrets),
        "secrets": secrets,
        "games": n,
        "max_guesses": max_guesses,
        "wins": wins,
        "win_share": block["win_share"],
        "wilson95": block["wilson95"],
        "guesses_won": block["guesses_won"],
        "mean_guesses_won": block["mean_guesses_won"],
        "lost_after_max": lost_after_max,
        "stuck": stuck,
        "turns": {"turns": t["turns"], "played": t["played"], "played_fit": t["played_fit"],
                  "played_fit_share": round(t["played_fit"] / t["played"], 4) if t["played"] else None,
                  "played_by_how": by_how,
                  "refused_per_turn": per(t["refused"], t["turns"]),
                  "generator_calls_per_turn": per(t["generator_calls"], t["turns"]),
                  "no_pass_turns": t["no_pass_turns"], "secret_listed_turns": t["secret_listed_turns"],
                  "referee_passed_unfit": t["referee_passed_unfit"],
                  "referee_failed_fit": t["referee_failed_fit"]},
        "calls_per_game": {**{m: per(c, n) for m, c in calls.items()}, "all": per(sum(calls.values()), n)},
        "kept_per_game": {m: per(c, n) for m, c in kept.items()},
        "tokens_per_game": ({"in": per(tokens["in"], n), "out": per(tokens["out"], n)}
                            if tokens_known and n else None),
        "seconds_per_game": per(seconds, n),
        "model_seconds_per_game": per(model_seconds, n),
        "reader_notes": ({"turns": notes["turns"], "exact": notes["exact"],
                          "share": round(notes["exact"] / notes["turns"], 4) if notes["turns"] else None}
                         if "reader" in models else None),
        "failures": failures,
        "failure_meaning": FAILURES,
        "yardstick": None,
    }


# The yardstick: code players under the same rules, CPU only.

_SOLVERS = {}


def yardstick(secrets, seed=0, max_guesses=MAX_GUESSES, words_dir=WORDS):
    """How code players do on these secrets under the standard rules. Not Models: a fixed comparison.

    solver: our solver's own game, cut at max_guesses. random_fit_pool: each
    guess a random pool word that fits the board. random_fit_valid: the same
    over valid.txt without the held words.
    """
    if words_dir not in _SOLVERS:
        _SOLVERS[words_dir] = solver.load(words_dir)
    s = _SOLVERS[words_dir]
    pool = solver.read_words(os.path.join(words_dir, "pool.txt"))
    hold = solver.read_hold(os.path.join(words_dir, "hold.sha256"))
    clean = [w for w in solver.read_words(os.path.join(words_dir, "valid.txt")) if solver.digest(w) not in hold]
    out = {"label": YARDSTICK_LABEL}
    counts = []
    for secret in secrets:
        h = s.play(secret)
        counts.append(len(h) if len(h) <= max_guesses else None)
    out["solver"] = _block(counts, max_guesses)
    for name, lex in (("random_fit_pool", Lexicon(pool)), ("random_fit_valid", Lexicon(clean))):
        counts = []
        for secret in secrets:
            rng = random.Random(f"yardstick:{seed}:{name}:{secret}")
            h, won = [], None
            while len(h) < max_guesses:
                w = rng.choice(lex.fitting(h))
                h.append((w, game.clue(w, secret)))
                if w == secret:
                    won = len(h)
                    break
            counts.append(won)
        out[name] = _block(counts, max_guesses)
    return out


# Fake Models.

def simulate(secrets, world, team_name, formats=None, seed=0, cache=True, loop=None, max_guesses=MAX_GUESSES,
             lex=None, secrets_name=None, mix=None, words=None, **fake_options):
    """Play the secrets with team.FakeBackend and summarize. loop: options for play_game."""
    fake = team.FakeBackend(world, seed=seed, **fake_options)
    lex = lex or Lex()
    words = words if words is not None else world.valid
    records = play_games(secrets, words, fake, team_name, formats, cache={} if cache else None,
                         max_guesses=max_guesses, lex=lex, **(loop or {}))
    return summarize(records, team_name, max_guesses, secrets_name, mix)


# The command line.

FAKE_OPTIONS = ("player_valid", "referee_acc", "reader_acc", "proposer_q_wide", "proposer_q_tight", "proposer_kappa",
                "proposer_out_wide", "proposer_out_tight", "proposer_nonword_wide", "proposer_nonword_tight",
                "proposer_fit_nonword")


def _write(text):
    sys.stdout.flush()
    sys.stdout.buffer.write(text.encode("utf-8"))
    sys.stdout.buffer.flush()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Whole games under the standard rules, played by a team of Models.")
    ap.add_argument("--team", default="reader+proposer+referee", choices=STD_TEAMS,
                    help="who plays (default reader+proposer+referee); proposer+referee is the gold-notes test mode")
    ap.add_argument("--backend", default="local", choices=("local", "endpoint", "fake"))
    ap.add_argument("--secrets", default="valid", choices=tuple(SECRET_FILES),
                    help="which secrets: valid (answers_v), hidden (answers_b) or train (answers_a); default valid")
    ap.add_argument("--limit", type=int, default=0, help="play the first N secrets (default: all)")
    ap.add_argument("--max-guesses", type=int, default=MAX_GUESSES, help=f"guesses per game (default {MAX_GUESSES})")
    ap.add_argument("--player-format", default=STD_FORMATS["player"], choices=PLAYER_FORMATS,
                    help=f"the player's board format (default {STD_FORMATS['player']})")
    ap.add_argument("--reader-format", default=STD_FORMATS["reader"], choices=game.READER_FORMATS,
                    help=f"the Reader's format (default {STD_FORMATS['reader']})")
    ap.add_argument("--proposer-format", default=STD_FORMATS["proposer"], choices=PROPOSER_LIST_FORMATS,
                    help=f"the Proposer's list format (default {STD_FORMATS['proposer']})")
    ap.add_argument("--referee-format", default=STD_FORMATS["referee"], choices=game.TEAM_FORMATS,
                    help=f"the referee's input format (default {STD_FORMATS['referee']})")
    ap.add_argument("--proposer-calls", type=int, default=6, help="Proposer calls per turn, at most (default 6)")
    ap.add_argument("--player-calls", type=int, default=8, help="player calls per turn, at most (default 8)")
    ap.add_argument("--tried-show", type=int, default=16,
                    help="the last N words tried this turn shown to the Proposer (default 16)")
    ap.add_argument("--temperature", type=float, default=1.0, help="for the sampled calls (default 1.0)")
    ap.add_argument("--no-cache", action="store_true", help="send every greedy question, even one asked before")
    ap.add_argument("--seed", type=int, default=0, help="the fake backend's and the yardstick's seed (default 0)")
    ap.add_argument("--no-yardstick", action="store_true", help="leave the code yardstick out of the summary")
    ap.add_argument("--yardstick", action="store_true",
                    help="print only the code yardstick for the chosen secrets and exit; no Model, no files")
    ap.add_argument("--proposer-mix", choices=PROPOSER_MIXES,
                    help="which rows the Proposer was trained on, kept in the summary; sets its caveat")
    ap.add_argument("--out", help="output folder (default fiveletter/runs/games-<team>-<backend>-<secrets>)")
    loc = ap.add_argument_group("local backend")
    for t in ("player", "referee", "reader", "proposer"):
        loc.add_argument(f"--{t}-adapter", help=f"the {t}'s saved LoRA folder, or base for the plain base")
    end = ap.add_argument_group("endpoint backend")
    end.add_argument("--base-url", help="e.g. https://api.example.com/v1")
    end.add_argument("--api-key-env", default="FACET_API_KEY", help="the environment variable with the key")
    for t in ("player", "referee", "reader", "proposer"):
        end.add_argument(f"--{t}-model", help=f"the {t}'s model name; pin a version where the endpoint allows it")
    end.add_argument("--concurrency", type=int, default=8, help="calls in flight at once (default 8)")
    end.add_argument("--send-rules", action="store_true", help="send the rules text as a system message")
    fake = ap.add_argument_group("fake backend and simulation")
    fake.add_argument("--simulate", action="store_true", help="play with the fake backend; print the summary only")
    fake.add_argument("--player-valid", type=float, default=0.3, help="chance a fake player word fits (default 0.3)")
    fake.add_argument("--referee-acc", type=float, default=0.98, help="referee accuracy (default 0.98)")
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
    fake.add_argument("--proposer-nonword-tight", type=float, default=0.05, help="the same, tight board (default 0.05)")
    fake.add_argument("--proposer-fit-nonword", type=float, default=0.3,
                      help="chance a made-up word fits the notes (default 0.3)")
    args = ap.parse_args(argv)
    if args.limit < 0:
        ap.error("--limit must be 0 or more")
    if args.max_guesses < 1 or args.proposer_calls < 1 or args.player_calls < 1 or args.tried_show < 1:
        ap.error("--max-guesses, --proposer-calls, --player-calls and --tried-show must be 1 or more")
    models = args.team.split("+")
    gold = args.team == GOLD_TEAM
    formats = {"player": args.player_format, "reader": args.reader_format, "proposer": args.proposer_format,
               "referee": args.referee_format}
    formats = {t: f for t, f in formats.items() if t in models}
    if "reader" in models:
        wording, with_words, _ = game.proposer_format_parts(args.proposer_format)
        _, reader_wording, reader_words = game.reader_format_parts(args.reader_format)
        if game.notes_form(reader_wording, reader_words) != game.notes_form(wording, with_words):
            ap.error(f"--reader-format {args.reader_format} writes notes --proposer-format {args.proposer_format} "
                     "does not read")
    secrets = secrets_for(args.secrets, args.limit)

    if args.yardstick:
        y = yardstick(secrets, args.seed, args.max_guesses)
        _write(json.dumps({"secrets": args.secrets, "games": len(secrets), **y}, indent=2) + "\n")
        return 0

    loop = {"proposer_calls": args.proposer_calls, "player_calls": args.player_calls,
            "temperature": args.temperature, "tried_show": args.tried_show}
    fake_options = {k: getattr(args, k) for k in FAKE_OPTIONS}
    run = {"backend": "fake" if args.simulate else args.backend, "secrets": args.secrets, "limit": args.limit,
           "formats": formats, **loop, "cache": not args.no_cache, "max_guesses": args.max_guesses,
           "seed": args.seed, "proposer_mix": args.proposer_mix}

    if args.simulate:
        world = team.FakeWorld()
        t0 = time.monotonic()
        s = simulate(secrets, world, args.team, formats, args.seed, cache=not args.no_cache, loop=loop,
                     max_guesses=args.max_guesses, secrets_name=args.secrets, mix=args.proposer_mix,
                     **fake_options)
        if not args.no_yardstick:
            s["yardstick"] = yardstick(secrets, args.seed, args.max_guesses)
        s["run"] = {**run, "fake": fake_options, "seconds": round(time.monotonic() - t0, 1)}
        s.pop("failure_meaning")
        _write(json.dumps(s, indent=2) + "\n")
        return 0

    if args.backend == "local":
        adapters = {}
        for t in models:
            path = getattr(args, f"{t}_adapter")
            if not path:
                ap.error(f"--backend local needs --{t}-adapter (a folder, or base)")
            adapters[t] = path
        backend = team.LocalBackend(adapters, args.temperature)
    elif args.backend == "endpoint":
        names = {t: getattr(args, f"{t}_model") for t in models}
        if not args.base_url or not all(names.values()):
            ap.error("--backend endpoint needs --base-url and a --<task>-model for each Model in the team")
        backend = team.EndpointBackend(args.base_url, names, args.api_key_env, args.temperature,
                                       concurrency=args.concurrency, send_rules=args.send_rules)
    else:
        backend = team.FakeBackend(team.FakeWorld(), seed=args.seed, temperature=args.temperature, **fake_options)

    name = f"games-{args.team.replace('+', '-')}-{args.backend}-{args.secrets}" + ("-gold" if gold else "")
    out = args.out or os.path.join(HERE, "runs", name)
    os.makedirs(out, exist_ok=True)
    words = read_valid()
    lex = Lex()
    trace = team.Trace(os.path.join(out, "trace.jsonl"))
    lines = open(os.path.join(out, "games.jsonl"), "w", encoding="utf-8", newline="\n")

    def done(r):
        lines.write(json.dumps({k: v for k, v in r.items() if k != "calls"}, ensure_ascii=False) + "\n")
        lines.flush()

    t0 = time.monotonic()
    try:
        records = play_games(secrets, words, backend, args.team, formats, trace, None if args.no_cache else {},
                             done, max_guesses=args.max_guesses, lex=lex, **loop)
    finally:
        trace.close()
        lines.close()
    took = time.monotonic() - t0
    summary = summarize(records, args.team, args.max_guesses, args.secrets, args.proposer_mix)
    if not args.no_yardstick:
        summary["yardstick"] = yardstick(secrets, args.seed, args.max_guesses)
    summary["run"] = {**run, "seconds": round(took, 1)}
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    if gold:
        print("TEST MODE: gold notes from code; not a team result")
    g = summary["games"]
    line = (f"won {summary['wins']}/{g} = {summary['win_share']} (95% {summary['wilson95']}); "
            f"mean guesses {summary['mean_guesses_won']}; stuck {summary['stuck']}")
    if summary["yardstick"]:
        y = summary["yardstick"]
        line += f"; yardstick (code): solver {y['solver']['wins']}/{g}, random fit pool {y['random_fit_pool']['wins']}/{g}"
    print(line)
    print("calls per game:", json.dumps(summary["calls_per_game"]))
    print("failures:", json.dumps({k: v for k, v in summary["failures"].items() if v}))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
