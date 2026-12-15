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

With --stuck-fallback (off by default), a turn that would be stuck plays on,
as a person would, with any real word the team knows: the words its Models
wrote on earlier turns of this game, newest turn first, in the order
written, leaving out words on the board and words the game has refused. Each
is offered to the game like any other word, and the first it accepts is
played, with how "fallback". No Model and no referee is asked. If the game
accepts none, the turn is stuck as before. A fallback word usually does not
fit the board, so it buys guesses, not answers. The player alone has nothing
to fall back on: every word it wrote earlier was refused or played.

With --fallback-referee (off by default; needs --stuck-fallback and a team
with a referee), a turn where no word passed asks the referee before it plays
any word unchecked, whether that word is the turn's first accepted word or a
fallback word. The words are those the stuck fallback reads: the words the
Models wrote on earlier turns of this game, newest turn first, in the order
written (the Proposer's own order within a list). A word on the board, one
the game has refused, and one the referee has already failed are left out:
the board only grows, so a word the referee failed on an earlier turn fails
again on the same guess. Each word is offered to the game (most were never
offered: they came after a word that passed), and an accepted one is put to
the referee on this board, newest guess first, as usual. The first that
passes is played, with how "fallback_passed". The referee calls this adds are
capped per turn (FALLBACK_REFEREE_CAP, 16) and counted; a word whose check the
cap cuts short does not pass. If none passes, the turn goes on as without the
flag: the first accepted word, or the stuck fallback, which does not read the
referee's answers and so may play a word the referee failed. Each turn where it ran
records what it checked under "fallback_referee", and its offers carry
known_from_turn.

With --stuck-calls N (default 0, off), a turn of a split team where nothing
passed after the --proposer-calls calls gets up to N more Proposer calls,
sampled like the others with the seeds that follow, and stops at the first
call that yields a passed word. As on any turn, only the first call is
greedy (and only it may be answered from the cache); every later call is
sampled with a seed no other call of the turn has, so an input sent again
this turn is never sent the same way twice. With it on, every Proposer call
records new_word (it wrote a word no earlier call wrote this turn),
accepted_word (the game accepted a word it offered), passed_word (the referee
passed one), and, added by the scoring after the game, wrote_secret. The
summary's stuck_calls holds a table by call number, the evidence for how many
calls are worth making.

With --sample-seed S (default none: the sampled calls use seeds 1, 2, ... on
every turn, as before), each sampled call's seed comes from S, the game's
place in the run, the turn and the call number, by fixed arithmetic. Two runs
with the same S and settings make the same sampled calls on the same boards,
so they can be compared game by game. The seed goes to the backend as before:
the local backend seeds torch with it, the endpoint sends it as "seed", the
fake Proposer draws by it, and the fake player's generator is started again
from it at each game. compare_runs.py compares two such runs.

Writes into --out (default fiveletter/runs/games-<team>-<backend>-<secrets>,
with -gold for the gold-notes test mode):
  games.jsonl   one line per game, written as each game ends: the turns, the
                offers, the words played and their marks, and what went wrong
  trace.jsonl   one line per Model call, with its game and turn
  summary.json  games won within six guesses and what the team did
  run.json      the run's settings, written before the first game: the team,
                backend, secrets and their order, formats, adapters (path and
                a digest of their files), the loop options (--stuck-fallback
                among them, so a run never resumes across it; the three
                flags above only when on), and digests of the
                code and the word lists (of train_local.py and export.py,
                only the part play reaches: the prompt, shapes, decoding)
A run that stops (a restart, a power cut) is started again with the same
command: when run.json matches, the games already in games.jsonl are kept and
only the other secrets are played. A torn last line, or a game whose trace
lines did not all reach the disk, is dropped and played again. When run.json
is missing or differs, or with --no-resume, the run starts fresh and the
earlier files are moved into old-<time>/. Each game draws from its own
generator and the greedy cache is rebuilt from trace.jsonl, so a run started
again gives the same games as one that never stopped. A finished run started
again plays nothing and writes its summary again with its own timings.
--simulate plays with fake Models and prints the summary; nothing is written.
--yardstick prints how code players do on the same secrets, as a yardstick.
No results measured yet.
"""

import argparse
import ast
import hashlib
import json
import os
import random
import shutil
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
PROPOSER_MIXES = ("games", "games+drill-strict", "games+drill-full", "games+recover", "split-rows", "other")
TIGHT = 5  # a board is tight when at most this many common words fit it
SOLVED = "22222"
FALLBACK = "fallback"  # how a word is played on a stuck turn with --stuck-fallback
# How an earlier word the referee passed is played, with --fallback-referee. play_game writes the same text as
# a literal: the names the playing code may use are pinned by test_games.py.
FALLBACK_PASSED = "fallback_passed"
HOWS = ("passed", "accepted", "first_accepted", FALLBACK, FALLBACK_PASSED)  # the last two only with their flags
FALLBACK_REFEREE_CAP = 16  # referee calls --fallback-referee may add in one turn
SEED_MOD = 2147483647  # sampling seeds from --sample-seed are 1 to SEED_MOD (play_game writes the number itself)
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
# With --stuck-fallback, a lost game that played a word on a stuck turn says so. These come before FAILURES.
FALLBACK_FAILURES = {
    "stuck_after_fallback": ("a turn had no word the game accepts, so the team played a word its Models wrote on "
                             "an earlier turn; later a turn had none left that the game accepts, so the game ended"),
    "lost_after_fallback": ("a turn had no word the game accepts, so the team played a word its Models wrote on "
                            "an earlier turn, and every guess was used"),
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
              proposer_calls=6, player_calls=8, temperature=1.0, tried_show=16, stuck_fallback=False,
              fallback_referee=False, stuck_calls=0, sample_seed=None, position=None,
              fallback_referee_cap=FALLBACK_REFEREE_CAP):
    """One whole game, played through the game's four doors; returns {"turns", "stuck"}.

    host: a Game (or anything with accepts, guess, history and over).
    backends: one team.Backend for every task, or {task: Backend}. formats:
    merged over STD_FORMATS. cache: a dict to keep greedy answers by input, or
    None. stuck_fallback: on a stuck turn, play a word the team's Models wrote
    on an earlier turn of this game (see fallback below). fallback_referee
    (needs stuck_fallback and a referee): before a word is played unchecked,
    put the earlier words to the referee (see checked_fallback below), at most
    fallback_referee_cap referee calls a turn. stuck_calls: up to this many
    more Proposer calls on a turn where nothing passed. sample_seed: the
    sampled calls' seeds come from it, position (the game's place in the run,
    from 1), the turn and the call number. Every step is string work on Model
    answers and the game's answers.
    """
    if team_name not in STD_TEAMS:
        raise ValueError(f"unknown team {team_name!r}; use one of {STD_TEAMS}")
    if proposer_calls < 1 or player_calls < 1 or tried_show < 1:
        raise ValueError("proposer_calls, player_calls and tried_show must be 1 or more")
    models = team_name.split("+")
    gold = team_name == GOLD_TEAM
    split = "proposer" in models
    with_referee = "referee" in models
    if fallback_referee and not (stuck_fallback and with_referee and fallback_referee_cap >= 1):
        raise ValueError("fallback_referee needs stuck_fallback, a team with a referee and a cap of 1 or more")
    if stuck_calls < 0 or (stuck_calls and not split):
        raise ValueError("stuck_calls must be 0 or more, and more than 0 only for a team with a Proposer")
    if sample_seed is not None and position is None:
        raise ValueError("sample_seed needs the game's position in the run")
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

    def sampled_seed(n, t):
        """The seed of sampled call n on turn t: n - 1, as always; with sample_seed, mixed from it by fixed arithmetic.

        sample_seed, position, t and n are folded in one after another, each
        times 1000003 modulo 2147483647 (SEED_MOD), then 1 is added: a seed
        from 1 to SEED_MOD that the same four numbers always give, and calls
        of one turn never share.
        """
        if sample_seed is None:
            return n - 1
        x = sample_seed % 2147483647
        for v in (position, t, n):
            x = (x * 1000003 + v) % 2147483647
        return x + 1

    def draw(n, t):
        """(temperature, seed) of call n on turn t: the first greedy, the others sampled."""
        if n == 1:
            return 0.0, None
        return temperature, sampled_seed(n, t)

    def referee(board, word, offer, budget=None):
        """Ask the referee once per guess on the board, newest first; stop at the first answer that differs.

        budget: at most this many questions; a check it cuts short gives None, not a pass.
        """
        for g in range(len(board), 0, -1):
            if budget is not None and len(offer["referee"]) >= budget:
                offer["why"] = f"the referee call cap was reached before guess {g}"
                return None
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
        written = []  # with stuck_calls: the words this turn's calls wrote so far
        # Only call 1 is greedy (and may be kept in the cache); every later call, the stuck calls among them, is
        # sampled with a seed no other call of the turn has (see draw), so no question goes out twice the same way.
        for n in range(1, proposer_calls + stuck_calls + 1):  # the stuck calls come only when nothing passed
            text = game.render_proposer(notes, tried[-tried_show:])
            temp, seed = draw(n, turn["turn"])
            raw, kept = ask("proposer", text, temp, seed)
            words = game.split_words(game.unspell(raw) if spelled else raw)
            rec = {"n": n, "task": "proposer", "input": text, "raw": raw, "words": words,
                   "temperature": temp, "seed": seed, "cached": kept}
            turn["calls"].append(rec)
            at = len(turn["offers"])
            found = None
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
                    found = w
                    break
                tried.append(w)
            if stuck_calls:  # what this call brought; the scoring adds wrote_secret after the game
                rec["new_word"] = len([w for w in words if w not in written]) > 0
                rec["accepted_word"] = len([o for o in turn["offers"][at:] if o["accepted"]]) > 0
                rec["passed_word"] = found is not None
                written += words
            if found is not None:
                return found, "passed"
        if first_ok is not None:
            return first_ok, "first_accepted"
        return None, "stuck"

    def player_turn(board, on_board, turn):
        text = game.render(board, board_fmt)
        offered, first_ok = [], None
        for n in range(1, player_calls + 1):
            temp, seed = draw(n, turn["turn"])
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

    def fallback(on_board, turn):
        """A stuck turn, with stuck_fallback: the first earlier word the game accepts, or None.

        The words the team's Models wrote on the earlier turns of this game
        (each call's words, then the turn's offers), newest turn first, in the
        order written. A word on the board, or one the game has refused in
        this game, is not offered again. Each word is offered to the game like
        any other and recorded as an offer of this turn, with the turn it came
        from. No Model is asked and the referee is not asked.
        """
        refused = [o["word"] for t in turns for o in t["offers"] if not o["accepted"]]
        offered = []
        for k in range(len(turns) - 2, -1, -1):
            earlier = turns[k]
            for w in [w for c in earlier["calls"] for w in c["words"]] + [o["word"] for o in earlier["offers"]]:
                if w in offered or w in on_board or w in refused:
                    continue
                offered.append(w)
                offer = offer_word(turn, w, None)
                offer["from_turn"] = earlier["turn"]
                if offer["accepted"]:
                    return w
                refused.append(w)
        return None

    def checked_fallback(board, on_board, turn):
        """With fallback_referee, on a turn where no word passed: an earlier word the referee passes now, or None.

        The words are those fallback reads (each earlier turn's calls' words,
        then its offers; newest turn first, in the order written), less the
        words on the board, those the game refused and those the referee
        failed in this game: the board only grows, so a failed word fails
        again on the same guess. Each is offered to the game and recorded as
        an offer of this turn with known_from_turn; an accepted one goes to
        the referee on this board, newest guess first. At most
        fallback_referee_cap referee calls in all; a check the cap cuts short
        does not pass. turn["fallback_referee"] records the words put to the
        referee, its calls, the cap, whether the cap was reached, and the
        word that passed. No list is read: the words are the Models' own, and
        the game alone says which are words.
        """
        known = {"words": [], "referee_calls": 0, "cap": fallback_referee_cap, "cap_reached": False, "passed": None}
        turn["fallback_referee"] = known
        left_out = [o["word"] for t in turns for o in t["offers"] if not o["accepted"] or o["passed"] is False]
        seen = []
        for k in range(len(turns) - 2, -1, -1):
            earlier = turns[k]
            for w in [w for c in earlier["calls"] for w in c["words"]] + [o["word"] for o in earlier["offers"]]:
                if w in seen or w in on_board or w in left_out:
                    continue
                seen.append(w)
                if known["referee_calls"] >= fallback_referee_cap:
                    known["cap_reached"] = True
                    return None
                offer = offer_word(turn, w, None)
                offer["known_from_turn"] = earlier["turn"]
                if not offer["accepted"]:
                    continue
                offer["passed"] = referee(board, w, offer, fallback_referee_cap - known["referee_calls"])
                known["referee_calls"] += len(offer["referee"])
                known["words"].append(w)
                if offer["passed"] is None:
                    known["cap_reached"] = True
                if offer["passed"]:
                    known["passed"] = w
                    return w
        return None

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
        if fallback_referee and (how == "first_accepted" or how == "stuck"):
            known = checked_fallback(board, on_board, turn)
            if known is not None:
                played, how = known, "fallback_passed"  # FALLBACK_PASSED: an earlier word the referee passed now
        if played is None and stuck_fallback:
            played = fallback(on_board, turn)
            if played is not None:
                how = FALLBACK  # a word from an earlier turn, to stay in the game; it need not fit the board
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


def fresh_draws(backends, gid, sample_seed=None):
    """Start each game's draws afresh: a fake backend's shared generator is reseeded from its seed and the game id.

    The fake player draws from one generator for the whole backend, so
    without this a game would depend on how many draws the games before it
    made, and a run started again part way would play different games. The
    other fake Models, the local backend (torch is seeded on every sampled
    call) and the endpoint keep no draws between calls. With sample_seed
    (--sample-seed), it goes into the reseed too, so the fake player's draws
    follow it as the fake Proposer's do through each call's seed.
    """
    for b in (backends.values() if isinstance(backends, dict) else (backends,)):
        if isinstance(b, team.FakeBackend):
            b.rng = random.Random(f"{b.seed}:{gid}" if sample_seed is None else f"{b.seed}:{sample_seed}:{gid}")


def play_games(secrets, words, backends, team_name, formats=None, trace=None, cache=None, done=None,
               max_guesses=MAX_GUESSES, lex=None, first=1, **loop):
    """One Game per secret, ids g0001, g0002, ... in order (from g{first}, for a run started again).

    Each record gets id, secret, end, won, guesses_used, guesses, refused,
    stuck, turns, calls (its trace lines) and seconds (wall clock). With lex
    (a Lex), score_game adds what the real rules say before done(record) is
    called. loop: options for play_game; each game is given its place in
    the run (i, from first) as position.
    """
    words = frozenset(words)
    trace = trace or team.Trace()
    records = []
    for i, secret in enumerate(secrets, first):
        gid = f"g{i:04d}"
        if loop.get("sample_seed") is None:
            fresh_draws(backends, gid)
        else:
            fresh_draws(backends, gid, loop["sample_seed"])
        trace.context = {"game": gid, "turn": None}
        trace.move = []
        t0 = time.monotonic()
        host = Game(secret, words, max_guesses)
        played = play_game(host, backends, team_name, formats, trace, cache, position=i, **loop)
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
    Per Proposer call of a run with --stuck-calls (one that carries
    new_word): wrote_secret, for scoring only. Per game: failure
    (FALLBACK_FAILURES first, then FAILURES), calls_by_model, kept_by_model,
    tokens, model_seconds.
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
        for c in turn["calls"]:
            if "new_word" in c:  # recorded with --stuck-calls; worked out here, after the game, never while playing
                c["wrote_secret"] = secret in c["words"]
        turn["notes_exact"] = (turn["notes"] == game.notes(h, reader_wording, reader_words)) if has_reader else None
        turn["calls_by_model"], turn["kept_by_model"] = _count_lines(
            [x for x in lines if x.get("turn") == turn["turn"]], models)
        if played is not None:
            board = board + [[played, turn["marks"]]]
    turns = record["turns"]
    if record["won"]:
        failure = None
    elif any(t["how"] == FALLBACK for t in turns):
        failure = "stuck_after_fallback" if record["stuck"] else "lost_after_fallback"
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
    if mix in ("games", "games+drill-strict", "games+drill-full", "games+recover") and secrets == "train":
        return TRAIN_SECRETS_CAVEAT
    return None


def calls_by_number(records, last):
    """The Proposer's calls by their number on the turn, "1" to str(last) (and any later number seen).

    For each number: calls, the calls made with that number; new_word, those
    that wrote a word no earlier call of the turn wrote; accepted_word, those
    that offered a word the game accepted; passed_word, those that offered a
    word the referee passed; wrote_secret, those that wrote the secret; and
    the share of calls for each. A word written before is not offered again,
    so accepted_word and passed_word count what the call brought new. Worked
    out from each turn's calls and offers after the games, so it reads the
    games of any run, with --stuck-calls or without.
    """
    keys = ("new_word", "accepted_word", "passed_word", "wrote_secret")

    def row():
        return {"calls": 0, **dict.fromkeys(keys, 0)}

    rows = {str(k): row() for k in range(1, last + 1)}
    for r in records:
        for turn in r["turns"]:
            written = []
            for c in turn["calls"]:
                if c["task"] != "proposer":
                    continue
                x = rows.setdefault(str(c["n"]), row())
                mine = [o for o in turn["offers"] if o["call"] == c["n"]]
                x["calls"] += 1
                x["new_word"] += any(w not in written for w in c["words"])
                x["accepted_word"] += any(o["accepted"] for o in mine)
                x["passed_word"] += any(o["passed"] for o in mine)
                x["wrote_secret"] += r["secret"] in c["words"]
                written += c["words"]
    for x in rows.values():
        for k in keys:
            x[f"{k}_share"] = round(x[k] / x["calls"], 4) if x["calls"] else None
    return rows


def summarize(records, team_name, max_guesses=MAX_GUESSES, secrets=None, mix=None, stuck_fallback=False,
              fallback_referee=False, stuck_calls=0, proposer_calls=6):
    """The summary of a run of scored games (section names as in summary.json).

    stuck_fallback: the run played with --stuck-fallback. Only then does the
    summary hold the fallback's how, its failures and its counts; without it
    the summary is as it was before the fallback existed, with stuck_fallback
    None. fallback_referee and stuck_calls (with the run's proposer_calls):
    the run played with --fallback-referee or --stuck-calls. Only then does
    the summary hold their own section (fallback_referee, stuck_calls) and,
    for the first, its how; without them it has no such key at all.
    """
    models = team_name.split("+")
    n = len(records)
    if not stuck_fallback and any(turn["how"] == FALLBACK for r in records for turn in r["turns"]):
        raise ValueError("these games played fallback words; summarize them with stuck_fallback=True")
    if not fallback_referee and any("fallback_referee" in turn for r in records for turn in r["turns"]):
        raise ValueError("these games asked the referee about earlier words; summarize them with "
                         "fallback_referee=True")
    if not stuck_calls and any("new_word" in c for r in records for turn in r["turns"] for c in turn["calls"]):
        raise ValueError("these games were played with stuck calls; summarize them with their stuck_calls")
    block = _block([r["guesses_used"] if r["won"] else None for r in records], max_guesses)
    t = {"turns": 0, "played": 0, "played_fit": 0, "refused": 0, "generator_calls": 0, "no_pass_turns": 0,
         "secret_listed_turns": 0, "referee_passed_unfit": 0, "referee_failed_fit": 0}
    by_how = dict.fromkeys((h for h in HOWS if (h != FALLBACK or stuck_fallback)
                            and (h != FALLBACK_PASSED or fallback_referee)), 0)
    notes = {"turns": 0, "exact": 0}
    calls = {m: 0 for m in models}
    kept = {m: 0 for m in models}
    meaning = {**FALLBACK_FAILURES, **FAILURES} if stuck_fallback else FAILURES
    failures = dict.fromkeys(meaning, 0)
    fb = {"turns": 0, "turns_fit": 0, "offers": 0, "refused": 0, "games": 0, "won": 0, "lost_after_max": 0,
          "stuck": 0}
    tokens = {"in": 0, "out": 0}
    tokens_known = True
    seconds = model_seconds = 0.0
    for r in records:
        if r["failure"] is not None:
            failures[r["failure"]] += 1
        fb_turns = [turn for turn in r["turns"] if turn["how"] == FALLBACK]
        if fb_turns:
            fb["games"] += 1
            fb["won" if r["won"] else "stuck" if r["stuck"] else "lost_after_max"] += 1
            fb["turns"] += len(fb_turns)
            fb["turns_fit"] += sum(1 for turn in fb_turns if turn["fit"])
        fb_offers = [o for turn in r["turns"] for o in turn["offers"] if "from_turn" in o]
        fb["offers"] += len(fb_offers)
        fb["refused"] += sum(1 for o in fb_offers if not o["accepted"])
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
            if "referee" in models and turn["how"] in ("first_accepted", "stuck", FALLBACK, FALLBACK_PASSED):
                t["no_pass_turns"] += 1
            # FALLBACK_PASSED is the referee's pass too; it occurs only with --fallback-referee.
            t["referee_passed_unfit"] += turn["how"] in ("passed", FALLBACK_PASSED) and turn["fit"] is False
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

    out = {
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
        "stuck_fallback": fb if stuck_fallback else None,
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
        "failure_meaning": meaning,
        "yardstick": None,
    }
    if fallback_referee:
        out["fallback_referee"] = summarize_fallback_referee(records)
    if stuck_calls:
        out["stuck_calls"] = summarize_stuck_calls(records, proposer_calls, stuck_calls)
    return out


def summarize_fallback_referee(records):
    """The summary's fallback_referee section, for a run with --fallback-referee.

    turns: turns where the referee was asked about earlier words (a turn
    where no word passed); turns_passed, those where one passed and was
    played, and turns_passed_fit, those whose word fit the board (the
    scoring's check of the referee); referee_calls, the calls it added;
    cap_reached, turns it stopped at the cap; offers and refused, the earlier
    words it offered to the game and those the game refused; games, the games
    with a turn played this way, split into won, lost_after_max and stuck.
    """
    fr = {"turns": 0, "turns_passed": 0, "turns_passed_fit": 0, "referee_calls": 0, "cap_reached": 0,
          "offers": 0, "refused": 0, "games": 0, "won": 0, "lost_after_max": 0, "stuck": 0}
    for r in records:
        for turn in r["turns"]:
            known = turn.get("fallback_referee")
            if known is None:
                continue
            fr["turns"] += 1
            fr["referee_calls"] += known["referee_calls"]
            fr["cap_reached"] += known["cap_reached"]
            offers = [o for o in turn["offers"] if "known_from_turn" in o]
            fr["offers"] += len(offers)
            fr["refused"] += sum(1 for o in offers if not o["accepted"])
            if turn["how"] == FALLBACK_PASSED:
                fr["turns_passed"] += 1
                fr["turns_passed_fit"] += bool(turn["fit"])
        if any(turn["how"] == FALLBACK_PASSED for turn in r["turns"]):
            fr["games"] += 1
            fr["won" if r["won"] else "stuck" if r["stuck"] else "lost_after_max"] += 1
    return fr


def summarize_stuck_calls(records, proposer_calls, stuck_calls):
    """The summary's stuck_calls section, for a run with --stuck-calls.

    proposer_calls and stuck_calls as set; turns, the turns that made a stuck
    call (nothing passed in the first proposer_calls); calls, the stuck calls
    made; turns_passed, the turns a stuck call ended with a passed word; and
    by_call, calls_by_number from 1 to proposer_calls + stuck_calls: the
    evidence for how many calls are worth making.
    """
    sc = {"proposer_calls": proposer_calls, "stuck_calls": stuck_calls, "turns": 0, "calls": 0, "turns_passed": 0}
    for r in records:
        for turn in r["turns"]:
            extra = [c for c in turn["calls"] if c["task"] == "proposer" and c["n"] > proposer_calls]
            if not extra:
                continue
            sc["turns"] += 1
            sc["calls"] += len(extra)
            sc["turns_passed"] += turn["how"] == "passed"
    sc["by_call"] = calls_by_number(records, proposer_calls + stuck_calls)
    return sc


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
    loop = loop or {}
    records = play_games(secrets, words, fake, team_name, formats, cache={} if cache else None,
                         max_guesses=max_guesses, lex=lex, **loop)
    return summarize(records, team_name, max_guesses, secrets_name, mix, **summary_flags(loop))


def summary_flags(loop):
    """What summarize needs to know of the loop options: the flags that were on (and the Proposer's calls)."""
    flags = {"stuck_fallback": bool(loop.get("stuck_fallback"))}
    if loop.get("fallback_referee"):
        flags["fallback_referee"] = True
    if loop.get("stuck_calls"):
        flags["stuck_calls"] = loop["stuck_calls"]
        flags["proposer_calls"] = loop.get("proposer_calls", 6)
    return flags


# Starting a run again after it stopped.

RUN_FILE = "run.json"
RUN_VERSION = 1
RUN_FILES = ("summary.json", "games.jsonl", "trace.jsonl", RUN_FILE)  # summary.json first: see set_aside
# The code that plays and scores a game, and the lists it reads; a change to any of it starts a run fresh.
# CODE_FILES count whole. train_local.py and export.py also hold training and row code, so for them only
# what play reaches from the names team.py uses counts (used_digest): the prompt (export.instructions
# through train_local.rules), the output shapes and the decoding. An edit to training alone keeps the games.
CODE_FILES = ("games.py", "game.py", "team.py", "score.py", "solver.py", "make_rows.py", "team_rows.py")
USED_CODE = {"train_local.py": ("rules", "shape_key", "LocalModel", "BASE_ADAPTER"), "export.py": ("instructions",)}
WORD_FILES = ("valid.txt", "pool.txt")
RECORD_KEYS = ("id", "secret", "won", "guesses_used", "stuck", "turns", "failure", "calls_by_model",
               "kept_by_model", "tokens", "seconds", "model_seconds")
SECONDS_COVER = "the last session only; seconds_per_game adds each game's own time, over every session"


def file_digest(path):
    """sha256 of a file's bytes; None when there is no such file."""
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def folder_digest(path):
    """sha256 over the names and bytes of every file in a folder (an adapter); None when it is not a folder."""
    if not os.path.isdir(path):
        return None
    h = hashlib.sha256()
    for root, dirs, names in os.walk(path):
        dirs.sort()
        for name in sorted(names):
            p = os.path.join(root, name)
            rel = os.path.relpath(p, path).replace(os.sep, "/")
            h.update(f"{rel}\0{file_digest(p)}\n".encode("utf-8"))
    return h.hexdigest()


def _defines(node):
    """The names a top-level statement binds when it is a def, a class or an assignment to plain names; else None."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
        targets = [node.target]
    else:
        return None
    names = set()
    for t in targets:
        for x in (t.elts if isinstance(t, ast.Tuple) else [t]):
            if not isinstance(x, ast.Name):
                return None  # a subscript or attribute changes something else: always counted
            names.add(x.id)
    return names


def _main_guard(node):
    """True for `if __name__ == "__main__":`, which runs only when the file is a script."""
    t = node.test if isinstance(node, ast.If) else None
    return (isinstance(t, ast.Compare) and isinstance(t.left, ast.Name) and t.left.id == "__name__"
            and len(t.comparators) == 1 and isinstance(t.comparators[0], ast.Constant)
            and t.comparators[0].value == "__main__")


def used_digest(path, roots):
    """sha256 of the part of a Python file that the names roots reach; None when there is no such file.

    Counted: every top-level statement that is not a def, a class or an
    assignment to plain names (imports, sys.path, any other module code), the
    definitions of roots, and, over and over, the top-level definitions of
    every name the counted code mentions. Left out: the module docstring, the
    `if __name__ == "__main__":` block and the definitions nothing counted
    mentions (training, row export). A name is matched by its spelling, so a
    local that shares a top-level name counts that definition too: more is
    counted, never less. Code is compared by its syntax tree, so comments and
    blank lines do not count. A file that does not parse counts whole.
    """
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        src = f.read()
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return file_digest(path)
    defs, kept = {}, []
    for i, node in enumerate(tree.body):
        if _main_guard(node) or (i == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
            continue
        names = _defines(node)
        if names is None:
            kept.append(node)
        else:
            for n in names:
                defs.setdefault(n, []).append(node)
    want = list(roots) + [x.id for node in kept for x in ast.walk(node) if isinstance(x, ast.Name)]
    seen, chosen = set(), {id(node) for node in kept}
    while want:
        n = want.pop()
        if n in seen:
            continue
        seen.add(n)
        for node in defs.get(n, ()):
            if id(node) not in chosen:
                chosen.add(id(node))
                kept.append(node)
                want += [x.id for x in ast.walk(node) if isinstance(x, ast.Name)]
    h = hashlib.sha256()
    for root in roots:
        h.update(f"{root}\0{root in defs}\n".encode("utf-8"))  # a root that is gone counts as a change
    for node in sorted(kept, key=lambda node: node.lineno):
        h.update(ast.dump(node).encode("utf-8") + b"\n")
    return h.hexdigest()


def code_digests(code_dir=HERE):
    """{file: digest} for run.json: CODE_FILES whole, USED_CODE by what play reaches."""
    out = {n: file_digest(os.path.join(code_dir, n)) for n in CODE_FILES}
    out.update({n: used_digest(os.path.join(code_dir, n), roots) for n, roots in USED_CODE.items()})
    return out


def run_settings(team_name, backend, secrets_name, limit, secrets, formats, loop, max_guesses, cache, mix,
                 adapters=None, endpoint=None, fake=None, words_dir=WORDS, code_dir=HERE):
    """What run.json records: every setting that changes how the games are played or scored.

    adapters: {task: path} for the local backend, each kept as its full path
    and a digest of its files ("base" as it is). endpoint: the URL, model
    names and send_rules. fake: the fake Models' options and seed.
    """
    s = {"team": team_name, "backend": backend, "secrets": secrets_name, "limit": limit,
         "secret_count": len(secrets),
         "secret_order": hashlib.sha256("\n".join(secrets).encode("utf-8")).hexdigest(),
         "formats": formats, **loop, "max_guesses": max_guesses, "cache": cache, "proposer_mix": mix,
         "words": {n: file_digest(os.path.join(words_dir, n)) for n in WORD_FILES},
         "code": code_digests(code_dir)}
    if adapters is not None:
        s["adapters"] = {t: ({"path": p, "digest": None} if p == "base" else
                             {"path": os.path.normcase(os.path.abspath(p)), "digest": folder_digest(p)})
                         for t, p in sorted(adapters.items())}
    if endpoint is not None:
        s["endpoint"] = endpoint
    if fake is not None:
        s["fake"] = fake
    return json.loads(json.dumps(s))  # as it reads back from run.json


def read_run(out):
    """run.json of an earlier session as a dict, or None when it is missing or cannot be read."""
    try:
        with open(os.path.join(out, RUN_FILE), encoding="utf-8") as f:
            run = json.load(f)
    except (OSError, ValueError):
        return None
    return run if isinstance(run, dict) else None


def settings_differ(old, new):
    """The settings that differ, as dotted names (adapters.proposer, code.team.py)."""
    if not isinstance(old, dict):
        return ["all"]
    out = []
    for k in sorted(set(old) | set(new)):
        a, b = old.get(k), new.get(k)
        if a == b:
            continue
        if isinstance(a, dict) and isinstance(b, dict):
            out += [f"{k}.{x}" for x in sorted(set(a) | set(b)) if a.get(x) != b.get(x)]
        else:
            out.append(k)
    return out


def write_json(path, obj):
    """Write JSON so a stop never leaves half a file: to path.tmp, to the disk, then renamed over path.

    When another program holds path open (Windows) the rename fails; then
    path is written in place, as before run.json, rather than lose the file.
    """
    text = json.dumps(obj, indent=2, ensure_ascii=False) + "\n"

    def put(target):
        with open(target, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())

    tmp = path + ".tmp"
    put(tmp)
    try:
        os.replace(tmp, path)
    except PermissionError:
        os.remove(tmp)
        put(path)


def whole_lines(path):
    """[(end, obj)]: the lines of a JSONL file, each with the byte offset after it, up to the first torn one.

    A line is whole when it ends in a newline and holds JSON. Reading stops at
    the first line that is not whole: the cut a power loss leaves.
    """
    if not os.path.isfile(path):
        return []
    with open(path, "rb") as f:
        data = f.read()
    out, at = [], 0
    while True:
        nl = data.find(b"\n", at)
        if nl < 0:
            return out
        try:
            obj = json.loads(data[at:nl].decode("utf-8"))
        except ValueError:  # UnicodeDecodeError is a ValueError
            return out
        out.append((nl + 1, obj))
        at = nl + 1


def resume_state(out, secrets, cache_on):
    """What earlier sessions of this run left that can be kept, as a dict.

    Keeps the longest run of games from g0001 whose game line is whole, is
    for the right secret in the right place, and whose trace lines are all
    whole and numbered in order. Returns records, games_end and trace_end
    (the byte offsets to cut games.jsonl and trace.jsonl at), trace_lines (the
    trace lines kept) and cache (the greedy answers of the kept games, as the
    run that never stopped holds them before the next game). With the cache
    on, a game whose trace line for a Model call lacks temperature or seed
    cannot give back its cache, so it is played again.
    """
    games_path, trace_path = os.path.join(out, "games.jsonl"), os.path.join(out, "trace.jsonl")
    lines = whole_lines(games_path)
    trace = whole_lines(trace_path)
    state = {"records": [], "games_end": 0, "trace_end": 0, "trace_lines": 0, "cache": {} if cache_on else None,
             "games_bytes": os.path.getsize(games_path) if os.path.isfile(games_path) else 0,
             "trace_bytes": os.path.getsize(trace_path) if os.path.isfile(trace_path) else 0}
    at = 0
    for i, (end, r) in enumerate(lines):
        try:
            if (i >= len(secrets) or any(k not in r for k in RECORD_KEYS) or r["id"] != f"g{i + 1:04d}"
                    or r["secret"] != secrets[i]):
                break
            want = sum(r["calls_by_model"].values()) + sum(r["kept_by_model"].values())
            mine = trace[at:at + want]
            if len(mine) < want or any(x.get("call") != at + j + 1 or x.get("game") != r["id"]
                                       for j, (_, x) in enumerate(mine)):
                break
            entries = []
            if cache_on:
                fresh = [x for _, x in mine if not x["cached"]]
                if any("temperature" not in x or "seed" not in x for x in fresh):
                    break
                entries = [((x["task"], x["format"], x["input"]), x["output"]) for x in fresh
                           if x["temperature"] == 0 and x["seed"] is None]
        except (TypeError, AttributeError, KeyError):
            break
        for key, answer in entries:
            state["cache"].setdefault(key, answer)  # the first fresh answer is the one kept, as in play_game
        state["records"].append(r)
        state["games_end"] = end
        at += want
        if mine:
            state["trace_end"] = mine[-1][0]
    state["trace_lines"] = at
    return state


class HeldOpen(Exception):
    """summary.json is open in another program, so it can be neither moved nor removed (Windows)."""

    def __init__(self, path):
        super().__init__(f"{path} is open in another program, so it cannot be moved aside or removed; "
                         "close it and run the same command again")


def remove_summary(path):
    """Remove a summary.json that no longer stands for the run; HeldOpen when another program holds it."""
    try:
        os.remove(path)
    except PermissionError:
        raise HeldOpen(path) from None


def finished_run(out):
    """The timings of a finished run's summary.json (seconds, resumed, ...), or None when it cannot be read."""
    try:
        with open(os.path.join(out, "summary.json"), encoding="utf-8") as f:
            run = json.load(f)["run"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not isinstance(run, dict) or not isinstance(run.get("seconds"), (int, float)) \
            or not isinstance(run.get("resumed"), int):
        return None
    return {k: run[k] for k in ("seconds", "resumed", "games_from_earlier_sessions", "seconds_covers") if k in run}


def set_aside(out):
    """Move the files of an earlier run into a new out/old-<time> folder; its path, or None when there were none.

    On Windows a file another program holds open cannot be moved. A held
    games.jsonl, trace.jsonl or run.json is copied and then emptied in place,
    as opening it with "w" did before. A held summary.json raises HeldOpen
    before anything is moved: an emptied one would still stand as done.
    """
    present = [n for n in RUN_FILES if os.path.exists(os.path.join(out, n))]
    if not present:
        return None
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dest, k = os.path.join(out, f"old-{stamp}"), 1
    while os.path.exists(dest):
        k += 1
        dest = os.path.join(out, f"old-{stamp}-{k}")
    os.makedirs(dest)
    for n in present:  # summary.json first, so a held one stops the run with nothing moved
        src = os.path.join(out, n)
        try:
            os.replace(src, os.path.join(dest, n))
        except PermissionError:
            if n == "summary.json":
                os.rmdir(dest)
                raise HeldOpen(src) from None
            shutil.copyfile(src, os.path.join(dest, n))
            with open(src, "r+b") as f:
                f.truncate(0)
    return dest


def cut(path, end):
    """Cut a file to its first end bytes (drop what a stop left after the last whole game)."""
    if os.path.isfile(path) and os.path.getsize(path) > end:
        with open(path, "r+b") as f:
            f.truncate(end)
            f.flush()
            os.fsync(f.fileno())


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
    ap.add_argument("--stuck-fallback", action="store_true",
                    help="on a turn with no word the game accepts, offer the words the team's Models wrote on "
                         "earlier turns of the game, newest turn first, and play the first the game accepts "
                         "(default off)")
    ap.add_argument("--fallback-referee", action="store_true",
                    help="needs --stuck-fallback and a referee: on a turn where no word passed, before playing a "
                         "word unchecked, put the words the Models wrote on earlier turns to the referee on this "
                         f"board, newest turn first, and play the first it passes (at most {FALLBACK_REFEREE_CAP} "
                         "referee calls a turn; default off)")
    ap.add_argument("--stuck-calls", type=int, default=0,
                    help="a team with a Proposer: up to N more Proposer calls on a turn where nothing passed after "
                         "--proposer-calls, each sampled with a seed not used this turn (default 0, off)")
    ap.add_argument("--sample-seed", type=int,
                    help="seed every sampled call from this number, the game's place, the turn and the call, so "
                         "two runs can be compared game by game (default: none, seeds 1, 2, ... each turn)")
    ap.add_argument("--no-cache", action="store_true", help="send every greedy question, even one asked before")
    ap.add_argument("--seed", type=int, default=0, help="the fake backend's and the yardstick's seed (default 0)")
    ap.add_argument("--no-yardstick", action="store_true", help="leave the code yardstick out of the summary")
    ap.add_argument("--yardstick", action="store_true",
                    help="print only the code yardstick for the chosen secrets and exit; no Model, no files")
    ap.add_argument("--proposer-mix", choices=PROPOSER_MIXES,
                    help="which rows the Proposer was trained on, kept in the summary; sets its caveat")
    ap.add_argument("--out", help="output folder (default fiveletter/runs/games-<team>-<backend>-<secrets>)")
    ap.add_argument("--no-resume", action="store_true",
                    help="start fresh even when --out holds an unfinished run of the same settings; "
                         "the earlier files are moved into old-<time>/")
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
    if args.fallback_referee and not (args.stuck_fallback and "referee" in models):
        ap.error("--fallback-referee needs --stuck-fallback and a team with a referee")
    if args.stuck_calls < 0:
        ap.error("--stuck-calls must be 0 or more")
    if args.stuck_calls and "proposer" not in models:
        ap.error("--stuck-calls needs a team with a Proposer")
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
            "temperature": args.temperature, "tried_show": args.tried_show, "stuck_fallback": args.stuck_fallback}
    # The newer flags join the loop options only when on, so a run without them keeps its run.json and summary.
    if args.fallback_referee:
        loop["fallback_referee"] = True
    if args.stuck_calls:
        loop["stuck_calls"] = args.stuck_calls
    if args.sample_seed is not None:
        loop["sample_seed"] = args.sample_seed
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

    adapters = names = None
    if args.backend == "local":
        adapters = {}
        for t in models:
            path = getattr(args, f"{t}_adapter")
            if not path:
                ap.error(f"--backend local needs --{t}-adapter (a folder, or base)")
            adapters[t] = path
    elif args.backend == "endpoint":
        names = {t: getattr(args, f"{t}_model") for t in models}
        if not args.base_url or not all(names.values()):
            ap.error("--backend endpoint needs --base-url and a --<task>-model for each Model in the team")

    name = f"games-{args.team.replace('+', '-')}-{args.backend}-{args.secrets}" + ("-gold" if gold else "")
    out = args.out or os.path.join(HERE, "runs", name)
    settings = run_settings(
        args.team, args.backend, args.secrets, args.limit, secrets, formats, loop, args.max_guesses,
        not args.no_cache, args.proposer_mix, adapters=adapters,
        endpoint=(None if names is None else {"base_url": args.base_url, "models": names,
                                              "send_rules": args.send_rules}),
        fake={**fake_options, "seed": args.seed} if args.backend == "fake" else None)

    # Keep the games of an earlier session of the same run, or start fresh. Nothing is written yet.
    earlier = None if args.no_resume else read_run(out)
    state, why = None, None
    if args.no_resume:
        why = "--no-resume"
    elif earlier is None:
        why = f"no readable {RUN_FILE} from an earlier session"
    elif earlier.get("version") != RUN_VERSION or earlier.get("settings") != settings:
        why = f"{RUN_FILE} differs from these settings in " + ", ".join(settings_differ(earlier.get("settings"),
                                                                                         settings))
    else:
        state = resume_state(out, secrets, not args.no_cache)
    kept = state["records"] if state else []
    left = secrets[len(kept):]
    # A finished run started again plays nothing and is not a new session: its summary keeps its timings.
    finished = finished_run(out) if state and not left else None

    # The files first, before a Model is loaded: a file another program holds open stops the run here.
    os.makedirs(out, exist_ok=True)
    games_path, trace_path, summary_path = (os.path.join(out, n) for n in ("games.jsonl", "trace.jsonl",
                                                                           "summary.json"))
    try:
        if state is None:
            moved = set_aside(out)
            if moved:
                print(f"starting fresh ({why}); the earlier files are in {moved}")
            sessions = 1
        else:
            sessions = earlier.get("sessions") if isinstance(earlier.get("sessions"), int) else 1
            dropped = (state["games_bytes"] - state["games_end"], state["trace_bytes"] - state["trace_end"])
            if left and os.path.exists(summary_path):
                remove_summary(summary_path)  # not done: no summary until every game is played
            cut(games_path, state["games_end"])
            cut(trace_path, state["trace_end"])
            if finished:
                print(f"already finished: all {len(secrets)} games were played; the summary is written again "
                      "from them")
            else:
                sessions += 1
                print(f"resuming (session {sessions}): kept {len(kept)} of {len(secrets)} games from earlier "
                      f"sessions; playing the other {len(left)}"
                      + (f"; dropped {dropped[0]} bytes of games.jsonl and {dropped[1]} of trace.jsonl after the "
                         "last whole game" if any(dropped) else ""))
    except HeldOpen as e:
        print(f"games.py: {e}", file=sys.stderr)
        return 1

    backend = None
    if left:
        if args.backend == "local":
            backend = team.LocalBackend(adapters, args.temperature)
        elif args.backend == "endpoint":
            backend = team.EndpointBackend(args.base_url, names, args.api_key_env, args.temperature,
                                           concurrency=args.concurrency, send_rules=args.send_rules)
        else:
            backend = team.FakeBackend(team.FakeWorld(), seed=args.seed, temperature=args.temperature,
                                       **fake_options)

    if state is None:
        trace = team.Trace(trace_path)
        lines = open(games_path, "w", encoding="utf-8", newline="\n")
    else:
        trace = team.Trace()
        trace.f = open(trace_path, "a", encoding="utf-8", newline="\n")
        trace.count = state["trace_lines"]
        lines = open(games_path, "a", encoding="utf-8", newline="\n")
    write_json(os.path.join(out, RUN_FILE), {"version": RUN_VERSION, "sessions": sessions, "settings": settings})
    words = read_valid()
    lex = Lex()

    def done(r):
        # The trace lines first, then the game line, each on the disk before the next game: a game in
        # games.jsonl always has its trace lines, which give back the cache when the run is started again.
        if trace.f:
            trace.f.flush()
            os.fsync(trace.f.fileno())
        lines.write(json.dumps({k: v for k, v in r.items() if k != "calls"}, ensure_ascii=False) + "\n")
        lines.flush()
        os.fsync(lines.fileno())

    t0 = time.monotonic()
    try:
        records = kept + play_games(left, words, backend, args.team, formats, trace,
                                    state["cache"] if state else (None if args.no_cache else {}),
                                    done, max_guesses=args.max_guesses, lex=lex, first=len(kept) + 1, **loop)
    finally:
        trace.close()
        lines.close()
    took = time.monotonic() - t0
    summary = summarize(records, args.team, args.max_guesses, args.secrets, args.proposer_mix, **summary_flags(loop))
    if not args.no_yardstick:
        summary["yardstick"] = yardstick(secrets, args.seed, args.max_guesses)
    if finished:
        summary["run"] = {**run, **finished}
    else:
        summary["run"] = {**run, "seconds": round(took, 1), "resumed": sessions - 1}
        if sessions > 1:
            summary["run"].update({"games_from_earlier_sessions": len(kept), "seconds_covers": SECONDS_COVER})
    write_json(summary_path, summary)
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
    if summary["stuck_fallback"] is not None:
        print("stuck fallback:", json.dumps(summary["stuck_fallback"]))
    if "fallback_referee" in summary:
        print("fallback referee:", json.dumps(summary["fallback_referee"]))
    if "stuck_calls" in summary:
        sc = summary["stuck_calls"]
        print("stuck calls:", json.dumps({k: v for k, v in sc.items() if k != "by_call"}))
        print("by call: n calls new accepted passed secret")
        for k, x in sc["by_call"].items():
            print(f"  {k} {x['calls']} {x['new_word']} {x['accepted_word']} {x['passed_word']} {x['wrote_secret']}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
