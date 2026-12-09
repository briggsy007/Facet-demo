"""Tests for games.py: whole games under the standard rules.

    python -I -m unittest discover -s fiveletter -p "test_games.py"

Everything runs on the CPU with fake or scripted backends; no model is loaded
and torch is never imported. One test plays whole games again with every rule
function and every word list made to fail, and with each Game behind a guard
that opens only its four doors, so playing code that works out a mark, reads
a word list or peeks into the game fails it.
"""

import builtins
import contextlib
import inspect
import io
import json
import os
import re
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import game  # noqa: E402
import games  # noqa: E402
import make_rows  # noqa: E402
import score  # noqa: E402
import solver  # noqa: E402
import team  # noqa: E402

SPLIT = "reader+proposer+referee"
GOLD = "proposer+referee"
DOORS = ("accepts", "guess", "history", "over")


def setUpModule():
    global WORLD, VALID, LEX
    WORLD = team.FakeWorld()
    VALID = games.read_valid()
    LEX = games.Lex()


class Scripted(team.Backend):
    """Answers from a list, in order; records every call."""

    def __init__(self, answers):
        super().__init__()
        self.answers = list(answers)
        self.asked = []

    def calls(self, task, fmt, text, temperature, seeds):
        out = []
        for seed in seeds:
            a = self.answers.pop(0) if self.answers else ""
            self.asked.append((task, text, temperature, seed))
            self.record(task, fmt, text, a, seconds=0.0, tokens_in=10, tokens_out=2)
            out.append(a)
        return out


class Fixed(team.Backend):
    """Always gives the same answer."""

    def __init__(self, answer):
        super().__init__()
        self.answer = answer

    def calls(self, task, fmt, text, temperature, seeds):
        for _ in seeds:
            self.record(task, fmt, text, self.answer, seconds=0.0)
        return [self.answer] * len(seeds)


class GoldReader(team.Backend):
    """A Reader that is always right: the gold notes of the board it reads."""

    def calls(self, task, fmt, text, temperature, seeds):
        _, wording, words = game.reader_format_parts(fmt)
        a = game.notes(game.parse(text), wording, words)
        for _ in seeds:
            self.record(task, fmt, text, a, seconds=0.0, tokens_in=20, tokens_out=30)
        return [a] * len(seeds)


def perfect_referee():
    return team.FakeBackend(WORLD, referee_acc=1.0, seed=3)


def split_backends(proposer_answers):
    proposer = Scripted(proposer_answers)
    return {"reader": GoldReader(), "proposer": proposer, "referee": perfect_referee()}, proposer


def lines_of(trace, task):
    return [x for x in trace.move if x["task"] == task]


class Doors:
    """A Game behind a guard: only its four doors open; any other name fails the test."""

    def __init__(self, inner):
        object.__setattr__(self, "_inner", inner)

    def __getattribute__(self, name):
        if name not in DOORS:
            raise AssertionError(f"the playing code reached past the game's doors: {name}")
        return getattr(object.__getattribute__(self, "_inner"), name)

    def __setattr__(self, name, value):
        raise AssertionError(f"the playing code wrote on the game: {name}")


class TestGame(unittest.TestCase):
    def test_worked_example(self):
        g = games.Game("globe", VALID)
        steps = [("accepts", "olxve", False, 0, 1), ("accepts", "lunar", True, 0, 1),
                 ("guess", "lunar", "10000", 1, 1), ("guess", "crane", "00002", 2, 1),
                 ("guess", "olxve", ValueError, 2, 1), ("guess", "lunar", "10000", 3, 1),
                 ("guess", "globe", "22222", 4, 1), ("guess", "slope", ValueError, 4, 1)]
        for door, word, want, used, refused in steps:
            if want is ValueError:
                with self.assertRaises(ValueError, msg=(door, word)):
                    getattr(g, door)(word)
            else:
                self.assertEqual(getattr(g, door)(word), want, (door, word))
            self.assertEqual((g.guesses_used, g.refused), (used, refused), (door, word))
        self.assertTrue(g.won)
        self.assertTrue(g.over)
        self.assertEqual(g.history(), [["lunar", "10000"], ["crane", "00002"], ["lunar", "10000"],
                                       ["globe", "22222"]])
        # crane is legal although it does not fit the board before it.
        self.assertEqual(game.first_break("crane", [("lunar", "10000")])[1], "the word has no n (guess 1)")
        self.assertTrue(g.accepts("slope"))  # accepts still answers when the game is over

    def test_short_game_and_refusals(self):
        g = games.Game("globe", VALID, max_guesses=2)
        g.guess("lunar")
        self.assertFalse(g.over)
        g.guess("crane")
        self.assertTrue(g.over)
        self.assertFalse(g.won)
        for bad in (None, 5, "GLOBE", "Globe", "globes", ["globe"]):
            self.assertFalse(g.accepts(bad), bad)
        self.assertEqual(g.refused, 6)
        with self.assertRaises(ValueError):
            games.Game("zzzzz", VALID)
        with self.assertRaises(ValueError):
            games.Game("globe", VALID, max_guesses=0)

    def test_the_game_keeps_its_secrets(self):
        g = games.Game("globe", VALID)
        g.guess("lunar")
        h = g.history()
        h[0][1] = "22222"
        h.append(["globe", "22222"])
        self.assertEqual(g.history(), [["lunar", "10000"]])
        self.assertFalse(g.won)
        self.assertNotIn("globe", repr(g))
        self.assertEqual(repr(g), "Game(1 of 6 guesses)")
        self.assertEqual([n for n in dir(g) if not n.startswith("_")],
                         sorted(["accepts", "guess", "history", "guesses_used", "won", "over", "refused",
                                 "max_guesses"]))

    def test_the_game_marks_with_its_own_copy(self):
        def fail(*a, **k):
            raise AssertionError("game.clue was called")

        g = games.Game("globe", VALID)
        with mock.patch.object(game, "clue", fail):
            self.assertEqual(g.guess("olive"), "12002")


class TestSplitGame(unittest.TestCase):
    def test_scripted_game(self):
        backends, proposer = split_backends(["l u n a r, c r a n e", "o l x v e, c r a n e, o l i v e",
                                             "w h o l e, p r o b e", "g l o b z, s l o p e, g l o b e",
                                             "g l o b e"])
        host = games.Game("globe", VALID)
        trace = team.Trace()
        trace.context = {"game": "g0001", "turn": None}
        r = games.play_game(host, backends, SPLIT, trace=trace, cache={})
        self.assertEqual(host.history(), [["lunar", "10000"], ["olive", "12002"], ["slope", "02202"],
                                          ["globe", "22222"]])
        self.assertTrue(host.won)
        self.assertEqual((host.guesses_used, host.refused, r["stuck"]), (4, 2, False))
        self.assertEqual([len(lines_of(trace, t)) for t in ("reader", "proposer", "referee")], [4, 5, 9])
        offers = [[(o["word"], o["accepted"], o["passed"]) for o in t["offers"]] for t in r["turns"]]
        self.assertEqual(offers, [
            [("lunar", True, True)],
            [("olxve", False, None), ("crane", True, False), ("olive", True, True)],
            [("whole", True, False), ("probe", True, False), ("globz", False, None), ("slope", True, True)],
            [("globe", True, True)],
        ])
        crane = r["turns"][1]["offers"][1]
        self.assertEqual(crane["referee"], [{"guess": 1, "said": "00111"}])
        self.assertEqual(crane["why"], "guess 1: the referee gave 00111, the board shows 10000")
        self.assertEqual(r["turns"][1]["offers"][0]["why"], "the game refused it")
        self.assertEqual(r["turns"][2]["offers"][0]["referee"], [{"guess": 2, "said": "11002"}])
        self.assertEqual(r["turns"][2]["offers"][1]["referee"], [{"guess": 2, "said": "10002"}])
        self.assertEqual([t["how"] for t in r["turns"]], ["passed"] * 4)
        self.assertEqual([t["marks"] for t in r["turns"]], ["10000", "12002", "02202", "22222"])
        self.assertEqual([t["notes_source"] for t in r["turns"]], ["reader"] * 4)
        self.assertEqual(proposer.asked, [
            ("proposer", "_ _ _ _ _ | has - | out - | tried -", 0.0, None),
            ("proposer", "lunar | _ _ _ _ _ | has l | spot 1 not l | out u n a r | tried -", 0.0, None),
            ("proposer", "lunar olive | _ l _ _ e | has o | spot 1 not l o | out u n a r i v | tried -", 0.0, None),
            ("proposer", "lunar olive | _ l _ _ e | has o | spot 1 not l o | out u n a r i v | tried whole probe",
             1.0, 1),
            ("proposer", "lunar olive slope | _ l o _ e | has - | spot 1 not l o | out u n a r i v s p | tried -",
             0.0, None),
        ])
        self.assertEqual(r["turns"][2]["calls"][1]["words"], ["globz", "slope", "globe"])
        self.assertEqual(r["turns"][2]["calls"][1]["raw"], "g l o b z, s l o p e, g l o b e")
        self.assertEqual(set(x["game"] for x in trace.move), {"g0001"})
        self.assertEqual([x["turn"] for x in lines_of(trace, "reader")], [1, 2, 3, 4])
        self.assertIsNone(trace.context["turn"])

        record = {"won": True, "stuck": False, "turns": r["turns"], "calls": trace.move}
        games.score_game(record, "globe", LEX, SPLIT)
        self.assertEqual([t["secret_listed"] for t in r["turns"]], [False, False, True, True])
        self.assertEqual([t["fit"] for t in r["turns"]], [True, True, True, True])
        self.assertEqual([t["notes_exact"] for t in r["turns"]], [True] * 4)
        self.assertEqual(r["turns"][2]["board"], "l1u0n0a0r0 o1l2i0v0e2")
        self.assertEqual((r["turns"][2]["fit_valid"], r["turns"][2]["fit_pool"]), (8, 4))
        self.assertEqual(r["turns"][2]["calls_by_model"], {"reader": 1, "proposer": 2, "referee": 4})
        self.assertIsNone(record["failure"])
        self.assertEqual(record["calls_by_model"], {"reader": 4, "proposer": 5, "referee": 9})
        self.assertIsNone(record["tokens"])  # the fake referee gives no token counts

    def test_first_accepted(self):
        backends, proposer = split_backends(["c r a n e"] * 6)
        host = games.Game("globe", VALID, max_guesses=2)
        host.guess("lunar")
        trace = team.Trace()
        r = games.play_game(host, backends, SPLIT, trace=trace, cache={})
        self.assertEqual(len(r["turns"]), 1)
        t = r["turns"][0]
        self.assertEqual([(a[2], a[3]) for a in proposer.asked], [(0.0, None)] + [(1.0, s) for s in range(1, 6)])
        self.assertTrue(all(a[1].endswith(" | tried crane") for a in proposer.asked[1:]))
        self.assertEqual(len(lines_of(trace, "referee")), 1)
        self.assertEqual([o["word"] for o in t["offers"]], ["crane"])
        self.assertEqual(t["offers"][0]["referee"], [{"guess": 1, "said": "00111"}])
        self.assertEqual((t["played"], t["how"], t["marks"]), ("crane", "first_accepted", "00002"))
        self.assertTrue(host.over)
        self.assertFalse(host.won)

    def test_stuck(self):
        backends, proposer = split_backends(["z z z z z"] * 6)
        trace = team.Trace()
        records = games.play_games(["globe"], VALID, backends, SPLIT, trace=trace, cache={}, lex=LEX)
        r = records[0]
        self.assertEqual(len(proposer.asked), 6)
        self.assertEqual([o["word"] for o in r["turns"][0]["offers"]], ["zzzzz"])
        self.assertEqual((r["refused"], r["guesses_used"], r["stuck"], r["end"], r["failure"], r["won"]),
                         (1, 0, True, "stuck", "stuck", False))
        self.assertEqual((r["turns"][0]["played"], r["turns"][0]["how"], r["turns"][0]["marks"]),
                         (None, "stuck", None))
        self.assertIsNone(r["turns"][0]["fit"])
        self.assertEqual(r["id"], "g0001")

    def test_gold_notes(self):
        backends, proposer = split_backends(["g l o b e"])
        del backends["reader"]
        host = games.Game("globe", VALID)
        trace = team.Trace()
        r = games.play_game(host, backends, GOLD, trace=trace, cache={})
        self.assertTrue(host.won)
        self.assertEqual(r["turns"][0]["notes_source"], "gold")
        self.assertEqual(r["turns"][0]["notes"], "_ _ _ _ _ | has - | out -")
        self.assertNotIn("reader", [x["task"] for x in trace.move])

    def test_tried_show_and_repeats(self):
        # Words already on the board or tried this turn are skipped; only the last N tried are shown.
        backends, proposer = split_backends(["l u n a r", "c r a n e, l u n a r", "s l a t e, c r a n e", "c l o s e"])
        host = games.Game("globe", VALID, max_guesses=2)
        host.guess("lunar")
        r = games.play_game(host, backends, SPLIT, cache={}, tried_show=1)
        t = r["turns"][0]
        self.assertEqual([o["word"] for o in t["offers"]], ["crane", "slate", "close"])
        self.assertEqual([a[1].split(" | tried ")[1] for a in proposer.asked], ["-", "-", "crane", "slate"])
        self.assertEqual((t["played"], t["how"]), ("close", "passed"))

    def test_checks(self):
        backends, _ = split_backends([])
        host = games.Game("globe", VALID)
        for kwargs in ({"team_name": "player+referee+wordcheck"},
                       {"team_name": SPLIT, "formats": {"proposer": "notes-one-random-spelled"}},
                       {"team_name": SPLIT, "formats": {"reader": "pairs-regex"}},
                       {"team_name": SPLIT, "proposer_calls": 0},
                       {"team_name": SPLIT, "tried_show": 0},
                       {"team_name": "player", "player_calls": 0},
                       {"team_name": "player", "formats": {"player": "notes"}}):
            with self.assertRaises(ValueError, msg=kwargs):
                games.play_game(host, backends, **kwargs)
        self.assertEqual(host.guesses_used, 0)
        self.assertEqual(len(games.PROPOSER_LIST_FORMATS), 16)
        self.assertTrue(all("-list-" in f for f in games.PROPOSER_LIST_FORMATS))


class TestPlayerTeams(unittest.TestCase):
    def test_player_alone(self):
        player = Scripted(["olxve", "c r a n e", "crane"])
        host = games.Game("globe", VALID, max_guesses=1)
        trace = team.Trace()
        r = games.play_game(host, {"player": player}, "player", trace=trace, cache={})
        t = r["turns"][0]
        self.assertEqual([(a[2], a[3]) for a in player.asked], [(0.0, None), (1.0, 1), (1.0, 2)])
        self.assertEqual(player.asked[0][1], game.EMPTY_BOARD)
        self.assertEqual([(o["word"], o["accepted"], o["passed"]) for o in t["offers"]],
                         [("olxve", False, None), ("crane", True, None)])
        self.assertEqual([c["words"] for c in t["calls"]], [["olxve"], [], ["crane"]])
        self.assertEqual((t["played"], t["how"], t["marks"]), ("crane", "accepted", "00002"))
        self.assertIsNone(t["notes"])
        self.assertEqual(host.refused, 1)

    def test_player_and_referee(self):
        player = Scripted(["crane", "olive"])
        host = games.Game("globe", VALID, max_guesses=2)
        host.guess("lunar")
        r = games.play_game(host, {"player": player, "referee": perfect_referee()}, "player+referee", cache={})
        t = r["turns"][0]
        self.assertEqual(player.asked[0][1], "l1u0n0a0r0")
        self.assertEqual([(o["word"], o["passed"]) for o in t["offers"]], [("crane", False), ("olive", True)])
        self.assertEqual(t["offers"][0]["referee"], [{"guess": 1, "said": "00111"}])
        self.assertEqual((t["played"], t["how"], t["marks"]), ("olive", "passed", "12002"))

    def test_spelled_player(self):
        player = Scripted(["g l o b e"])
        host = games.Game("globe", VALID)
        r = games.play_game(host, {"player": player}, "player", formats={"player": "pairs-spelled"})
        self.assertTrue(host.won)
        self.assertEqual(r["turns"][0]["calls"][0]["raw"], "g l o b e")

    def test_player_stuck_and_first_accepted(self):
        host = games.Game("globe", VALID)
        r = games.play_game(host, {"player": Fixed("zzzzz")}, "player", player_calls=3)
        self.assertTrue(r["stuck"])
        self.assertEqual(host.refused, 1)  # offered once; the same answer again is skipped
        host = games.Game("globe", VALID, max_guesses=2)
        host.guess("lunar")
        r = games.play_game(host, {"player": Fixed("crane"), "referee": perfect_referee()}, "player+referee")
        self.assertEqual((r["turns"][0]["played"], r["turns"][0]["how"]), ("crane", "first_accepted"))
        self.assertEqual(len(r["turns"][0]["calls"]), 8)


class TestCoreRule(unittest.TestCase):
    """While a team plays, code never works out a mark, never reads a word list and never peeks into the game."""

    FORBIDDEN = [(game, n) for n in ("clue", "fits", "first_break", "referee_answer", "notes", "facts",
                                     "parse_notes", "fits_notes", "obeys_notes", "fitting_by_notes",
                                     "repair_pattern", "parse")]
    FORBIDDEN += [(solver, "read_words"), (make_rows.Lexicon, "fitting"), (score, "load_grader")]
    WORD_FILES = ("valid.txt", "pool.txt", "grader.py", "hold.sha256")
    NOISY = dict(seed=7, reader_acc=0.8, referee_acc=0.97, player_valid=0.3, proposer_q_wide=0.3,
                 proposer_q_tight=0.2, proposer_nonword_wide=0.2, proposer_nonword_tight=0.2)

    @classmethod
    def setUpClass(cls):
        cls.secrets = games.secrets_for("valid", 30)
        cls.recorded = {t: cls.record(t) for t in games.STD_TEAMS}

    @classmethod
    def record(cls, team_name):
        fake = team.FakeBackend(WORLD, **cls.NOISY)
        book = {}
        real = fake.calls

        def calls(task, fmt, text, temperature, seeds):
            # The first answer to a question is the book's answer, so a replay can give it back.
            out = []
            for s in seeds:
                key = (task, fmt, text, temperature, s)
                if key not in book:
                    book[key] = real(task, fmt, text, temperature, [s])[0]
                else:
                    fake.record(task, fmt, text, book[key], seconds=0.0)
                out.append(book[key])
            return out

        fake.calls = calls
        cache = {}
        played = []
        for secret in cls.secrets:
            host = games.Game(secret, VALID)
            r = games.play_game(host, fake, team_name, cache=cache)
            played.append((r, host.history()))
        return book, played

    @contextlib.contextmanager
    def forbidden(self, gold_notes_lookup=None):
        def fail(*a, **k):
            raise AssertionError("a rule function or a word list was used while playing")

        real_open = builtins.open

        def guarded_open(file, *a, **k):
            if isinstance(file, (str, bytes, os.PathLike)):
                base = os.path.basename(os.fsdecode(file))
                if base in self.WORD_FILES or (base.startswith("answers_") and base.endswith(".txt")):
                    raise AssertionError(f"a word list was read while playing: {file}")
            return real_open(file, *a, **k)

        with contextlib.ExitStack() as stack:
            for owner, name in self.FORBIDDEN:
                if owner is game and name == "notes" and gold_notes_lookup is not None:
                    # Gold mode: code may write the notes, and only the notes. game.notes itself calls
                    # facts(), which stays forbidden, so the real gold notes are looked up from before.
                    stack.enter_context(mock.patch.object(game, "notes", gold_notes_lookup))
                    continue
                stack.enter_context(mock.patch.object(owner, name, fail))
            stack.enter_context(mock.patch.object(builtins, "open", guarded_open))
            yield

    def replay(self, team_name):
        book, played = self.recorded[team_name]

        class Replay(team.Backend):
            def calls(self, task, fmt, text, temperature, seeds):
                out = [book[(task, fmt, text, temperature, s)] for s in seeds]
                for a in out:
                    self.record(task, fmt, text, a, seconds=0.0)
                return out

        lookup, asked = None, []
        if team_name == GOLD:
            wording, words, _ = game.proposer_format_parts(games.STD_FORMATS["proposer"])
            known = {}
            for _, history in played:
                for n in range(len(history) + 1):
                    key = json.dumps(history[:n])
                    known[key] = game.notes(history[:n], wording, words)

            def lookup(history, wording="notes", words=True):
                asked.append(1)
                return known[json.dumps(history)]

        hosts = [Doors(games.Game(secret, VALID)) for secret in self.secrets]
        again = []
        with self.forbidden(lookup):
            cache = {}
            for host in hosts:
                again.append(games.play_game(host, Replay(), team_name, cache=cache))
        self.assertEqual([r["turns"] for r in again], [r["turns"] for r, _ in played], team_name)
        self.assertEqual([r["stuck"] for r in again], [r["stuck"] for r, _ in played], team_name)
        if team_name == GOLD:
            self.assertEqual(len(asked), sum(len(r["turns"]) for r, _ in played))
        else:
            self.assertEqual(asked, [])

    def test_replay_with_rules_forbidden(self):
        for team_name in games.STD_TEAMS:
            self.replay(team_name)

    def test_the_recording_covers_every_path(self):
        turns = [t for _, played in self.recorded.values() for r, _ in played for t in r["turns"]]
        offers = [o for t in turns for o in t["offers"]]
        self.assertTrue(any(not o["accepted"] for o in offers), "a refused word")
        self.assertTrue(any(o["passed"] is False for o in offers), "a referee failure")
        self.assertTrue(any(c["seed"] is not None for t in turns for c in t["calls"]), "a sampled call")
        self.assertTrue(any(t["how"] == "first_accepted" for t in turns), "a first_accepted turn")
        _, split_games = self.recorded[SPLIT]
        wrong = [t for r, h in split_games for t in r["turns"] if t["notes"] != game.notes(h[:t["turn"] - 1])]
        self.assertTrue(wrong, "a wrong note")

    def test_the_guard_catches_a_rule_call(self):
        with self.forbidden(), self.assertRaises(AssertionError):
            game.fits("globe", [("lunar", (1, 0, 0, 0, 0))])
        with self.forbidden(), self.assertRaises(AssertionError):
            open(os.path.join(HERE, "words", "valid.txt"), encoding="utf-8")
        with self.forbidden(), self.assertRaises(AssertionError):
            games.play_game(games.Game("globe", VALID), Fixed("x"), GOLD)  # gold notes need game.notes
        with self.assertRaises(AssertionError):
            Doors(games.Game("globe", VALID)).won
        with self.assertRaises(AssertionError):
            getattr(Doors(games.Game("globe", VALID)), "_Game__secret")

    def test_gold_line(self):
        source = inspect.getsource(games.play_game)
        self.assertEqual(source.count("game.notes("), 1)
        lines = source.splitlines()
        at = next(i for i, x in enumerate(lines) if "game.notes(" in x)
        self.assertEqual(lines[at - 1].strip(), "if gold:")
        for bad in ("game.clue", "game.fits", "game.first_break", "game.referee_answer", "game.facts",
                    "game.parse", "valid.txt", "pool.txt", "solver.", "Lexicon", "FakeWorld", "_MARKS",
                    "import "):
            self.assertNotIn(bad, source)

    def test_playing_code_holds_no_rule_call(self):
        # A text scan misses getattr(game, ...) or a module reached by another name. So every global,
        # builtin and attribute name the compiled code uses, in play_game and in every function nested
        # in it, must be on this list.
        def names(code):
            found = set(code.co_names)
            for const in code.co_consts:
                if inspect.iscode(const):
                    found |= names(const)
            return found

        used = names(games.play_game.__code__)
        self.assertEqual(used, {
            # names in games.py and builtins
            "GOLD_TEAM", "PLAYER_FORMATS", "PROPOSER_LIST_FORMATS", "STD_FORMATS", "STD_TEAMS",
            "ValueError", "dict", "isinstance", "len", "range", "str", "game", "team",
            # pure string work on game
            "notes_form", "proposer_format_parts", "reader_format_parts", "render", "render_proposer",
            "render_referee", "spelled_base", "split_words", "unspell",
            # the gold-notes test mode only
            "notes",
            # on team: the trace and the shape of one word
            "Trace", "WORD", "fullmatch",
            # the game's four doors
            "accepts", "guess", "history", "over",
            # methods of the backends, the trace, strings, lists and dicts
            "append", "call", "calls", "context", "split", "trace"})
        for bad in ("clue fits first_break referee_answer facts parse parse_notes fits_notes obeys_notes "
                    "fitting_by_notes repair_pattern read_words Lexicon fitting load_grader FakeWorld solver "
                    "_MARKS secret _Game__secret _Game__words valid pool world").split():
            self.assertNotIn(bad, used)


class TestSimulate(unittest.TestCase):
    PERFECT = dict(reader_acc=1.0, referee_acc=1.0, player_valid=1.0, proposer_q_wide=1.0, proposer_q_tight=1.0,
                   proposer_out_wide=1.0, proposer_out_tight=1.0, proposer_nonword_wide=0.0,
                   proposer_nonword_tight=0.0)

    @staticmethod
    def stable(s):
        return {k: v for k, v in s.items() if k not in ("seconds_per_game", "model_seconds_per_game", "run")}

    def sim(self, team_name, n=30, **kw):
        return games.simulate(games.secrets_for("valid", n), WORLD, team_name, lex=LEX, secrets_name="valid", **kw)

    def test_seeded(self):
        a = self.sim(SPLIT, seed=0, proposer_q_wide=0.4, proposer_q_tight=0.3)
        b = self.sim(SPLIT, seed=0, proposer_q_wide=0.4, proposer_q_tight=0.3)
        self.assertEqual(self.stable(a), self.stable(b))
        c = self.sim(SPLIT, seed=1, proposer_q_wide=0.4, proposer_q_tight=0.3)
        self.assertNotEqual(self.stable(a), self.stable(c))

    def test_sums(self):
        for team_name in games.STD_TEAMS:
            s = self.sim(team_name, reader_acc=0.8, proposer_q_wide=0.4, proposer_q_tight=0.3, referee_acc=0.95)
            self.assertEqual(s["wins"] + s["lost_after_max"] + s["stuck"], s["games"], team_name)
            self.assertEqual(sum(s["failures"].values()), s["games"] - s["wins"], team_name)
            self.assertEqual(sum(s["guesses_won"].values()), s["wins"])
            self.assertEqual(list(s["guesses_won"]), ["1", "2", "3", "4", "5", "6"])
            self.assertEqual(set(s["failures"]), set(games.FAILURES))
            self.assertEqual(s["turns"]["played"], sum(s["turns"]["played_by_how"].values()))
            self.assertEqual(s["test_mode"], team.GOLD_NOTES_TEST_MODE if team_name == GOLD else None)
            self.assertEqual(set(s["calls_per_game"]), set(team_name.split("+")) | {"all"})
            self.assertEqual(s["reader_notes"] is None, "reader" not in team_name)
            self.assertEqual(s["wilson95"], score.wilson(s["wins"], s["games"]))
            self.assertEqual(s["mode"], games.MODE)
            if team_name == "player":
                self.assertEqual(s["turns"]["no_pass_turns"], 0)

    def test_perfect_fake(self):
        for team_name in (SPLIT, GOLD, "player+referee"):
            s = self.sim(team_name, **self.PERFECT)
            self.assertEqual(s["stuck"], 0, team_name)
            self.assertEqual(s["turns"]["played_fit"], s["turns"]["played"], team_name)
            self.assertEqual(s["turns"]["played_by_how"]["passed"], s["turns"]["played"], team_name)
            self.assertEqual(s["turns"]["referee_failed_fit"], 0)
            self.assertGreater(s["wins"], 20)
        s = self.sim(SPLIT, **self.PERFECT)
        self.assertEqual(s["reader_notes"]["exact"], s["reader_notes"]["turns"])
        s = self.sim("player", **self.PERFECT)
        self.assertEqual(s["turns"]["played_by_how"]["accepted"], s["turns"]["played"])

    def test_mode_follows_max_guesses(self):
        self.assertEqual(games.mode_text(6), games.MODE)
        s = self.sim(SPLIT, n=10, max_guesses=3)
        self.assertEqual(s["max_guesses"], 3)
        self.assertEqual(list(s["guesses_won"]), ["1", "2", "3"])
        self.assertEqual(s["mode"], games.mode_text(3))
        self.assertNotIn("six guesses", s["mode"])
        self.assertIn("3 guesses, not the standard six", s["mode"])
        self.assertIn("1 guess, not the standard six", games.mode_text(1))

    def test_caveats(self):
        self.assertEqual(games.caveat_for("games+drill-full", "valid"), games.DRILL_FULL_CAVEAT)
        self.assertEqual(games.caveat_for("games+drill-full", "hidden"), games.DRILL_FULL_CAVEAT)
        for mix in ("games", "games+drill-strict", "games+drill-full"):
            self.assertEqual(games.caveat_for(mix, "train"), games.TRAIN_SECRETS_CAVEAT)
        for mix, which in ((None, "valid"), ("games", "valid"), ("games+drill-strict", "hidden"),
                           ("split-rows", "train"), ("other", "valid")):
            self.assertIsNone(games.caveat_for(mix, which), (mix, which))


class TestYardstick(unittest.TestCase):
    def test_valid_pins(self):
        y = games.yardstick(games.secrets_for("valid"))
        self.assertEqual(y["label"], games.YARDSTICK_LABEL)
        want = {"solver": (185, [0, 11, 92, 67, 13, 2], 3.476, [0.9797, 1.0]),
                "random_fit_pool": (181, [0, 15, 49, 76, 30, 11], 3.851, [0.9457, 0.9916]),
                "random_fit_valid": (174, [0, 4, 30, 65, 53, 22], 4.339, [0.8967, 0.9665])}
        for name, (wins, hist, mean, wilson) in want.items():
            b = y[name]
            self.assertEqual(b["games"], 185)
            self.assertEqual(b["wins"], wins, name)
            self.assertEqual([b["guesses_won"][str(k)] for k in range(1, 7)], hist, name)
            self.assertEqual(b["mean_guesses_won"], mean, name)
            self.assertEqual(b["wilson95"], wilson, name)
            self.assertEqual(b["win_share"], round(wins / 185, 4))

    def test_secrets(self):
        self.assertEqual(games.secrets_for("valid")[:5], ["tepid", "gofer", "shiny", "react", "awoke"])
        self.assertEqual(games.secrets_for("hidden")[:5], ["panda", "gable", "bossy", "papal", "argue"])
        self.assertEqual(len(games.secrets_for("valid")), 185)
        self.assertEqual(len(games.secrets_for("hidden")), 439)
        self.assertEqual(len(games.secrets_for("train", 7)), 7)
        self.assertEqual(sorted(games.secrets_for("valid")),
                         solver.read_words(os.path.join(HERE, "words", "answers_v.txt")))


class TestCli(unittest.TestCase):
    def run_main(self, args):
        out = io.TextIOWrapper(io.BytesIO(), encoding="utf-8", newline="\n")
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = games.main(args)
        out.flush()
        return code, out.buffer.getvalue().decode("utf-8")

    def test_fake_backend_writes_files(self):
        with tempfile.TemporaryDirectory() as d:
            code, out = self.run_main(["--backend", "fake", "--secrets", "valid", "--limit", "5", "--no-yardstick",
                                       "--out", d])
            raw = {}
            for name in ("games.jsonl", "trace.jsonl", "summary.json"):
                with open(os.path.join(d, name), "rb") as f:
                    raw[name] = f.read()
        self.assertEqual(code, 0)
        for name, data in raw.items():
            self.assertNotIn(b"\r", data, name)
        lines = [json.loads(x) for x in raw["games.jsonl"].splitlines()]
        trace = [json.loads(x) for x in raw["trace.jsonl"].splitlines()]
        summary = json.loads(raw["summary.json"])
        self.assertEqual(len(lines), 5)
        self.assertEqual([r["id"] for r in lines], ["g0001", "g0002", "g0003", "g0004", "g0005"])
        self.assertEqual([r["secret"] for r in lines], games.secrets_for("valid", 5))
        self.assertNotIn("calls", lines[0])
        self.assertEqual(len(trace), sum(sum(r["calls_by_model"].values()) + sum(r["kept_by_model"].values())
                                         for r in lines))
        self.assertAlmostEqual(summary["calls_per_game"]["all"] * 5,
                               sum(1 for x in trace if not x["cached"]), places=6)
        self.assertEqual({x["game"] for x in trace}, {r["id"] for r in lines})
        self.assertEqual(summary["games"], 5)
        self.assertIsNone(summary["yardstick"])
        self.assertEqual(summary["run"]["formats"], {"reader": "pairs-notes", "proposer": "notes-list-random-spelled",
                                                     "referee": "spaced"})
        self.assertIn("failure_meaning", summary)
        self.assertNotIn("TEST MODE", out)
        self.assertIn("won ", out.splitlines()[0])

    def test_gold_run_says_test_mode(self):
        with tempfile.TemporaryDirectory() as d:
            code, out = self.run_main(["--backend", "fake", "--team", GOLD, "--limit", "3", "--no-yardstick",
                                       "--out", d])
            with open(os.path.join(d, "summary.json"), encoding="utf-8") as f:
                summary = json.load(f)
        self.assertTrue(out.startswith("TEST MODE: gold notes from code; not a team result\n"))
        self.assertEqual(summary["test_mode"], team.GOLD_NOTES_TEST_MODE)

    def test_simulate_prints_summary(self):
        code, out = self.run_main(["--simulate", "--limit", "10", "--no-yardstick", "--proposer-mix",
                                   "games+drill-full"])
        s = json.loads(out)
        self.assertEqual((code, s["games"], s["team"]), (0, 10, SPLIT))
        self.assertNotIn("failure_meaning", s)
        self.assertEqual(s["caveat"], games.DRILL_FULL_CAVEAT)
        self.assertEqual(s["run"]["proposer_mix"], "games+drill-full")

    def test_yardstick_prints_only_the_yardstick(self):
        code, out = self.run_main(["--yardstick", "--secrets", "hidden", "--limit", "20"])
        y = json.loads(out)
        self.assertEqual((code, y["games"], y["secrets"]), (0, 20, "hidden"))
        self.assertEqual(set(y), {"secrets", "games", "label", "solver", "random_fit_pool", "random_fit_valid"})

    def test_refusals(self):
        for args in (["--simulate", "--proposer-format", "notes-one-random-spelled"],
                     ["--simulate", "--reader-format", "pairs-regex"],
                     ["--simulate", "--limit", "-1"],
                     ["--simulate", "--max-guesses", "0"],
                     ["--simulate", "--proposer-calls", "0"],
                     ["--simulate", "--tried-show", "0"],
                     ["--simulate", "--team", "player+referee+wordcheck"],
                     ["--backend", "local", "--limit", "1"]):
            with self.assertRaises(SystemExit, msg=args):
                self.run_main(args)
        self.assertNotIn("torch", sys.modules)

    def test_mix_names(self):
        self.assertEqual(games.PROPOSER_MIXES[:3], ("games", "games+drill-strict", "games+drill-full"))


class TestRepoRules(unittest.TestCase):
    def test_no_banned_names_in_the_new_files(self):
        for name in ("games.py", "test_games.py"):
            with open(os.path.join(HERE, name), "rb") as f:
                data = f.read()
            self.assertNotIn(b"\r", data, name)
            text = data.decode("utf-8").lower()
            for bad in (w[::-1] for w in ("eldrow", "semit kroy wen", "edom drah")):
                self.assertNotIn(bad, text, name)
            self.assertIsNone(re.search(r"\bn" + "yt\\b", text), name)
            self.assertNotIn("c:" + "\\users", text, name)


if __name__ == "__main__":
    unittest.main()
