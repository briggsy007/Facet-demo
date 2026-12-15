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
import hashlib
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


def offers_of(turn):
    """(word, accepted, passed, call, from_turn) for each offer of a turn."""
    return [(o["word"], o["accepted"], o["passed"], o["call"], o.get("from_turn")) for o in turn["offers"]]


class TestStuckFallback(unittest.TestCase):
    """--stuck-fallback: a stuck turn plays a word the team's Models wrote on an earlier turn, if the game takes one."""

    STUCK = ["z z z z z"] * 6  # six Proposer calls with no word the game accepts

    def split(self, answers, stuck_fallback=True, max_guesses=6):
        backends, proposer = split_backends(answers)
        host = games.Game("globe", VALID, max_guesses)
        trace = team.Trace()
        trace.context = {"game": "g0001", "turn": None}
        r = games.play_game(host, backends, SPLIT, trace=trace, cache={}, stuck_fallback=stuck_fallback)
        return r, host, trace, proposer

    def test_off_by_default(self):
        backends, _ = split_backends(["l u n a r, c r a n e"] + self.STUCK)
        r = games.play_game(games.Game("globe", VALID), backends, SPLIT, cache={})
        self.assertTrue(r["stuck"])
        self.assertEqual([t["how"] for t in r["turns"]], ["passed", "stuck"])
        self.assertEqual(offers_of(r["turns"][1]), [("zzzzz", False, None, 1, None)])

    def test_plays_the_newest_earlier_accepted_word(self):
        answers = ["l u n a r, c r a n e", "o l x v e, s l a t e, o l i v e"] + self.STUCK + ["g l o b e"]
        r, host, trace, proposer = self.split(answers)
        # Turn 3 is stuck. Turn 2 is newest: olxve was refused, slate was accepted (the referee failed it). crane,
        # from turn 1, is older and is not offered. slate does not fit the board; the game goes on and is won.
        self.assertEqual(host.history(), [["lunar", "10000"], ["olive", "12002"], ["slate", "02002"],
                                          ["globe", "22222"]])
        self.assertTrue(host.won)
        self.assertFalse(r["stuck"])
        self.assertEqual([t["how"] for t in r["turns"]], ["passed", "passed", games.FALLBACK, "passed"])
        t = r["turns"][2]
        self.assertEqual((t["played"], t["marks"]), ("slate", "02002"))
        self.assertEqual(offers_of(t), [("zzzzz", False, None, 1, None), ("slate", True, None, None, 2)])
        self.assertEqual(t["offers"][1]["referee"], [])
        self.assertEqual(host.refused, 2)

        # No Model call and no referee call of its own: up to the stuck turn the calls are those of the same game
        # played without the fallback, and every scripted answer was asked for exactly once.
        self.assertEqual((len(proposer.asked), proposer.answers), (len(answers), []))
        off, off_host, off_trace, _ = self.split(answers[:-1], stuck_fallback=False)
        self.assertTrue(off["stuck"])
        self.assertEqual(len(off["turns"]), 3)
        self.assertEqual([x for x in trace.move if x["turn"] <= 3], off_trace.move)
        self.assertEqual(r["turns"][2]["calls"], off["turns"][2]["calls"])
        self.assertEqual([x["task"] for x in trace.move if x["turn"] == 3], ["reader"] + ["proposer"] * 6)
        self.assertEqual([len(lines_of(trace, k)) for k in ("reader", "proposer", "referee")], [4, 9, 5])

    def test_skips_board_words_and_refused_words(self):
        answers = ["l u n a r, z z z z z, c r a n e", "o l x v e, l u n a r, o l i v e"] + self.STUCK + ["g l o b e"]
        r, host, _, _ = self.split(answers)
        # Turn 2 holds olxve (refused), lunar and olive (on the board). Turn 1 holds lunar (on the board), zzzzz
        # (refused on this turn) and crane, which the game accepts.
        t = r["turns"][2]
        self.assertEqual(offers_of(t), [("zzzzz", False, None, 1, None), ("crane", True, None, None, 1)])
        self.assertEqual((t["played"], t["how"], t["marks"]), ("crane", games.FALLBACK, "00002"))
        self.assertEqual(host.refused, 2)  # olxve and zzzzz, each once
        self.assertTrue(host.won)

    def test_a_fallback_word_can_win_on_its_own_turn(self):
        # globe, listed after lunar passed on turn 1, was never offered; on the stuck turn 2 it is, and it is the secret.
        backends, _ = split_backends(["l u n a r, g l o b e"] + self.STUCK)
        r = games.play_games(["globe"], VALID, backends, SPLIT, cache={}, lex=LEX, stuck_fallback=True)[0]
        self.assertEqual((r["end"], r["stuck"], r["failure"]), ("won", False, None))
        self.assertEqual(r["guesses"], [["lunar", "10000"], ["globe", "22222"]])
        self.assertEqual([t["how"] for t in r["turns"]], ["passed", games.FALLBACK])
        s = games.summarize([r], SPLIT, secrets="valid", stuck_fallback=True)
        self.assertEqual({k: s["stuck_fallback"][k] for k in ("turns", "games", "won", "lost_after_max", "stuck")},
                         {"turns": 1, "games": 1, "won": 1, "lost_after_max": 0, "stuck": 0})

    def test_stays_stuck_when_the_game_accepts_none(self):
        # An earlier word never offered (qqqqq, listed after lunar passed) is offered now; the game refuses it.
        backends, _ = split_backends(["l u n a r, q q q q q"] + self.STUCK)
        r = games.play_games(["globe"], VALID, backends, SPLIT, cache={}, lex=LEX, stuck_fallback=True)[0]
        self.assertEqual((r["stuck"], r["end"], r["failure"], r["guesses_used"], r["refused"]),
                         (True, "stuck", "stuck", 1, 2))
        t = r["turns"][1]
        self.assertEqual((t["played"], t["how"], t["marks"]), (None, "stuck", None))
        self.assertEqual(offers_of(t), [("zzzzz", False, None, 1, None), ("qqqqq", False, None, None, 1)])
        self.assertEqual(t["offers"][1]["why"], "the game refused it")
        # Nothing to offer: only board words earlier, or no earlier turn at all.
        for answers, n in ((["l u n a r"] + self.STUCK, 2), (self.STUCK, 1)):
            r, host, _, _ = self.split(answers)
            self.assertTrue(r["stuck"])
            self.assertEqual(len(r["turns"]), n)
            self.assertEqual(offers_of(r["turns"][-1]), [("zzzzz", False, None, 1, None)])
            self.assertEqual(host.refused, 1)

    def test_player_and_referee(self):
        player = Scripted(["lunar", "crane", "olive"] + ["zzzzz"] * 8 + ["globe"])
        host = games.Game("globe", VALID)
        trace = team.Trace()
        r = games.play_game(host, {"player": player, "referee": perfect_referee()}, "player+referee", trace=trace,
                            cache={}, stuck_fallback=True)
        self.assertEqual([g for g, _ in host.history()], ["lunar", "olive", "crane", "globe"])
        self.assertEqual([t["how"] for t in r["turns"]], ["passed", "passed", games.FALLBACK, "passed"])
        self.assertEqual(offers_of(r["turns"][2]), [("zzzzz", False, None, 1, None), ("crane", True, None, None, 2)])
        self.assertEqual(len(player.asked), 12)
        self.assertEqual([x["task"] for x in trace.move if x["turn"] == 3], ["player"] * 8)

    def test_the_player_alone_has_nothing_to_fall_back_on(self):
        # The player alone plays the first word the game accepts, so each word it wrote earlier was refused or played.
        def play(stuck_fallback):
            host = games.Game("globe", VALID)
            r = games.play_game(host, {"player": Scripted(["olxve", "lunar"] + ["zzzzz"] * 8)}, "player",
                                cache={}, stuck_fallback=stuck_fallback)
            return r, host.refused

        self.assertEqual(play(True), play(False))
        self.assertTrue(play(True)[0]["stuck"])

    def test_summary_counts_and_failures(self):
        stuck = self.STUCK
        games_played = {
            "won": ["l u n a r, c r a n e", "o l x v e, s l a t e, o l i v e"] + stuck + ["g l o b e"],
            # Five stuck turns in a row, each played with the next word of turn 1's list: lost after six.
            "lost": ["l u n a r, c r a n e, s l a t e, t r a c e, p i o u s, d u m p y"] + stuck * 5,
            "stuck_after": ["l u n a r, c r a n e"] + stuck * 2,
            "stuck_plain": ["l u n a r, q q q q q"] + stuck,
        }
        records = []
        for answers in games_played.values():
            backends, _ = split_backends(answers)
            records += games.play_games(["globe"], VALID, backends, SPLIT, cache={}, lex=LEX, stuck_fallback=True)
        self.assertEqual([r["end"] for r in records], ["won", "lost", "stuck", "stuck"])
        self.assertEqual([r["failure"] for r in records],
                         [None, "lost_after_fallback", "stuck_after_fallback", "stuck"])
        self.assertEqual([g for g, _ in records[1]["guesses"]], ["lunar", "crane", "slate", "trace", "pious", "dumpy"])
        fb_fit = sum(1 for r in records for t in r["turns"] if t["how"] == games.FALLBACK and t["fit"])

        s = games.summarize(records, SPLIT, secrets="valid", stuck_fallback=True)
        self.assertEqual((s["games"], s["wins"], s["lost_after_max"], s["stuck"]), (4, 1, 1, 2))
        self.assertEqual(s["stuck_fallback"], {"turns": 7, "turns_fit": fb_fit, "offers": 8, "refused": 1, "games": 3,
                                               "won": 1, "lost_after_max": 1, "stuck": 1})
        self.assertEqual(fb_fit, 0)  # not one of these fallback words fits its board
        self.assertEqual(s["turns"]["played_by_how"], {"passed": 6, "accepted": 0, "first_accepted": 0,
                                                       games.FALLBACK: 7})
        self.assertEqual(s["turns"]["no_pass_turns"], 9)  # the 7 fallback turns and the 2 stuck ones
        self.assertEqual(list(s["failures"])[:2], ["stuck_after_fallback", "lost_after_fallback"])
        self.assertEqual(set(s["failures"]), set(games.FALLBACK_FAILURES) | set(games.FAILURES))
        self.assertEqual(s["failure_meaning"], {**games.FALLBACK_FAILURES, **games.FAILURES})
        self.assertEqual({k: v for k, v in s["failures"].items() if v},
                         {"stuck_after_fallback": 1, "lost_after_fallback": 1, "stuck": 1})
        # Fallback games summarized as a run without the fallback: refused, rather than counted wrongly.
        with self.assertRaises(ValueError):
            games.summarize(records, SPLIT)
        # Games without a fallback turn, summarized without the flag: the summary as before, stuck_fallback None.
        s = games.summarize(records[3:], SPLIT)
        self.assertIsNone(s["stuck_fallback"])
        self.assertEqual(list(s["turns"]["played_by_how"]), ["passed", "accepted", "first_accepted"])
        self.assertEqual(list(s["failures"]), list(games.FAILURES))
        self.assertIs(s["failure_meaning"], games.FAILURES)

    def test_simulate_with_the_fallback(self):
        loop = {"stuck_fallback": True}
        noisy = dict(proposer_nonword_wide=0.3, proposer_nonword_tight=0.97, proposer_q_tight=0.3, seed=3)
        for team_name in games.STD_TEAMS:
            s = games.simulate(games.secrets_for("valid", 20), WORLD, team_name, lex=LEX, loop=loop, **noisy)
            fb = s["stuck_fallback"]
            self.assertEqual(s["wins"] + s["lost_after_max"] + s["stuck"], s["games"], team_name)
            self.assertEqual(sum(s["failures"].values()), s["games"] - s["wins"], team_name)
            self.assertEqual(fb["won"] + fb["lost_after_max"] + fb["stuck"], fb["games"], team_name)
            self.assertEqual(s["turns"]["played_by_how"][games.FALLBACK], fb["turns"], team_name)
            self.assertEqual(s["failures"]["lost_after_fallback"], fb["lost_after_max"], team_name)
            self.assertEqual(s["failures"]["stuck_after_fallback"], fb["stuck"], team_name)
            self.assertLessEqual(fb["games"], fb["turns"])
            self.assertEqual(s["turns"]["played"], sum(s["turns"]["played_by_how"].values()))
        self.assertGreater(fb["turns"], 0)  # the last team, the split team, did fall back


class TestCoreRule(unittest.TestCase):
    """While a team plays, code never works out a mark, never reads a word list and never peeks into the game."""

    FORBIDDEN = [(game, n) for n in ("clue", "fits", "first_break", "referee_answer", "notes", "facts",
                                     "parse_notes", "fits_notes", "obeys_notes", "fitting_by_notes",
                                     "repair_pattern", "parse")]
    FORBIDDEN += [(solver, "read_words"), (make_rows.Lexicon, "fitting"), (score, "load_grader")]
    WORD_FILES = ("valid.txt", "pool.txt", "grader.py", "hold.sha256")
    NOISY = dict(seed=7, reader_acc=0.8, referee_acc=0.97, player_valid=0.3, proposer_q_wide=0.3,
                 proposer_q_tight=0.2, proposer_nonword_wide=0.2, proposer_nonword_tight=0.2)
    # Noisier, so that turns get stuck and the stuck fallback plays: made-up words on nearly every tight board.
    NOISY_FALLBACK = dict(NOISY, player_valid=0.1, nonword_share=0.7, proposer_nonword_wide=0.3,
                          proposer_nonword_tight=0.97)

    @classmethod
    def setUpClass(cls):
        cls.secrets = games.secrets_for("valid", 30)
        cls.recorded = {t: cls.record(t) for t in games.STD_TEAMS}
        cls.recorded_fallback = {t: cls.record(t, True) for t in games.STD_TEAMS}

    @classmethod
    def record(cls, team_name, stuck_fallback=False):
        fake = team.FakeBackend(WORLD, **(cls.NOISY_FALLBACK if stuck_fallback else cls.NOISY))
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
            r = games.play_game(host, fake, team_name, cache=cache, stuck_fallback=stuck_fallback)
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

    def replay(self, team_name, stuck_fallback=False):
        book, played = (self.recorded_fallback if stuck_fallback else self.recorded)[team_name]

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
                again.append(games.play_game(host, Replay(), team_name, cache=cache, stuck_fallback=stuck_fallback))
        self.assertEqual([r["turns"] for r in again], [r["turns"] for r, _ in played], team_name)
        self.assertEqual([r["stuck"] for r in again], [r["stuck"] for r, _ in played], team_name)
        if team_name == GOLD:
            self.assertEqual(len(asked), sum(len(r["turns"]) for r, _ in played))
        else:
            self.assertEqual(asked, [])

    def test_replay_with_rules_forbidden(self):
        for team_name in games.STD_TEAMS:
            self.replay(team_name)

    def test_replay_with_the_stuck_fallback_and_rules_forbidden(self):
        # The fallback offers only words the Models wrote, and the game alone says which it takes.
        for team_name in games.STD_TEAMS:
            self.replay(team_name, stuck_fallback=True)

    def test_the_recording_covers_every_path(self):
        turns = [t for _, played in self.recorded.values() for r, _ in played for t in r["turns"]]
        offers = [o for t in turns for o in t["offers"]]
        self.assertTrue(any(not o["accepted"] for o in offers), "a refused word")
        self.assertTrue(any(o["passed"] is False for o in offers), "a referee failure")
        self.assertTrue(any(c["seed"] is not None for t in turns for c in t["calls"]), "a sampled call")
        self.assertTrue(any(t["how"] == "first_accepted" for t in turns), "a first_accepted turn")
        self.assertFalse(any(t["how"] == games.FALLBACK for t in turns), "no fallback without the flag")
        _, split_games = self.recorded[SPLIT]
        wrong = [t for r, h in split_games for t in r["turns"] if t["notes"] != game.notes(h[:t["turn"] - 1])]
        self.assertTrue(wrong, "a wrong note")
        # With the fallback on: fallback turns for every team that can have one, refused fallback offers,
        # and stuck games left. The player alone never has one: each word it wrote earlier was refused or played.
        for team_name, (_, played) in self.recorded_fallback.items():
            turns = [t for r, _ in played for t in r["turns"]]
            fb = sum(t["how"] == games.FALLBACK for t in turns)
            self.assertEqual(fb > 0, team_name != "player", (team_name, fb))
        turns = [t for _, played in self.recorded_fallback.values() for r, _ in played for t in r["turns"]]
        self.assertTrue(any("from_turn" in o and not o["accepted"] for t in turns for o in t["offers"]),
                        "a fallback word the game refused")
        self.assertTrue(any(r["stuck"] for _, played in self.recorded_fallback.values() for r, _ in played),
                        "a game stuck even so")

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
            # names in games.py and builtins (FALLBACK: the how of a stuck-fallback turn, a plain string)
            "FALLBACK", "GOLD_TEAM", "PLAYER_FORMATS", "PROPOSER_LIST_FORMATS", "STD_FORMATS", "STD_TEAMS",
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
        for mix in ("games", "games+drill-strict", "games+drill-full", "games+recover"):
            self.assertEqual(games.caveat_for(mix, "train"), games.TRAIN_SECRETS_CAVEAT)
        for mix, which in ((None, "valid"), ("games", "valid"), ("games+drill-strict", "hidden"),
                           ("split-rows", "train"), ("other", "valid"), ("games+recover", "valid")):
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


class Stop(Exception):
    """Stands for a restart or a power cut in the middle of a run."""


class RunFiles(unittest.TestCase):
    """Helpers for whole runs of games.main with the fake backend, written into temporary folders. No tests here."""

    LIMIT = 7

    def setUp(self):
        # The fake world and the scoring lists are loaded once, as the module loads them.
        for owner, name, value in ((team, "FakeWorld", lambda *a, **k: WORLD), (games, "Lex", lambda *a, **k: LEX)):
            p = mock.patch.object(owner, name, value)
            p.start()
            self.addCleanup(p.stop)

    def tmp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        return d.name

    def run_main(self, d, team_name, extra=()):
        args = ["--backend", "fake", "--team", team_name, "--limit", str(self.LIMIT), "--no-yardstick",
                "--out", d, *extra]
        out = io.TextIOWrapper(io.BytesIO(), encoding="utf-8", newline="\n")
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = games.main(args)
        out.flush()
        return code, out.buffer.getvalue().decode("utf-8")

    @staticmethod
    def stop_after(k):
        """Let k games be scored this session, then stop while the next one is being scored."""
        real, n = games.score_game, [0]

        def score_game(*a, **kw):
            n[0] += 1
            if n[0] > k:
                raise Stop
            return real(*a, **kw)

        return mock.patch.object(games, "score_game", score_game)

    def stopped(self, d, team_name, k, extra=()):
        with self.stop_after(k), self.assertRaises(Stop):
            self.run_main(d, team_name, extra)

    @staticmethod
    def read(d):
        """(games without their wall clock, trace bytes, summary without timings and resume fields, raw bytes)."""
        raw = {}
        for name in ("games.jsonl", "trace.jsonl", "summary.json", "run.json"):
            with open(os.path.join(d, name), "rb") as f:
                raw[name] = f.read()
        lines = [{k: v for k, v in json.loads(x).items() if k != "seconds"} for x in raw["games.jsonl"].splitlines()]
        summary = json.loads(raw["summary.json"])
        summary.pop("seconds_per_game")
        for k in ("seconds", "resumed", "games_from_earlier_sessions", "seconds_covers"):
            summary["run"].pop(k, None)
        return lines, raw["trace.jsonl"], summary, raw

    def lines_in(self, d, name):
        with open(os.path.join(d, name), "rb") as f:
            return f.read().splitlines(keepends=True)

    def assertSameRun(self, d, base):
        got = self.read(d)
        self.assertEqual(got[0], base[0])
        self.assertEqual(got[1], base[1])  # the fake Models take no time, so the trace is the same to the byte
        self.assertEqual(got[2], base[2])
        for name, data in got[3].items():
            self.assertNotIn(b"\r", data, name)
        return got

    def summary_run(self, d):
        with open(os.path.join(d, "summary.json"), encoding="utf-8") as f:
            return json.load(f)["run"]

    def full(self, team_name, extra=()):
        d = self.tmp()
        self.run_main(d, team_name, extra)
        return d


class TestResume(RunFiles):
    """A run stopped part way and started again with the same command ends with the files of a run that never stopped."""

    def test_a_stopped_run_started_again_plays_the_same_games(self):
        for team_name in (SPLIT, "player+referee"):
            base_dir = self.tmp()
            code, out = self.run_main(base_dir, team_name)
            self.assertEqual(code, 0)
            self.assertTrue(out.startswith("won "), out)  # a run in an empty folder prints what it did before
            base = self.read(base_dir)
            self.assertEqual(self.summary_run(base_dir)["resumed"], 0)
            self.assertNotIn("seconds_covers", self.summary_run(base_dir))

            d = self.tmp()
            self.stopped(d, team_name, 3)
            self.assertEqual(len(self.lines_in(d, "games.jsonl")), 3)
            self.assertFalse(os.path.exists(os.path.join(d, "summary.json")))
            trace = [json.loads(x) for x in self.lines_in(d, "trace.jsonl")]
            self.assertIn("g0004", {x["game"] for x in trace}, team_name)  # the calls of the game in play
            code, out = self.run_main(d, team_name)
            self.assertEqual(code, 0)
            self.assertIn(f"resuming (session 2): kept 3 of {self.LIMIT} games from earlier sessions; playing the "
                          f"other {self.LIMIT - 3}; dropped 0 bytes of games.jsonl and ", out)
            self.assertSameRun(d, base)
            run = self.summary_run(d)
            self.assertEqual((run["resumed"], run["games_from_earlier_sessions"], run["seconds_covers"]),
                             (1, 3, games.SECONDS_COVER), team_name)

        # Stopped twice: the count says so.
        d = self.tmp()
        self.stopped(d, SPLIT, 2)
        self.stopped(d, SPLIT, 3)
        self.assertEqual(len(self.lines_in(d, "games.jsonl")), 5)
        self.run_main(d, SPLIT)
        self.assertSameRun(d, self.read(self.full(SPLIT)))
        self.assertEqual(self.summary_run(d)["resumed"], 2)
        with open(os.path.join(d, "run.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["sessions"], 3)

    def test_a_torn_line_is_dropped_and_played_again(self):
        base_dir = self.full(SPLIT)
        base = self.read(base_dir)
        fifth = self.lines_in(base_dir, "games.jsonl")[4]

        # The power went while game 5's line was being written.
        d = self.tmp()
        self.stopped(d, SPLIT, 4)
        with open(os.path.join(d, "games.jsonl"), "ab") as f:
            f.write(fifth[:len(fifth) // 2])
        code, out = self.run_main(d, SPLIT)
        self.assertIn(f"kept 4 of {self.LIMIT}", out)
        self.assertIn(f"dropped {len(fifth) // 2} bytes of games.jsonl", out)
        self.assertSameRun(d, base)

        # A whole line with its newline lost is torn too.
        d = self.tmp()
        self.stopped(d, SPLIT, 4)
        with open(os.path.join(d, "games.jsonl"), "ab") as f:
            f.write(fifth.rstrip(b"\n"))
        code, out = self.run_main(d, SPLIT)
        self.assertIn(f"kept 4 of {self.LIMIT}", out)
        self.assertSameRun(d, base)

        # Zeros after the last line, and game 4's trace lines cut part way: game 4 is played again.
        d = self.tmp()
        self.stopped(d, SPLIT, 4)
        with open(os.path.join(d, "games.jsonl"), "ab") as f:
            f.write(b"\0" * 300)
        trace = self.lines_in(d, "trace.jsonl")
        fourth = [i for i, x in enumerate(trace) if json.loads(x)["game"] == "g0004"]
        self.assertGreater(len(fourth), 1)
        keep = b"".join(trace[:fourth[len(fourth) // 2]]) + trace[fourth[len(fourth) // 2]][:10]
        with open(os.path.join(d, "trace.jsonl"), "wb") as f:
            f.write(keep)
        code, out = self.run_main(d, SPLIT)
        self.assertIn(f"kept 3 of {self.LIMIT} games from earlier sessions; playing the other {self.LIMIT - 3}", out)
        self.assertSameRun(d, base)

    def test_other_settings_start_fresh(self):
        base_dir = self.full(SPLIT)
        base = self.read(base_dir)
        d = self.tmp()
        self.stopped(d, SPLIT, 3, ["--temperature", "0.5"])
        code, out = self.run_main(d, SPLIT)
        self.assertTrue(out.startswith("starting fresh (run.json differs from these settings in temperature); "
                                       "the earlier files are in "), out)
        self.assertSameRun(d, base)
        self.assertEqual(self.summary_run(d)["resumed"], 0)
        old = [n for n in os.listdir(d) if n.startswith("old-")]
        self.assertEqual(len(old), 1)
        self.assertEqual(sorted(os.listdir(os.path.join(d, old[0]))), ["games.jsonl", "run.json", "trace.jsonl"])
        self.assertEqual(len(self.lines_in(os.path.join(d, old[0]), "games.jsonl")), 3)

        # Files from before run.json existed, or a run.json that cannot be read: fresh.
        for spoil in ("remove", "torn"):
            d = self.tmp()
            self.stopped(d, SPLIT, 3)
            path = os.path.join(d, "run.json")
            if spoil == "remove":
                os.remove(path)
            else:
                with open(path, "r+b") as f:
                    f.truncate(20)
            code, out = self.run_main(d, SPLIT)
            self.assertTrue(out.startswith("starting fresh (no readable run.json from an earlier session)"), out)
            self.assertSameRun(d, base)

        # A finished run of other settings is set aside too, so its summary.json does not stand as done.
        d = self.full(SPLIT, ["--proposer-calls", "3"])
        code, out = self.run_main(d, SPLIT)
        self.assertIn("differs from these settings in proposer_calls", out)
        self.assertSameRun(d, base)

    def test_no_resume_starts_fresh(self):
        base = self.read(self.full(SPLIT))
        d = self.tmp()
        self.stopped(d, SPLIT, 3)
        code, out = self.run_main(d, SPLIT, ["--no-resume"])
        self.assertTrue(out.startswith("starting fresh (--no-resume); the earlier files are in "), out)
        self.assertSameRun(d, base)
        self.assertEqual(self.summary_run(d)["resumed"], 0)

    def test_a_finished_run_started_again_plays_nothing(self):
        d = self.full(SPLIT)
        base = self.read(d)

        def fail(*a, **k):
            raise AssertionError("a game was played again")

        before = self.summary_run(d)
        with mock.patch.object(games, "play_game", fail):
            code, out = self.run_main(d, SPLIT)
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith(f"already finished: all {self.LIMIT} games were played; the summary is "
                                       "written again from them\n"), out)
        self.assertSameRun(d, base)
        # It never stopped: no resume is counted, and the wall clock of the session that played the games stays.
        self.assertEqual(self.summary_run(d), before)
        self.assertEqual(before["resumed"], 0)
        with open(os.path.join(d, "run.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["sessions"], 1)

        # A resumed run that finished keeps its own figures when it is started again.
        d = self.tmp()
        self.stopped(d, SPLIT, 3)
        self.run_main(d, SPLIT)
        before = self.summary_run(d)
        self.assertEqual(before["resumed"], 1)
        with mock.patch.object(games, "play_game", fail):
            self.run_main(d, SPLIT)
        self.assertEqual(self.summary_run(d), before)

        # Stopped after the last game line but before summary.json was written: that was a stop, and it counts.
        d = self.full(SPLIT)
        os.remove(os.path.join(d, "summary.json"))
        with mock.patch.object(games, "play_game", fail):
            code, out = self.run_main(d, SPLIT)
        self.assertIn(f"resuming (session 2): kept {self.LIMIT} of {self.LIMIT} games from earlier sessions; "
                      "playing the other 0", out)
        self.assertSameRun(d, base)
        run = self.summary_run(d)
        self.assertEqual((run["resumed"], run["games_from_earlier_sessions"]), (1, self.LIMIT))

    def test_a_leftover_summary_is_removed_while_games_remain(self):
        # summary.json is the queue's done-file: a run with games still to play must not leave one standing.
        d = self.full(SPLIT)
        with open(os.path.join(d, "summary.json"), "rb") as f:
            leftover = f.read()
        d = self.tmp()
        self.stopped(d, SPLIT, 3)
        with open(os.path.join(d, "summary.json"), "wb") as f:
            f.write(leftover)
        self.stopped(d, SPLIT, 2)
        self.assertFalse(os.path.exists(os.path.join(d, "summary.json")))
        self.assertEqual(len(self.lines_in(d, "games.jsonl")), 5)

    def test_hand_damaged_games_are_played_again(self):
        base_dir = self.full(SPLIT)
        base = self.read(base_dir)

        # Game 3's line names another secret: games 3 on are played again.
        d = self.tmp()
        self.stopped(d, SPLIT, 5)
        rows = self.lines_in(d, "games.jsonl")
        r = json.loads(rows[2])
        r["secret"] = "zzzzz"
        rows[2] = (json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8")
        with open(os.path.join(d, "games.jsonl"), "wb") as f:
            f.write(b"".join(rows))
        code, out = self.run_main(d, SPLIT)
        self.assertIn(f"kept 2 of {self.LIMIT}", out)
        self.assertSameRun(d, base)

        # A trace line of game 2 out of its numbered place: games 2 on are played again.
        d = self.tmp()
        self.stopped(d, SPLIT, 5)
        trace = self.lines_in(d, "trace.jsonl")
        at = next(i for i, x in enumerate(trace) if json.loads(x)["game"] == "g0002")
        x = json.loads(trace[at])
        x["call"] += 1
        trace[at] = (json.dumps(x, ensure_ascii=False) + "\n").encode("utf-8")
        with open(os.path.join(d, "trace.jsonl"), "wb") as f:
            f.write(b"".join(trace))
        code, out = self.run_main(d, SPLIT)
        self.assertIn(f"kept 1 of {self.LIMIT}", out)
        self.assertSameRun(d, base)

    def test_files_held_open_by_another_program(self):
        base = self.read(self.full(SPLIT))

        # A reader holds games.jsonl and trace.jsonl open as a fresh start sets them aside. On Windows they
        # cannot be moved, so they are copied and emptied in place; elsewhere they move. Either way: same run.
        d = self.tmp()
        self.stopped(d, SPLIT, 3, ["--temperature", "0.5"])
        held = {}
        for name in ("games.jsonl", "trace.jsonl"):
            with open(os.path.join(d, name), "rb") as f:
                held[name] = f.read()
        handles = [open(os.path.join(d, name), "rb") for name in held]
        try:
            code, out = self.run_main(d, SPLIT)
        finally:
            for h in handles:
                h.close()
        self.assertEqual(code, 0)
        self.assertSameRun(d, base)
        old = [n for n in os.listdir(d) if n.startswith("old-")]
        self.assertEqual(len(old), 1)
        for name, data in held.items():
            with open(os.path.join(d, old[0], name), "rb") as f:
                self.assertEqual(f.read(), data, name)

        # The same as Windows does it, on any system: a held file cannot be renamed or removed.
        real_replace, real_remove = os.replace, os.remove

        def holding(*names):
            def held_path(p):
                return os.path.dirname(os.path.abspath(p)) == os.path.abspath(d) and os.path.basename(p) in names

            def replace(src, dst):
                if held_path(src) or held_path(dst):
                    raise PermissionError(32, "held by another program", src)
                return real_replace(src, dst)

            def remove(p):
                if held_path(p):
                    raise PermissionError(32, "held by another program", p)
                return real_remove(p)

            return mock.patch.multiple(os, replace=replace, remove=remove)

        def fail(*a, **k):
            raise AssertionError("a game was played")

        # run.json and summary.json held as a finished run is written: both are written in place.
        d = self.tmp()
        with holding("run.json", "summary.json"):
            code, out = self.run_main(d, SPLIT)
        self.assertEqual(code, 0)
        self.assertSameRun(d, base)
        self.assertEqual(sorted(n for n in os.listdir(d)), ["games.jsonl", "run.json", "summary.json",
                                                             "trace.jsonl"])

        # A held summary.json on a fresh start: the run stops before a Model is loaded, with nothing moved.
        d = self.full(SPLIT, ["--proposer-calls", "3"])
        before = sorted(os.listdir(d))
        err = io.StringIO()
        with holding("summary.json"), mock.patch.object(team, "FakeBackend", fail), \
                mock.patch.object(games, "play_game", fail), contextlib.redirect_stderr(err):
            code = games.main(["--backend", "fake", "--team", SPLIT, "--limit", str(self.LIMIT), "--no-yardstick",
                               "--out", d])
        self.assertEqual(code, 1)
        self.assertIn("summary.json is open in another program", err.getvalue())
        self.assertEqual(sorted(os.listdir(d)), before)

        # A held summary.json while resuming with games left: the same.
        d = self.tmp()
        self.stopped(d, SPLIT, 3)
        with open(os.path.join(d, "summary.json"), "w", encoding="utf-8", newline="\n") as f:
            f.write("{}\n")
        err = io.StringIO()
        with holding("summary.json"), mock.patch.object(team, "FakeBackend", fail), \
                mock.patch.object(games, "play_game", fail), contextlib.redirect_stderr(err):
            code = games.main(["--backend", "fake", "--team", SPLIT, "--limit", str(self.LIMIT), "--no-yardstick",
                               "--out", d])
        self.assertEqual(code, 1)
        self.assertIn("summary.json is open in another program", err.getvalue())
        self.assertEqual(len(self.lines_in(d, "games.jsonl")), 3)
        # Once it is let go, the same command carries on.
        code, out = self.run_main(d, SPLIT)
        self.assertIn(f"kept 3 of {self.LIMIT}", out)
        self.assertSameRun(d, base)

    def test_each_game_draws_on_its_own(self):
        # The fake player draws from one generator: each game starts it again from the seed and the game id,
        # so game 4 is the same whether games 1 to 3 were played before it in this process or not.
        secrets = games.secrets_for("valid", 6)

        def play(part, first, **kw):
            fake = team.FakeBackend(WORLD, seed=5, player_valid=0.3)
            return games.play_games(part, VALID, fake, "player", first=first, **kw)

        whole = play(secrets, 1)
        tail = play(secrets[3:], 4)
        self.assertEqual([r["id"] for r in tail], ["g0004", "g0005", "g0006"])
        self.assertEqual([(r["turns"], r["guesses"]) for r in tail], [(r["turns"], r["guesses"]) for r in whole[3:]])
        with mock.patch.object(games, "fresh_draws", lambda *a: None):
            tail = play(secrets[3:], 4)
        self.assertNotEqual([r["turns"] for r in tail], [r["turns"] for r in whole[3:]])

    def test_settings_cover_adapters_code_and_words(self):
        with tempfile.TemporaryDirectory() as d:
            adapter = os.path.join(d, "adapter")
            os.makedirs(os.path.join(adapter, "sub"))
            for name in ("adapter_model.safetensors", os.path.join("sub", "x.json")):
                with open(os.path.join(adapter, name), "wb") as f:
                    f.write(b"one")
            secrets = games.secrets_for("valid", 4)

            def settings(**kw):
                args = dict(team_name=GOLD, backend="local", secrets_name="valid", limit=4, secrets=secrets,
                            formats={}, loop={"temperature": 1.0}, max_guesses=6, cache=True, mix=None,
                            adapters={"proposer": adapter, "referee": "base"})
                args.update(kw)
                return games.run_settings(**args)

            a = settings()
            self.assertEqual(a, settings())
            self.assertEqual(a["adapters"]["referee"], {"path": "base", "digest": None})
            self.assertEqual(set(a["code"]), set(games.CODE_FILES) | set(games.USED_CODE))
            self.assertIn("export.py", a["code"])  # the system prompt of every local call
            self.assertTrue(all(a["code"].values()) and all(a["words"].values()))
            with open(os.path.join(adapter, "sub", "x.json"), "wb") as f:
                f.write(b"two")
            self.assertEqual(games.settings_differ(a, settings()), ["adapters.proposer"])
            self.assertEqual(games.settings_differ(a, settings(secrets=secrets[::-1])), ["adapters.proposer",
                                                                                         "secret_order"])
            code_dir = os.path.join(d, "code")
            os.makedirs(code_dir)
            self.assertIn("code.games.py", games.settings_differ(a, settings(code_dir=code_dir)))

    def test_code_digest_counts_what_play_reaches(self):
        # train_local.py and export.py also hold training and row code. An edit there alone keeps a stopped run;
        # an edit to the prompt, the shapes or the decoding starts it fresh.
        with tempfile.TemporaryDirectory() as d:
            src = {}
            for name in games.USED_CODE:
                with open(os.path.join(HERE, name), encoding="utf-8") as f:
                    src[name] = f.read()

            def digests(name, old=None, new=None, count=1):
                text = src[name]
                if old is not None:
                    self.assertEqual(text.count(old), count, old)
                    text = text.replace(old, new)
                with open(os.path.join(d, name), "w", encoding="utf-8", newline="\n") as f:
                    f.write(text)
                return games.used_digest(os.path.join(d, name), games.USED_CODE[name])

            for name in games.USED_CODE:
                self.assertEqual(digests(name), games.used_digest(os.path.join(HERE, name), games.USED_CODE[name]))
            tl = digests("train_local.py")
            ex = digests("export.py")
            train_def = "def train(lm, examples, args, log, checkpoint=None, minutes=0.0, resume=False):\n"
            same = [("train_local.py", train_def, train_def + "    resume_from = None\n"),
                    ("train_local.py", "def main(argv=None):\n", "def main(argv=None):\n    started = 1\n"),
                    ("train_local.py", "def score_proposer(", "def _new_training_helper():\n    return 1\n\n\n"
                                                              "def score_proposer("),
                    ("train_local.py", "TRAIN_SEED = 7", "TRAIN_SEED = 8"),
                    ("train_local.py", "def rules(task, fmt):\n", "# a comment\ndef rules(task, fmt):\n"),
                    ("export.py", "def to_jsonl(rows):\n", "def to_jsonl(rows):\n    rows = list(rows)\n")]
            for name, old, new in same:
                self.assertEqual(digests(name, old, new), tl if name == "train_local.py" else ex, (name, new))
            changed = [("train_local.py", 'return export.instructions("board" if task == "player" else task, fmt)',
                        'return export.instructions(task, fmt)'),
                       ("train_local.py", "    def generate(self, task, prompts, adapter=None, temperature=0.0, "
                                          "seed=None, n=1):\n",
                        "    def generate(self, task, prompts, adapter=None, temperature=0.0, seed=None, n=1):\n"
                        "        n = n + 0\n"),
                       ("train_local.py", 'BASE = "Qwen/Qwen3.5-0.8B"', 'BASE = "Qwen/Qwen3.5-2B"'),
                       ("train_local.py", "def _decoded(shape, max_tokens=None):\n",
                        "def _decoded(shape, max_tokens=None):\n    max_tokens = max_tokens\n"),
                       ("export.py", "def instructions(task, fmt):\n",
                        "def instructions(task, fmt):\n    fmt = fmt.strip()\n")]
            for name, old, new in changed:
                self.assertNotEqual(digests(name, old, new), tl if name == "train_local.py" else ex, (name, new))

        # The roots are every name the play code takes from train_local; export is reached through rules.
        with open(os.path.join(HERE, "team.py"), encoding="utf-8") as f:
            used = set(re.findall(r"\b(?:train_local|self\.tl)\.(?!py\b)(\w+)", f.read()))
        self.assertEqual(used, set(games.USED_CODE["train_local.py"]))


# Fake Models noisy enough that every team gets stuck: made-up words on nearly every tight board.
FALLBACK_NOISE = ["--seed", "3", "--reader-acc", "0.9", "--referee-acc", "0.95", "--player-valid", "0.1",
                  "--proposer-q-wide", "0.5", "--proposer-q-tight", "0.3", "--proposer-nonword-wide", "0.3",
                  "--proposer-nonword-tight", "0.97"]
PLAYER_STUCK = dict(seed=4, player_valid=0.1, nonword_share=0.7, referee_acc=0.95)

# What games.py wrote and printed before --stuck-fallback existed: recorded with games.py at commit a99a3d0,
# from the runs test_flag_off_is_as_before makes (20 games a team, FALLBACK_NOISE; then PLAYER_STUCK through
# play_games), digested by digest_run and digest_records. Each digest leaves out the wall clock, the code digests
# of run.json and the fields that say the fallback was off. It stands for the games of the finished runs, which a
# run without the flag must still match: a change not meant to alter them must pass it as it is, and the fallback
# never records it again. Only a later change that alters on purpose what a run without the flag plays, writes or
# prints records it again, with its own code, and its commit message says what changed and that runs from before
# it no longer compare line for line:
#     python -I fiveletter/test_games.py --record-flag-off
# prints these digests for the games.py beside it, from the same runs the test makes.
BEFORE_FALLBACK = {
    "cli": {
        "player": {
            "games": "7bb0d61e239d64f9fea05ac2530ace5cab8beb980f10cf72b7423e4cf334e308",
            "trace": "52a0b184b28569512d7a1500a70f32b4cbf1dea5b9a5746e6766a9e2cac4a536",
            "summary": "e6bbd408128a26284dccf104ea7578e64bab5b0bb3318c37a681d75fe6965712",
            "printed": "538d5b065c6542402471afeae119c3619e47659cbf89cbc3b7bcfba91de419fa",
            "settings": "54f3b71c19c54cbab45355737f17b773a262ac2b67740cc12ae04145aaa2070b",
            "stuck": 10, "wins": 2},
        "player+referee": {
            "games": "e74d6d7f624e15273a6b1f8ab229b9290aeee7e25dececf609a07e87c683f8f2",
            "trace": "903d3ea7a73cbda05af15087cdbf72d3b743ab48a2093712d8b8e0d28dba5599",
            "summary": "bddecf7eefe308b51085bbfa7fbfb7218b5a3019810ddfd091efeb028d307569",
            "printed": "4dda92662136688b8df1f4bed7504af47e50e1e5b3a0fd88c740f11e12f1ad15",
            "settings": "498c7f42e546adb6bd074d17c0f39eca51c59f16f7ca7afcae822b3af295f293",
            "stuck": 11, "wins": 5},
        "proposer+referee": {
            "games": "4fc6889b53340817d36b9f7cf0821b2692e3560234411bc0cc084220f070de86",
            "trace": "881baf79f7180447664bc0fb33e7220d3bb764eeed3dbc8f283569836427478b",
            "summary": "11363766e4a2eaa37c9d6101910e202e70b7fe0bb4f81c3ab0e86d2835ff1cab",
            "printed": "9f31b6d3f58bc8ee1152bf3d006bfb032eae00dfa1778d656a80a3f2d83f3307",
            "settings": "56d825a34db3f0dc9467e773709aa7baf11088be3842c5d05f1a0551be3a7762",
            "stuck": 5, "wins": 14},
        "reader+proposer+referee": {
            "games": "f05b689e24ccf6a39084a064c5d24a2b8bc5ed7733b06ed481aaa1c8a8303244",
            "trace": "61771c2fe600fdc73001f14791daad498483e6112ec268e614d868edf887a589",
            "summary": "72406bf4f0ceb379d095c4264bfd499a28b398ae87c3ac1158ab473e4bcebc04",
            "printed": "95c724388215a040b57849b0d7a04e205c22b96f0e4d3f600dd147edf53fd79d",
            "settings": "48d6a1085a1ff65e70ac062a635e0ee13b195ca143d8bc2ef57b39dd4a70d818",
            "stuck": 5, "wins": 14},
    },
    "player_stuck": {
        "player": {
            "games": "75517e120161b00d6cba03cdcc21bda57121fbb2cc4bc342dbb03ec149769e84",
            "summary": "6803b788b8a4ea3997175b5be9840e6fc77426263038a33ed36e05bd4fe05fc4",
            "stuck": 6, "wins": 6},
        "player+referee": {
            "games": "15b897fd66a2310b1729fdf17aa31945ab68c788aee9efb5496e1a8fa9522aa3",
            "summary": "e005c12bac4ea0ce7d23b208cc0b86430aa425038c1df1448f698b0fd7e2609d",
            "stuck": 7, "wins": 9},
    },
}


def sha(x):
    if not isinstance(x, bytes):
        x = json.dumps(x, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(x).hexdigest()


def digest_run(d, printed):
    """What a run in folder d wrote and printed, without the wall clock and without the fallback's own new fields."""
    with open(os.path.join(d, "games.jsonl"), "rb") as f:
        lines = [{k: v for k, v in json.loads(x).items() if k != "seconds"} for x in f.read().splitlines()]
    with open(os.path.join(d, "trace.jsonl"), "rb") as f:
        trace = f.read()
    with open(os.path.join(d, "summary.json"), encoding="utf-8") as f:
        summary = json.load(f)
    with open(os.path.join(d, "run.json"), encoding="utf-8") as f:
        settings = json.load(f)["settings"]
    summary.pop("seconds_per_game")
    summary["run"].pop("seconds")
    summary.pop("stuck_fallback", None)
    summary["run"].pop("stuck_fallback", None)
    settings.pop("code")
    settings.pop("stuck_fallback", None)
    printed = [x for x in printed.splitlines() if not x.startswith("wrote ")]
    return {"games": sha(lines), "trace": sha(trace), "summary": sha(summary), "printed": sha(printed),
            "settings": sha(settings), "stuck": sum(r["stuck"] for r in lines), "wins": sum(r["won"] for r in lines)}


def digest_records(records, summary):
    lines = [{k: v for k, v in r.items() if k != "seconds"} for r in records]
    summary = dict(summary)
    summary.pop("seconds_per_game")
    summary.pop("stuck_fallback", None)
    return {"games": sha(lines), "summary": sha(summary), "stuck": sum(r["stuck"] for r in records),
            "wins": sum(r["won"] for r in records)}


class TestFallbackOff(RunFiles):
    """Without --stuck-fallback, games.py plays, writes and prints what it did before the fallback existed."""

    LIMIT = 20
    PLAYER_STUCK_TEAMS = ("player", "player+referee")

    def cli_run(self, team_name):
        """One whole run of the recording, without the flag: its folder and what it printed."""
        d = self.tmp()
        code, out = self.run_main(d, team_name, FALLBACK_NOISE)
        self.assertEqual(code, 0)
        return d, out

    def player_stuck(self, team_name, **kw):
        """The player teams' games of the recording, played through play_games, digested with their summary."""
        fake = team.FakeBackend(WORLD, **PLAYER_STUCK)
        secrets = games.secrets_for("valid", self.LIMIT)
        records = games.play_games(secrets, VALID, fake, team_name, cache={}, lex=LEX, **kw)
        return digest_records(records, games.summarize(records, team_name, secrets="valid", **kw))

    def record(self):
        """What BEFORE_FALLBACK holds, from the games.py beside this file."""
        return {"cli": {t: digest_run(*self.cli_run(t)) for t in games.STD_TEAMS},
                "player_stuck": {t: self.player_stuck(t) for t in self.PLAYER_STUCK_TEAMS}}

    def test_flag_off_is_as_before(self):
        for team_name in games.STD_TEAMS:
            d, out = self.cli_run(team_name)
            self.assertEqual(digest_run(d, out), BEFORE_FALLBACK["cli"][team_name], team_name)
            self.assertGreater(BEFORE_FALLBACK["cli"][team_name]["stuck"], 0)  # the recording holds stuck games
            # The only new fields: they say the fallback was off.
            with open(os.path.join(d, "summary.json"), encoding="utf-8") as f:
                summary = json.load(f)
            with open(os.path.join(d, "run.json"), encoding="utf-8") as f:
                settings = json.load(f)["settings"]
            self.assertIsNone(summary["stuck_fallback"])
            self.assertIs(summary["run"]["stuck_fallback"], False)
            self.assertIs(settings["stuck_fallback"], False)
            self.assertNotIn(games.FALLBACK, summary["turns"]["played_by_how"])
            self.assertEqual(list(summary["failures"]), list(games.FAILURES))
            self.assertNotIn("stuck fallback", out)
        for team_name in self.PLAYER_STUCK_TEAMS:
            for kw in ({}, {"stuck_fallback": False}):
                self.assertEqual(self.player_stuck(team_name, **kw), BEFORE_FALLBACK["player_stuck"][team_name],
                                 (team_name, kw))

    def test_the_recorder_makes_the_recording(self):
        # --record-flag-off prints what BEFORE_FALLBACK holds, so the digests can be checked and made again.
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            record_flag_off()
        self.assertEqual(json.loads(out.getvalue()), BEFORE_FALLBACK)


class TestFallbackRuns(RunFiles):
    """--stuck-fallback in whole runs: recorded in run.json and the summary, and kept across a stop."""

    LIMIT = 12
    ON = ["--stuck-fallback", *FALLBACK_NOISE]

    def test_the_run_records_the_flag(self):
        d = self.tmp()
        code, out = self.run_main(d, SPLIT, self.ON)
        self.assertEqual(code, 0)
        with open(os.path.join(d, "summary.json"), encoding="utf-8") as f:
            summary = json.load(f)
        with open(os.path.join(d, "run.json"), encoding="utf-8") as f:
            settings = json.load(f)["settings"]
        self.assertIs(settings["stuck_fallback"], True)
        self.assertIs(summary["run"]["stuck_fallback"], True)
        fb = summary["stuck_fallback"]
        self.assertGreater(fb["turns"], 0)
        self.assertEqual(summary["turns"]["played_by_how"][games.FALLBACK], fb["turns"])
        self.assertIn("stuck fallback: " + json.dumps(fb) + "\n", out)
        self.assertEqual(summary["failure_meaning"], {**games.FALLBACK_FAILURES, **games.FAILURES})

    def test_the_flag_is_in_the_fingerprint(self):
        secrets = games.secrets_for("valid", 4)

        def settings(on):
            loop = {"temperature": 1.0, "stuck_fallback": on}
            return games.run_settings(SPLIT, "fake", "valid", 4, secrets, {}, loop, 6, True, None, fake={"seed": 0})

        self.assertEqual(games.settings_differ(settings(False), settings(True)), ["stuck_fallback"])

        # A run stopped with the flag never resumes without it, nor the other way round: it starts fresh.
        off = self.read(self.full(SPLIT, FALLBACK_NOISE))
        on = self.read(self.full(SPLIT, self.ON))
        self.assertNotEqual(off[0], on[0])
        for first, then, base in ((self.ON, FALLBACK_NOISE, off), (FALLBACK_NOISE, self.ON, on)):
            d = self.tmp()
            self.stopped(d, SPLIT, 3, first)
            code, out = self.run_main(d, SPLIT, then)
            self.assertTrue(out.startswith("starting fresh (run.json differs from these settings in "
                                           "stuck_fallback); "), out)
            self.assertSameRun(d, base)

    def test_a_stopped_run_with_the_fallback_plays_the_same_games(self):
        # The run stops while the first game with a fallback turn is being scored, so that game is played again
        # from its start in the next session.
        for team_name in (SPLIT, GOLD, "player+referee"):
            base_dir = self.full(team_name, self.ON)
            base = self.read(base_dir)
            at = [i for i, r in enumerate(base[0]) if any(t["how"] == games.FALLBACK for t in r["turns"])]
            self.assertTrue(at, team_name)
            k = at[0]
            self.assertGreater(k, 0, team_name)
            d = self.tmp()
            self.stopped(d, team_name, k, self.ON)
            self.assertEqual(len(self.lines_in(d, "games.jsonl")), k)
            code, out = self.run_main(d, team_name, self.ON)
            self.assertEqual(code, 0)
            self.assertIn(f"resuming (session 2): kept {k} of {self.LIMIT} games from earlier sessions", out)
            self.assertSameRun(d, base)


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


def record_flag_off():
    """Print what BEFORE_FALLBACK holds, made from the games.py beside this file with the fake Models only."""
    if "WORLD" not in globals():
        setUpModule()
    recorder = TestFallbackOff("test_flag_off_is_as_before")
    recorder.setUp()
    try:
        print(json.dumps(recorder.record(), indent=1))
    finally:
        recorder.doCleanups()


if __name__ == "__main__":
    if sys.argv[1:] == ["--record-flag-off"]:
        record_flag_off()
    else:
        unittest.main()
