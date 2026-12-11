"""Tests for the loop fixes in games.py: --fallback-referee, --stuck-calls and --sample-seed.

    python -I -m unittest discover -s fiveletter -p "test_loop_fixes.py"

Everything runs on the CPU with fake or scripted backends, in the style of
test_games.py, whose fakes and rule guard it borrows; no model is loaded and
torch is never imported. Each flag is off by default, and with it off a run
plays, records and sums up exactly what it did without it.
"""

import contextlib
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

import games  # noqa: E402
import team  # noqa: E402
import test_games as tg  # noqa: E402  (its TestCase classes are reached as tg.X, so they are not collected again)
from test_games import Doors, Scripted, split_backends  # noqa: E402

SPLIT = tg.SPLIT
STUCK = ["z z z z z"] * 6  # six Proposer calls with no word the game accepts
FR = {"stuck_fallback": True, "fallback_referee": True}
# Fake Models noisy enough that turns fail to pass, get stuck and fall back (test_games.py's NOISY_FALLBACK).
NOISY = dict(seed=7, reader_acc=0.8, referee_acc=0.97, player_valid=0.1, nonword_share=0.7, proposer_q_wide=0.3,
             proposer_q_tight=0.2, proposer_nonword_wide=0.3, proposer_nonword_tight=0.97)
ALL_ON = {"stuck_fallback": True, "fallback_referee": True, "stuck_calls": 4, "sample_seed": 11}


def setUpModule():
    tg.setUpModule()
    global WORLD, VALID, LEX
    WORLD, VALID, LEX = tg.WORLD, tg.VALID, tg.LEX


def split_game(answers, max_guesses=6, **loop):
    """One scripted game of the split team on globe, with the gold Reader and a perfect referee."""
    backends, proposer = split_backends(answers)
    host = games.Game("globe", VALID, max_guesses)
    trace = team.Trace()
    trace.context = {"game": "g0001", "turn": None}
    r = games.play_game(host, backends, SPLIT, trace=trace, cache={}, **loop)
    return r, host, trace, proposer


def offers_of(turn):
    """(word, accepted, passed, call, known_from_turn) for each offer of a turn."""
    return [(o["word"], o["accepted"], o["passed"], o["call"], o.get("known_from_turn")) for o in turn["offers"]]


def referee_lines(trace, turn):
    return [x for x in trace.move if x["task"] == "referee" and x["turn"] == turn]


def noisy_games(team_name, n=30, **loop):
    """n noisy fake games, scored; a fresh fake backend each time."""
    fake = team.FakeBackend(WORLD, **NOISY)
    return games.play_games(games.secrets_for("valid", n), VALID, fake, team_name, cache={}, lex=LEX, **loop)


def without_clock(records):
    return [{k: v for k, v in r.items() if k != "seconds"} for r in records]


def without_seeds(records):
    """Each game's turns with the seed taken out of every call: what the Models wrote and the game said."""
    return [[{**t, "calls": [{k: v for k, v in c.items() if k != "seed"} for c in t["calls"]]} for t in r["turns"]]
            for r in records]


def fallback_referee_from(records):
    """The summary's fallback_referee section, counted again from the records alone."""
    ran = [t for r in records for t in r["turns"] if "fallback_referee" in t]
    known = [o for t in ran for o in t["offers"] if "known_from_turn" in o]
    passed = [t for t in ran if t["how"] == games.FALLBACK_PASSED]
    hit = [r for r in records if any(t["how"] == games.FALLBACK_PASSED for t in r["turns"])]
    return {"turns": len(ran), "turns_passed": len(passed), "turns_passed_fit": sum(1 for t in passed if t["fit"]),
            "referee_calls": sum(len(o["referee"]) for o in known),
            "cap_reached": sum(1 for t in ran if t["fallback_referee"]["cap_reached"]),
            "offers": len(known), "refused": sum(1 for o in known if not o["accepted"]), "games": len(hit),
            "won": sum(1 for r in hit if r["won"]), "stuck": sum(1 for r in hit if not r["won"] and r["stuck"]),
            "lost_after_max": sum(1 for r in hit if not r["won"] and not r["stuck"])}


def summary_of(records, team_name, loop):
    s = games.summarize(records, team_name, secrets="valid", **games.summary_flags(loop))
    s.pop("seconds_per_game")
    return s


class TestFlagsOff(unittest.TestCase):
    """With each new flag off, the games, their records and the summary are those of a call without it."""

    def test_off_is_the_same_as_absent(self):
        off = {"fallback_referee": False, "stuck_calls": 0, "sample_seed": None}
        for team_name in games.STD_TEAMS:
            for base in ({}, {"stuck_fallback": True}):
                a = noisy_games(team_name, 20, **base)
                b = noisy_games(team_name, 20, **base, **off)
                self.assertEqual(without_clock(a), without_clock(b), (team_name, base))
                self.assertEqual(summary_of(a, team_name, base), summary_of(b, team_name, {**base, **off}))
                s = summary_of(b, team_name, {**base, **off})
                self.assertNotIn("fallback_referee", s)
                self.assertNotIn("stuck_calls", s)
                self.assertNotIn(games.FALLBACK_PASSED, s["turns"]["played_by_how"])
                for r in b:
                    for t in r["turns"]:
                        self.assertNotIn("fallback_referee", t)
                        self.assertTrue(all("known_from_turn" not in o for o in t["offers"]))
                        self.assertTrue(all("new_word" not in c and "wrote_secret" not in c for c in t["calls"]))
                        # Without --sample-seed the sampled calls are seeded 1, 2, ... on every turn, as before.
                        self.assertEqual([c["seed"] for c in t["calls"]], [None] + list(range(1, len(t["calls"]))))

    def test_summaries_refuse_games_played_with_a_flag(self):
        records = noisy_games(SPLIT, 20, **ALL_ON)
        self.assertTrue(any("fallback_referee" in t for r in records for t in r["turns"]))
        with self.assertRaises(ValueError):
            games.summarize(records, SPLIT, stuck_fallback=True, stuck_calls=4)
        with self.assertRaises(ValueError):
            games.summarize(records, SPLIT, stuck_fallback=True, fallback_referee=True)

    def test_play_game_refusals(self):
        backends, _ = split_backends([])
        host = games.Game("globe", VALID)
        for team_name, kw in ((SPLIT, {"fallback_referee": True}),
                              ("player", {"stuck_fallback": True, "fallback_referee": True}),
                              (SPLIT, {**FR, "fallback_referee_cap": 0}),
                              (SPLIT, {"stuck_calls": -1}),
                              ("player+referee", {"stuck_calls": 2}),
                              (SPLIT, {"sample_seed": 3})):
            with self.assertRaises(ValueError, msg=(team_name, kw)):
                games.play_game(host, backends, team_name, **kw)
        self.assertEqual(host.guesses_used, 0)


class TestFallbackReferee(unittest.TestCase):
    """--fallback-referee: before a word is played unchecked, the earlier words go to the referee on this board."""

    def test_plays_an_earlier_word_the_referee_passes(self):
        answers = ["l u n a r, c r a n e, o l i v e"] + STUCK + ["g l o b e"]
        r, host, trace, proposer = split_game(answers, **FR)
        # Turn 2 is stuck. Turn 1 listed crane and olive after lunar passed, so neither was offered. crane fails
        # the referee on lunar (00111, the board shows 10000); olive passes and is played. It fits, and the game
        # goes on to win.
        self.assertEqual([t["how"] for t in r["turns"]], ["passed", games.FALLBACK_PASSED, "passed"])
        t = r["turns"][1]
        self.assertEqual(offers_of(t), [("zzzzz", False, None, 1, None), ("crane", True, False, None, 1),
                                        ("olive", True, True, None, 1)])
        self.assertEqual(t["fallback_referee"], {"words": ["crane", "olive"], "referee_calls": 2, "cap": 16,
                                                 "cap_reached": False, "passed": "olive"})
        self.assertEqual(len(referee_lines(trace, 2)), 2)
        self.assertEqual(host.history(), [["lunar", "10000"], ["olive", "12002"], ["globe", "22222"]])
        self.assertTrue(host.won)
        self.assertEqual((len(proposer.asked), proposer.answers), (len(answers), []))  # no Model call of its own

        # Without the flag, the stuck fallback plays crane, the first earlier word the game accepts, unchecked.
        off, off_host, _, _ = split_game(answers[:-1], stuck_fallback=True)
        self.assertEqual((off["turns"][1]["played"], off["turns"][1]["how"]), ("crane", games.FALLBACK))

    def test_on_a_first_accepted_turn(self):
        # Turn 2: the game accepts slate, the referee fails it (10010), and nothing else is written: without the
        # flag slate is played as first_accepted. With it, olive from turn 1 passes and is played instead.
        answers = ["l u n a r, c r a n e, o l i v e"] + ["s l a t e"] * 6
        off, _, _, _ = split_game(answers, max_guesses=2, stuck_fallback=True)
        on, host, _, _ = split_game(answers, max_guesses=2, **FR)
        self.assertEqual((off["turns"][1]["played"], off["turns"][1]["how"]), ("slate", "first_accepted"))
        self.assertEqual((on["turns"][1]["played"], on["turns"][1]["how"]), ("olive", games.FALLBACK_PASSED))
        self.assertEqual(on["turns"][1]["calls"], off["turns"][1]["calls"])
        self.assertEqual(offers_of(on["turns"][1])[-2:], [("crane", True, False, None, 1),
                                                         ("olive", True, True, None, 1)])

    def test_when_none_passes_the_turn_goes_on_as_without_it(self):
        answers = ["l u n a r, c r a n e"] + STUCK + ["g l o b e"]
        on, host, trace, _ = split_game(answers, **FR)
        off, off_host, off_trace, _ = split_game(answers, stuck_fallback=True)
        self.assertEqual(host.history(), off_host.history())
        self.assertEqual([(t["played"], t["how"], t["marks"]) for t in on["turns"]],
                         [(t["played"], t["how"], t["marks"]) for t in off["turns"]])
        self.assertEqual(on["turns"][1]["how"], games.FALLBACK)
        self.assertEqual(on["turns"][1]["fallback_referee"]["passed"], None)
        # The only new calls are the referee's on crane; the Models' other calls are the same, in the same order.
        self.assertEqual([x for x in on["turns"][1]["offers"] if "known_from_turn" not in x], off["turns"][1]["offers"])
        self.assertEqual(len(referee_lines(trace, 2)), len(referee_lines(off_trace, 2)) + 1)
        strip = [(x["task"], x["input"]) for x in trace.move if x["task"] != "referee"]
        self.assertEqual(strip, [(x["task"], x["input"]) for x in off_trace.move if x["task"] != "referee"])

    def test_the_cap_holds(self):
        # Board: lunar 10000, olive 12002. Turn 3 is stuck. crane fails on olive (1 call). alone passes olive
        # (12002) and would then fail on lunar, but with a cap of 2 its check is cut short: it does not pass.
        answers = ["l u n a r, c r a n e, a l o n e, w h o l e", "o l i v e"] + STUCK
        r, host, trace, _ = split_game(answers, **FR, fallback_referee_cap=2)
        t = r["turns"][2]
        self.assertEqual(t["fallback_referee"], {"words": ["crane", "alone"], "referee_calls": 2, "cap": 2,
                                                 "cap_reached": True, "passed": None})
        self.assertEqual(offers_of(t)[1:3], [("crane", True, False, None, 1), ("alone", True, None, None, 1)])
        self.assertEqual(t["offers"][2]["why"], "the referee call cap was reached before guess 1")
        self.assertNotIn("whole", [o["word"] for o in t["offers"] if "known_from_turn" in o])
        self.assertEqual(len(referee_lines(trace, 3)), 2)
        self.assertEqual((t["played"], t["how"]), ("crane", games.FALLBACK))  # then the stuck fallback, as before
        # With the default cap alone is checked in full and fails on lunar; whole fails too.
        r, _, trace, _ = split_game(answers, **FR)
        self.assertEqual(r["turns"][2]["fallback_referee"]["referee_calls"], 4)
        self.assertEqual(r["turns"][2]["fallback_referee"]["words"], ["crane", "alone", "whole"])

    def test_newest_turn_first(self):
        # Turns 1 and 2 each listed a word after the one that passed: close (turn 1) and slope (turn 2). Both fit
        # the board lunar 10000, olive 12002. Turn 3 is stuck; slope, from the newer turn, is checked and played.
        answers = ["l u n a r, c l o s e", "o l i v e, s l o p e"] + STUCK
        r, host, trace, _ = split_game(answers, max_guesses=3, **FR)
        t = r["turns"][2]
        self.assertEqual((t["played"], t["how"]), ("slope", games.FALLBACK_PASSED))
        self.assertEqual(offers_of(t)[1:], [("slope", True, True, None, 2)])
        self.assertEqual(t["fallback_referee"]["words"], ["slope"])
        self.assertEqual(host.history()[:2], [["lunar", "10000"], ["olive", "12002"]])

    def test_a_word_the_referee_failed_is_not_asked_again(self):
        # Turn 2: crane is accepted and fails the referee on lunar; olive passes and is played. On stuck turn 3
        # the earlier words are crane (failed), olive and lunar (on the board): none goes to the referee again.
        answers = ["l u n a r", "c r a n e, o l i v e"] + STUCK
        r, _, trace, _ = split_game(answers, max_guesses=3, **FR)
        self.assertEqual(offers_of(r["turns"][1])[0], ("crane", True, False, 1, None))
        t = r["turns"][2]
        self.assertEqual(t["fallback_referee"], {"words": [], "referee_calls": 0, "cap": 16, "cap_reached": False,
                                                 "passed": None})
        self.assertEqual([o for o in t["offers"] if "known_from_turn" in o], [])
        self.assertEqual(referee_lines(trace, 3), [])
        # Then the stuck fallback, as without the flag: it reads no referee answer and plays crane.
        self.assertEqual((t["played"], t["how"]), ("crane", games.FALLBACK))

    def test_noisy_runs_keep_the_cap_and_count_every_call(self):
        for cap in (1, 3, games.FALLBACK_REFEREE_CAP):
            records = noisy_games(SPLIT, 30, **FR, fallback_referee_cap=cap)
            ran = [t for r in records for t in r["turns"] if "fallback_referee" in t]
            self.assertTrue(ran, cap)
            for t in ran:
                known = t["fallback_referee"]
                self.assertLessEqual(known["referee_calls"], cap)
                self.assertEqual(known["referee_calls"],
                                 sum(len(o["referee"]) for o in t["offers"] if "known_from_turn" in o))
                self.assertEqual(t["how"] == games.FALLBACK_PASSED, known["passed"] is not None)
            # The summary's section, worked out again from the records.
            s = games.summarize(records, SPLIT, stuck_fallback=True, fallback_referee=True)
            self.assertEqual(s["fallback_referee"], fallback_referee_from(records))
            if cap == 1:
                self.assertGreater(s["fallback_referee"]["cap_reached"], 0)

    def test_never_plays_a_word_the_referee_fails(self):
        records = noisy_games(SPLIT, 40, **FR)
        passed = [t for r in records for t in r["turns"] if t["how"] == games.FALLBACK_PASSED]
        self.assertTrue(passed)
        for t in passed:
            last = [o for o in t["offers"] if "known_from_turn" in o][-1]
            self.assertEqual((last["word"], last["passed"]), (t["played"], True))
        # The summary's section agrees with the records, on a run where some games with such a turn are lost.
        fake = team.FakeBackend(WORLD, **{**NOISY, "referee_acc": 0.9})
        lossy = games.play_games(games.secrets_for("valid", 60), VALID, fake, SPLIT, cache={}, lex=LEX,
                                 **FR, sample_seed=3)
        for rs in (records, lossy):
            self.assertEqual(games.summarize(rs, SPLIT, stuck_fallback=True, fallback_referee=True)["fallback_referee"],
                             fallback_referee_from(rs))
        fr = fallback_referee_from(lossy)
        self.assertTrue(fr["won"] and fr["refused"] and fr["lost_after_max"] + fr["stuck"], fr)
        # With a referee that is always right, every word it passes fits the board.
        fake = team.FakeBackend(WORLD, **{**NOISY, "referee_acc": 1.0})
        records = games.play_games(games.secrets_for("valid", 40), VALID, fake, SPLIT, cache={}, lex=LEX, **FR)
        passed = [t for r in records for t in r["turns"] if t["how"] == games.FALLBACK_PASSED]
        self.assertTrue(passed)
        self.assertTrue(all(t["fit"] for t in passed))
        s = games.summarize(records, SPLIT, stuck_fallback=True, fallback_referee=True)
        fr = s["fallback_referee"]
        self.assertEqual((fr["turns_passed"], fr["turns_passed_fit"]), (len(passed), len(passed)))
        self.assertEqual(fr["won"] + fr["lost_after_max"] + fr["stuck"], fr["games"])
        self.assertEqual(s["turns"]["played_by_how"][games.FALLBACK_PASSED], fr["turns_passed"])
        self.assertEqual(s["turns"]["played"], sum(s["turns"]["played_by_how"].values()))

    def test_its_wrong_passes_count_as_the_referees(self):
        # Turn 1 plays lunar (10000) and lists crane after it; turn 2 is stuck. The referee wrongly says crane
        # would show 10000 on lunar (it shows 00111), so crane is played with fallback_passed and does not fit.
        # turns.referee_passed_unfit counts that wrong pass with the turns' own.
        backends = {"reader": tg.GoldReader(), "proposer": Scripted(["l u n a r, c r a n e"] + STUCK),
                    "referee": Scripted(["10000"])}
        records = games.play_games(["globe"], VALID, backends, SPLIT, cache={}, lex=LEX, max_guesses=2, **FR)
        t = records[0]["turns"][1]
        self.assertEqual((t["played"], t["how"], t["fit"]), ("crane", games.FALLBACK_PASSED, False))
        s = games.summarize(records, SPLIT, max_guesses=2, stuck_fallback=True, fallback_referee=True)
        self.assertEqual(s["turns"]["referee_passed_unfit"], 1)
        self.assertEqual((s["fallback_referee"]["turns_passed"], s["fallback_referee"]["turns_passed_fit"]), (1, 0))

    def test_its_words_are_the_models_own(self):
        # By construction: it takes the board, the board's words and the turn, and no list of words.
        code = next(c for c in games.play_game.__code__.co_consts
                    if getattr(c, "co_name", None) == "checked_fallback")
        self.assertEqual(code.co_varnames[:code.co_argcount], ("board", "on_board", "turn"))
        # In the record: every word it offered was written by a Model on the turn it names, and the game alone
        # said which were words.
        for team_name in ("player+referee", SPLIT, tg.GOLD):
            for r in noisy_games(team_name, 30, **(ALL_ON if team_name != "player+referee" else FR)):
                for t in r["turns"]:
                    for o in t["offers"]:
                        if "known_from_turn" in o:
                            src = r["turns"][o["known_from_turn"] - 1]
                            self.assertLess(src["turn"], t["turn"])
                            self.assertIn(o["word"], [w for c in src["calls"] for w in c["words"]]
                                          + [x["word"] for x in src["offers"]])


class TestStuckCalls(unittest.TestCase):
    """--stuck-calls: more Proposer calls on a turn where nothing passed, each a fresh draw."""

    def test_more_calls_only_where_nothing_passed_and_a_stop_on_a_pass(self):
        answers = ["l u n a r", "z z z z z", "q q q q q", "x x x x x", "g l o b e", "never asked"]
        r, host, _, proposer = split_game(answers, proposer_calls=2, stuck_calls=3)
        self.assertTrue(host.won)
        self.assertEqual([[c["n"] for c in t["calls"]] for t in r["turns"]], [[1], [1, 2, 3, 4]])
        self.assertEqual([(a[2], a[3]) for a in proposer.asked], [(0.0, None), (0.0, None), (1.0, 1), (1.0, 2),
                                                                  (1.0, 3)])
        self.assertEqual(proposer.answers, ["never asked"])
        self.assertEqual([(c["new_word"], c["accepted_word"], c["passed_word"]) for c in r["turns"][1]["calls"]],
                         [(True, False, False), (True, False, False), (True, False, False), (True, True, True)])
        record = {"won": True, "stuck": False, "turns": r["turns"], "calls": []}
        games.score_game(record, "globe", LEX, SPLIT)
        self.assertEqual([c["wrote_secret"] for c in r["turns"][1]["calls"]], [False, False, False, True])
        # Without the flag the same turn ends stuck after its two calls.
        off, _, _, _ = split_game(answers, proposer_calls=2)
        self.assertTrue(off["stuck"])
        self.assertEqual(len(off["turns"][1]["calls"]), 2)

    def test_a_call_that_writes_nothing_new(self):
        answers = ["l u n a r", "c r a n e", "c r a n e", "c r a n e"]
        r, _, _, _ = split_game(answers, max_guesses=2, proposer_calls=2, stuck_calls=1)
        calls = r["turns"][1]["calls"]
        self.assertEqual([(c["new_word"], c["accepted_word"], c["passed_word"]) for c in calls],
                         [(True, True, False), (False, False, False), (False, False, False)])
        self.assertEqual((r["turns"][1]["played"], r["turns"][1]["how"]), ("crane", "first_accepted"))

    def test_never_the_same_greedy_question_twice_and_fresh_seeds(self):
        # This pins the call order that makes it so: only call 1 of a turn is greedy, and no two calls of a turn
        # share a seed. A later change that made another call greedy, or gave two calls one seed, fails here.
        for loop in ({"stuck_calls": 6}, ALL_ON):
            for r in noisy_games(SPLIT, 30, **loop):
                for t in r["turns"]:
                    seen = []
                    for c in t["calls"]:
                        if c["input"] in [x["input"] for x in seen]:
                            self.assertFalse(c["cached"])
                            self.assertGreater(c["temperature"], 0)
                        self.assertNotIn((c["input"], c["seed"]), [(x["input"], x["seed"]) for x in seen])
                        seen.append(c)
                    self.assertEqual([c["n"] for c in t["calls"] if c["temperature"] == 0], [1])
                    seeds = [c["seed"] for c in t["calls"][1:]]
                    self.assertNotIn(None, seeds)
                    self.assertEqual(len(set(seeds)), len(seeds))

    def test_the_table_adds_up(self):
        loop = {"proposer_calls": 6, "stuck_calls": 6, "stuck_fallback": True}
        records = noisy_games(SPLIT, 40, **loop)
        s = games.summarize(records, SPLIT, **games.summary_flags(loop))
        sc = s["stuck_calls"]
        table = sc["by_call"]
        self.assertEqual(list(table), [str(k) for k in range(1, 13)])
        calls = [c for r in records for t in r["turns"] for c in t["calls"]]
        self.assertEqual(sum(x["calls"] for x in table.values()), len(calls))
        self.assertEqual(sum(table[str(k)]["calls"] for k in range(7, 13)), sc["calls"])
        self.assertGreater(sc["calls"], 0)
        extra = [t for r in records for t in r["turns"] if len(t["calls"]) > 6]  # the turns that made a stuck call
        self.assertEqual((sc["turns"], sc["turns_passed"]),
                         (len(extra), sum(1 for t in extra if t["how"] == "passed")))
        self.assertGreater(sc["turns_passed"], 0)
        self.assertEqual(sc["turns_passed"], sum(table[str(k)]["passed_word"] for k in range(7, 13)))
        self.assertEqual(sum(x["passed_word"] for x in table.values()),
                         sum(1 for r in records for t in r["turns"] if t["how"] == "passed"))
        for k, x in table.items():
            mine = [c for c in calls if str(c["n"]) == k]
            self.assertEqual(x["calls"], len(mine), k)
            for key in ("new_word", "accepted_word", "passed_word", "wrote_secret"):
                self.assertEqual(x[key], sum(c[key] for c in mine), (k, key))  # the record and the table agree
                self.assertEqual(x[key + "_share"], round(x[key] / x["calls"], 4) if x["calls"] else None)
            self.assertLessEqual(x["calls"], table["1"]["calls"])
        # Calls past the sixth come only on turns where nothing passed in the first six.
        for r in records:
            for t in r["turns"]:
                if len(t["calls"]) > 6:
                    self.assertFalse(any(c["passed_word"] for c in t["calls"][:6]))
        # calls_by_number reads any run's games, also one played without the flag.
        plain = noisy_games(SPLIT, 10)
        table = games.calls_by_number(plain, 6)
        self.assertEqual(sum(x["calls"] for x in table.values()),
                         sum(len(t["calls"]) for r in plain for t in r["turns"]))


class TestSampleSeed(unittest.TestCase):
    """--sample-seed: the same seed and settings make the same sampled calls; another seed makes others."""

    def test_the_same_seed_gives_the_same_games(self):
        for team_name in (SPLIT, "player+referee"):
            loop = {"sample_seed": 5, **({"stuck_calls": 3} if team_name == SPLIT else {})}
            a = noisy_games(team_name, 20, **loop)
            b = noisy_games(team_name, 20, **loop)
            c = noisy_games(team_name, 20, **{**loop, "sample_seed": 6})
            self.assertEqual(without_clock(a), without_clock(b), team_name)
            # Another seed changes what the Models write, not only the seed numbers in the record: the fake
            # Proposer draws by each call's seed, and the fake player's generator is reseeded from S each game.
            self.assertNotEqual(without_seeds(a), without_seeds(c), team_name)
            def sampled_raws(records):
                return [[x["raw"] for t in r["turns"] for x in t["calls"] if x["seed"] is not None] for r in records]

            self.assertNotEqual(sampled_raws(a), sampled_raws(c), team_name)
            seeds = [x["seed"] for r in a for t in r["turns"] for x in t["calls"] if x["seed"] is not None]
            self.assertTrue(seeds)
            self.assertTrue(all(1 <= s <= games.SEED_MOD for s in seeds))
            self.assertGreater(len(set(seeds)), len(seeds) // 2)  # mixed per game and turn, not 1, 2, ... each turn
            # Each call's record and its trace line carry the same seed.
            for r in a:
                calls = [x for t in r["turns"] for x in t["calls"]]
                lines = [x for x in r["calls"] if x["task"] in ("proposer", "player") and not x["cached"]]
                self.assertEqual([x["seed"] for x in calls if not x["cached"]], [x["seed"] for x in lines])

    def test_a_game_depends_only_on_its_place(self):
        secrets = games.secrets_for("valid", 6)
        loop = {"sample_seed": 9, "stuck_calls": 2}
        whole = games.play_games(secrets, VALID, team.FakeBackend(WORLD, **NOISY), SPLIT, **loop)
        tail = games.play_games(secrets[3:], VALID, team.FakeBackend(WORLD, **NOISY), SPLIT, first=4, **loop)
        self.assertEqual([r["turns"] for r in tail], [r["turns"] for r in whole[3:]])

    def test_the_endpoint_is_sent_each_seed(self):
        sent = []

        def post(self, body):
            sent.append(body)
            return {"choices": [{"message": {"content": "c r a n e"}}], "usage": {}}

        with mock.patch.dict(os.environ, {"FIVELETTER_TEST_KEY": "not-a-key"}), \
                mock.patch.object(team.EndpointBackend, "post", post):
            endpoint = team.EndpointBackend("http://localhost:1/v1", {"proposer": "p"}, "FIVELETTER_TEST_KEY")
            backends = {"reader": tg.GoldReader(), "proposer": endpoint, "referee": tg.perfect_referee()}
            host = games.Game("globe", VALID, 2)
            r = games.play_game(host, backends, SPLIT, cache={}, sample_seed=4, position=1)
        calls = [c for t in r["turns"] for c in t["calls"]]
        self.assertEqual([b.get("seed") for b in sent], [c["seed"] for c in calls if not c["cached"]])
        self.assertTrue(any(b.get("seed", 0) > 6 for b in sent))


class TestRuns(tg.RunFiles):
    """The flags in whole runs: in run.json and the summary only when on, and printed."""

    LIMIT = 10
    NOISE = tg.FALLBACK_NOISE

    def read_files(self, d):
        with open(os.path.join(d, "summary.json"), encoding="utf-8") as f:
            summary = json.load(f)
        with open(os.path.join(d, "run.json"), encoding="utf-8") as f:
            settings = json.load(f)["settings"]
        return summary, settings

    def test_on_in_the_files_and_printed(self):
        d = self.tmp()
        code, out = self.run_main(d, SPLIT, ["--stuck-fallback", "--fallback-referee", "--stuck-calls", "4",
                                             "--sample-seed", "21", *self.NOISE])
        self.assertEqual(code, 0)
        summary, settings = self.read_files(d)
        for where in (settings, summary["run"]):
            self.assertEqual((where["fallback_referee"], where["stuck_calls"], where["sample_seed"]), (True, 4, 21))
        self.assertIn(games.FALLBACK_PASSED, summary["turns"]["played_by_how"])
        self.assertEqual(list(summary["stuck_calls"]["by_call"]), [str(k) for k in range(1, 11)])
        self.assertIn("fallback referee: " + json.dumps(summary["fallback_referee"]) + "\n", out)
        self.assertIn("by call: n calls new accepted passed secret\n", out)
        # The same command again resumes nothing and plays nothing new; another seed starts fresh.
        code, out = self.run_main(d, SPLIT, ["--stuck-fallback", "--fallback-referee", "--stuck-calls", "4",
                                             "--sample-seed", "22", *self.NOISE])
        self.assertTrue(out.startswith("starting fresh (run.json differs from these settings in sample_seed); "),
                        out)

    def test_off_leaves_no_trace_in_the_files(self):
        d = self.tmp()
        code, out = self.run_main(d, SPLIT, self.NOISE)
        summary, settings = self.read_files(d)
        for k in ("fallback_referee", "stuck_calls", "sample_seed"):
            self.assertNotIn(k, settings)
            self.assertNotIn(k, summary["run"])
            self.assertNotIn(k, summary)
        self.assertNotIn("fallback referee", out)
        self.assertNotIn("stuck calls", out)

    def test_refusals(self):
        for team_name, args in ((SPLIT, ["--fallback-referee"]),
                                ("player", ["--fallback-referee", "--stuck-fallback"]),
                                (SPLIT, ["--stuck-calls", "-1"]),
                                ("player+referee", ["--stuck-calls", "2"])):
            with self.assertRaises(SystemExit, msg=args):
                self.run_main(self.tmp(), team_name, args)
        self.assertNotIn("torch", sys.modules)


class TestCoreRuleWithTheFlags(unittest.TestCase):
    """Played again with every rule function failing, every word list closed and each game behind its four doors."""

    def test_replay_with_rules_forbidden(self):
        secrets = games.secrets_for("valid", 25)
        guard = tg.TestCoreRule("test_gold_line")
        for team_name in (SPLIT, "player+referee"):
            loop = ALL_ON if team_name == SPLIT else {**FR, "sample_seed": 11}
            fake = team.FakeBackend(WORLD, **NOISY)
            book, real = {}, fake.calls

            def calls(task, fmt, text, temperature, seeds, fake=fake, book=book, real=real):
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
            played = [games.play_game(games.Game(s, VALID), fake, team_name, cache=cache, position=i, **loop)
                      for i, s in enumerate(secrets, 1)]
            hows = [t["how"] for r in played for t in r["turns"]]
            # The player team asks the referee too, but never has a word to pass: each word it wrote was offered,
            # then refused, failed or played. The split team does pass earlier words.
            self.assertEqual(games.FALLBACK_PASSED in hows, team_name == SPLIT, team_name)
            self.assertTrue(any("fallback_referee" in t for r in played for t in r["turns"]), team_name)

            class Replay(team.Backend):
                def calls(self, task, fmt, text, temperature, seeds):
                    out = [book[(task, fmt, text, temperature, s)] for s in seeds]
                    for a in out:
                        self.record(task, fmt, text, a, seconds=0.0)
                    return out

            hosts = [Doors(games.Game(s, VALID)) for s in secrets]
            with guard.forbidden():
                cache = {}
                again = [games.play_game(h, Replay(), team_name, cache=cache, position=i, **loop)
                         for i, h in enumerate(hosts, 1)]
            self.assertEqual([r["turns"] for r in again], [r["turns"] for r in played], team_name)


class TestRepoRules(unittest.TestCase):
    def test_no_banned_names_in_the_new_files(self):
        for name in ("test_loop_fixes.py", "compare_runs.py", "test_compare_runs.py"):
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
