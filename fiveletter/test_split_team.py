"""Tests for the split teams in team.py: a Reader writes notes, a Proposer lists
words, the referee (and the word check) pick the move.

    python -I -m unittest discover -s fiveletter -p "test_split_team.py"

Everything runs on the CPU with fake or scripted backends; no model is loaded
and torch is never imported. One test plays boards with every rule function
and the word lists made to fail, so playing code that works out a mark or the
notes, or reads a word list, fails it.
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
import make_rows  # noqa: E402
import score  # noqa: E402
import solver  # noqa: E402
import team  # noqa: E402
import team_rows  # noqa: E402

EX = [list(p) for p in game.EXAMPLE]  # lunar 10000, olive 12002; secret globe
GOLD = game.notes(EX)  # lunar olive | _ l _ _ e | has o | spot 1 not l o | out u n a r i v
SOLO = "reader+proposer+referee"
FULL = "reader+proposer+referee+wordcheck"
EX_BOARD = {"id": "x1", "history": EX, "move": "slope", "source": "t", "depth": 2, "fit_valid": 8}


def setUpModule():
    global WORLD, BOARDS, GRADER
    WORLD = team.FakeWorld()
    BOARDS = team.read_boards("valid", 40)
    GRADER = score.load_grader()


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


class Agreeing(team.Backend):
    """A broken referee: it always gives the marks the example board shows for the guess asked."""

    def calls(self, task, fmt, text, temperature, seeds):
        guess, _ = game.parse_referee(text)
        a = dict(game.EXAMPLE)[guess]
        for _ in seeds:
            self.record(task, fmt, text, a, seconds=0.0)
        return [a] * len(seeds)


def perfect(**kw):
    return team.FakeBackend(WORLD, referee_acc=1.0, wordcheck_acc=1.0, seed=3, **kw)


def play(proposer_answers, team_name=SOLO, reader=None, gold=False, **kw):
    """One move on the example board with a scripted Proposer and a perfect referee and word check."""
    proposer = Scripted(proposer_answers)
    backends = {"proposer": proposer, "referee": perfect(), "wordcheck": perfect()}
    if not gold:
        backends["reader"] = reader or Fixed(GOLD)
    trace = team.Trace()
    trace.start("x1")
    r = team.play_split_move(EX, backends, team_name, trace=trace, gold_notes=gold, **kw)
    r["id"], r["calls"] = "x1", trace.move
    return r, proposer


def judge_one(r, team_name=SOLO, gold=False):
    return team.judge_split([EX_BOARD], [r], team_name, WORLD.valid, WORLD.pool, GRADER, gold_notes=gold)


class TestNames(unittest.TestCase):
    def test_teams_and_formats(self):
        self.assertEqual(team.TEAMS, ("player", "player+referee", "player+referee+wordcheck"))
        self.assertEqual(team.SPLIT_TEAMS, (SOLO, FULL))
        self.assertEqual(team.ALL_TEAMS, team.TEAMS + team.SPLIT_TEAMS)
        self.assertEqual(team.SPLIT_TASKS, ("reader", "proposer"))
        self.assertEqual(team.split_models(FULL), ["reader", "proposer", "referee", "wordcheck"])
        with self.assertRaises(ValueError):
            team.split_models("player+referee")
        with self.assertRaises(ValueError):
            team.team_models(SOLO)
        self.assertEqual(team.MAX_TOKENS["reader"], 128)
        self.assertEqual(team.MAX_TOKENS["proposer"], 48)
        self.assertEqual(team.SPLIT_FORMATS["reader"], "pairs-notes")
        self.assertEqual(team.SPLIT_FORMATS["proposer"], "notes-list-random")

    def test_reader_and_proposer_forms_must_agree(self):
        with self.assertRaises(ValueError):
            play(["globe"], formats={"reader": "pairs-regex", "proposer": "notes-list-random"})
        with self.assertRaises(ValueError):
            play(["globe"], formats={"reader": "pairs-notes-bare", "proposer": "notes-list-random"})
        r, _ = play(["globe"], formats={"reader": "split-notes-bare", "proposer": "notes-bare-one-random"},
                    reader=Fixed(game.notes(EX, "notes", False)))
        self.assertEqual(r["move"], "globe")
        # In gold mode the Reader is not used, so its format does not matter.
        r, p = play(["globe"], gold=True, formats={"reader": "pairs-regex", "proposer": "regex-list-az"})
        self.assertEqual(p.asked[0][1], "lunar olive | ^[^ailnoruv]l[^ainruv][^ainruv]e$ has o | tried -")


class TestLoop(unittest.TestCase):
    def test_retry_example(self):
        r, p = play(["whole probe alone", "slope globe"])
        self.assertEqual((r["move"], r["chosen"], r["fallback"], r["proposer_calls_used"]), ("slope", 3, False, 2))
        self.assertEqual((r["notes"], r["notes_source"]), (GOLD, "reader"))
        self.assertEqual([c["word"] for c in r["checks"]], ["whole", "probe", "alone", "slope"])
        self.assertEqual([c["referee"] for c in r["checks"]], [
            [{"guess": 2, "said": "11002"}],
            [{"guess": 2, "said": "10002"}],
            [{"guess": 2, "said": "12002"}, {"guess": 1, "said": "10110"}],
            [{"guess": 2, "said": "12002"}, {"guess": 1, "said": "10000"}],
        ])
        self.assertEqual(r["checks"][0]["why"], "guess 2: the referee gave 11002, the board shows 12002")
        self.assertEqual(r["checks"][2]["why"], "guess 1: the referee gave 10110, the board shows 10000")
        self.assertEqual([c["call"] for c in r["checks"]], [1, 1, 1, 2])
        self.assertEqual(p.asked, [
            ("proposer", GOLD + " | tried -", 0.0, None),
            ("proposer", GOLD + " | tried whole probe alone", 1.0, 1),
        ])
        self.assertEqual([c["kind"] for c in r["proposer_calls"]], ["first", "retry"])
        self.assertEqual(r["proposer_calls"][1]["words"], ["slope", "globe"])
        self.assertEqual(sum(1 for x in r["calls"] if x["task"] == "referee"), 6)
        self.assertEqual([x["task"] for x in r["calls"]][:2], ["reader", "proposer"])
        self.assertEqual(r["calls"][0]["input"], "l1u0n0a0r0 o1l2i0v0e2")

    def test_gold_notes_example(self):
        r, p = play(["whole probe alone", "slope globe"], gold=True)
        self.assertEqual((r["move"], r["notes"], r["notes_source"]), ("slope", GOLD, "gold"))
        self.assertNotIn("reader", [x["task"] for x in r["calls"]])
        s = judge_one(r, gold=True)
        self.assertTrue(s["gold_notes"])
        self.assertEqual(s["test_mode"], team.GOLD_NOTES_TEST_MODE)
        self.assertIsNone(s["reader_notes"])
        self.assertEqual(s["calls_per_move"]["reader"], 0.0)

    def test_repair_example(self):
        r, p = play(["whole", "probe", "globe"])
        self.assertEqual((r["move"], r["fallback"], r["proposer_calls_used"]), ("globe", False, 3))
        self.assertEqual(p.asked, [
            ("proposer", GOLD + " | tried -", 0.0, None),
            ("proposer", GOLD + " | tried whole", 1.0, 1),
            ("proposer", GOLD + " | fix whole w h o l e | tried whole probe", 0.0, None),
        ])
        self.assertEqual(r["proposer_calls"][2]["fix"], "whole")
        self.assertEqual(r["proposer_calls"][2]["kind"], "repair")

    def test_fallback_example(self):
        r, p = play(["whole", "probe", "alone", "whole", "probe"])
        self.assertEqual((r["move"], r["chosen"], r["fallback"], r["proposer_calls_used"]),
                         ("whole", None, True, 5))
        self.assertEqual([c["fix"] for c in r["proposer_calls"]], [None, None, "whole", "probe", "alone"])
        self.assertEqual([a[1] for a in p.asked[2:]], [
            GOLD + " | fix whole w h o l e | tried whole probe",
            GOLD + " | fix probe p r o b e | tried whole probe alone",
            GOLD + " | fix alone a l o n e | tried whole probe alone",
        ])
        self.assertEqual(r["proposer_calls"][3]["new"], [])  # whole was checked already
        self.assertEqual(len(r["checks"]), 3)
        s = judge_one(r)
        self.assertEqual((s["fell_back"], s["failures"]["no_valid_proposed"]), (1, 1))

    def test_fallback_order(self):
        r, _ = play(["Crane", "", "", "", "", ""])  # no word at all: the raw first answer
        self.assertEqual((r["move"], r["fallback"]), ("Crane", True))
        self.assertEqual(judge_one(r)["failures"]["not_five_letters"], 1)
        r, _ = play(["", "", "", "", "", ""])
        self.assertEqual(r["move"], "")
        r, _ = play(["", "whole"], repairs=0)  # nothing in the first list: the first word checked
        self.assertEqual((r["move"], r["fallback"]), ("whole", True))

    def test_call_caps(self):
        r, p = play(["whole", "probe", "alone", "whole", "probe"], max_proposer_calls=3)
        self.assertEqual((len(p.asked), r["proposer_calls_used"], r["fallback"]), (3, 3, True))
        r, p = play(["whole"] * 10, retries=5, repairs=0)
        self.assertEqual([(a[2], a[3]) for a in p.asked], [(0.0, None)] + [(1.0, s) for s in range(1, 6)])
        self.assertEqual(r["proposer_calls_used"], 6)
        r, p = play(["whole"] * 10, retries=0, repairs=0)
        self.assertEqual(len(p.asked), 1)
        r, p = play(["whole"] * 10, retries=0, repairs=4, repair_temperature=0.7)
        self.assertEqual([(a[2], a[3]) for a in p.asked], [(0.0, None), (0.7, 101)])  # one failed word, one fix
        r, p = play(["whole", "probe"], temperature=0.5)
        self.assertEqual(p.asked[1][2:], (0.5, 1))

    def test_word_check_orders_never_vetoes(self):
        r, _ = play(["clobe close"], FULL)
        self.assertEqual((r["move"], r["chosen"]), ("close", 1))
        self.assertEqual(r["checks"][0]["wordcheck"], "no")
        self.assertEqual(r["checks"][0]["why"], "the word check said no")
        self.assertTrue(r["checks"][0]["passed"])
        self.assertEqual([x["task"] for x in r["calls"]],
                         ["reader", "proposer", "referee", "referee", "wordcheck", "referee", "referee", "wordcheck"])

        backends = {"reader": Fixed(GOLD), "proposer": Scripted(["clobe close"]), "referee": perfect(),
                    "wordcheck": Fixed("no")}
        r = team.play_split_move(EX, backends, FULL)
        self.assertEqual((r["move"], r["chosen"], r["fallback"]), ("clobe", 0, False))
        r["id"], r["calls"] = "x1", []
        self.assertEqual(judge_one(r, FULL)["failures"]["nonword_no_yes"], 1)

        backends.update(proposer=Scripted(["clobe close"]), wordcheck=Fixed("yes"))
        r = team.play_split_move(EX, backends, FULL)
        r["id"], r["calls"] = "x1", []
        self.assertEqual(r["move"], "clobe")
        self.assertEqual(judge_one(r, FULL)["failures"]["wordcheck_passed_nonword"], 1)

        r, _ = play(["clobe close"])
        self.assertEqual(r["move"], "clobe")  # fits, not a word: no word check to order it
        self.assertEqual(judge_one(r)["failures"]["nonword_unchecked"], 1)

    def test_passing_words_are_not_tried(self):
        # The word check said no to both passing words: the first is played, nothing is asked again.
        backends = {"reader": Fixed(GOLD), "proposer": Scripted(["whole slope clobe", "globe"]),
                    "referee": perfect(), "wordcheck": Fixed("no")}
        r = team.play_split_move(EX, backends, FULL)
        self.assertEqual((r["move"], r["proposer_calls_used"]), ("slope", 1))

    def test_empty_board(self):
        backends = {"reader": Fixed("_ _ _ _ _ | has - | out -"), "proposer": Scripted(["crane slate"]),
                    "referee": perfect()}
        trace = team.Trace()
        r = team.play_split_move([], backends, SOLO, trace=trace)
        self.assertEqual((r["move"], r["chosen"]), ("crane", 0))
        self.assertEqual(r["checks"][0]["referee"], [])
        self.assertEqual([x["task"] for x in trace.move], ["reader", "proposer"])
        self.assertEqual(trace.move[0]["input"], game.EMPTY_BOARD)
        self.assertEqual(trace.move[1]["input"], "_ _ _ _ _ | has - | out - | tried -")

    def test_failure_kinds(self):
        strict = GOLD + " g"  # g added to out: globe no longer fits the notes
        r, _ = play(["whole probe"] + [""] * 5, reader=Fixed(strict))
        self.assertEqual(r["notes"], strict)
        s = judge_one(r)
        self.assertEqual(s["failures"]["reader_wrong"], 1)
        self.assertEqual(s["reader_notes"], {"boards": 1, "exact": 0, "share": 0.0, "too_strict": 1,
                                             "too_loose": 0, "unreadable": 0})
        r, _ = play(["whole probe"] + [""] * 5, reader=Fixed("lunar olive"))
        self.assertEqual(judge_one(r)["reader_notes"]["unreadable"], 1)

        backends = {"reader": Fixed(GOLD), "proposer": Scripted(["whole globe"] + [""] * 5),
                    "referee": Fixed("22222")}
        r = team.play_split_move(EX, backends, SOLO)
        r["id"], r["calls"] = "x1", []
        self.assertEqual((r["move"], r["fallback"]), ("whole", True))
        s = judge_one(r)
        self.assertEqual(s["failures"]["rejected_every_valid"], 1)
        self.assertEqual(s["recall"]["share"], 1.0)

        backends = {"reader": Fixed(GOLD), "proposer": Scripted(["whole"]), "referee": Agreeing()}
        r = team.play_split_move(EX, backends, SOLO)
        r["id"], r["calls"] = "x1", []
        self.assertEqual((r["move"], r["fallback"]), ("whole", False))
        self.assertEqual(judge_one(r)["failures"]["referee_passed_bad"], 1)


class TestCoreRule(unittest.TestCase):
    """While a split team plays, code never works out a mark or the notes and never reads a word list."""

    FORBIDDEN = [(game, n) for n in ("clue", "fits", "first_break", "referee_answer", "notes", "facts",
                                     "parse_notes", "fits_notes", "obeys_notes", "fitting_by_notes",
                                     "repair_pattern", "parse")]
    FORBIDDEN += [(solver, "read_words"), (make_rows.Lexicon, "fitting"), (score, "load_grader")]
    # grader.py holds its own copy of the rules and the whole word list.
    WORD_FILES = ("valid.txt", "pool.txt", "grader.py", "hold.sha256")

    def record(self, team_name, gold):
        fake = team.FakeBackend(WORLD, seed=7, reader_acc=0.8, referee_acc=0.97, wordcheck_acc=0.9,
                                proposer_q_wide=0.3, proposer_q_tight=0.2, proposer_nonword_wide=0.2,
                                proposer_nonword_tight=0.2)
        book = {}
        real = fake.calls

        def calls(task, fmt, text, temperature, seeds):
            out = real(task, fmt, text, temperature, seeds)
            for s, a in zip(seeds, out):
                book[(task, fmt, text, temperature, s)] = a
            return out

        fake.calls = calls
        records = team.play_split_boards(BOARDS, fake, team_name, cache={}, gold_notes=gold)
        return book, records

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

    def replay(self, team_name, gold):
        book, records = self.record(team_name, gold)

        class Replay(team.Backend):
            def calls(self, task, fmt, text, temperature, seeds):
                out = [book[(task, fmt, text, temperature, s)] for s in seeds]
                for a in out:
                    self.record(task, fmt, text, a, seconds=0.0)
                return out

        lookup = None
        if gold:
            known = {}
            for b in BOARDS:
                for wording in game.NOTE_WORDINGS:
                    for words in (True, False):
                        known[(json.dumps(b["history"]), wording, words)] = game.notes(b["history"], wording, words)
            asked = []

            def lookup(history, wording="notes", words=True):
                asked.append(1)
                return known[(json.dumps(history), wording, words)]

        with self.forbidden(lookup):
            again = team.play_split_boards(BOARDS, Replay(), team_name, cache={}, gold_notes=gold)
        self.assertEqual([r["move"] for r in again], [r["move"] for r in records])
        self.assertEqual([r["checks"] for r in again], [r["checks"] for r in records])
        kinds = {c["kind"] for r in records for c in r["proposer_calls"]}
        self.assertEqual(kinds, {"first", "retry", "repair"})  # every kind of call was played
        if gold:
            self.assertEqual(len(asked), len(BOARDS))
        return records

    def test_replay_with_rules_forbidden(self):
        for team_name in team.SPLIT_TEAMS:
            records = self.replay(team_name, gold=False)
            self.assertTrue(any(r["notes"] != game.notes(b["history"]) for b, r in zip(BOARDS, records)))

    def test_replay_gold_with_rules_forbidden(self):
        for team_name in team.SPLIT_TEAMS:
            self.replay(team_name, gold=True)

    def test_the_guard_catches_a_rule_call(self):
        with self.forbidden(), self.assertRaises(AssertionError):
            game.fits("globe", EX)
        with self.forbidden(), self.assertRaises(AssertionError):
            open(os.path.join(HERE, "words", "valid.txt"), encoding="utf-8")
        with self.forbidden(), self.assertRaises(AssertionError):
            team.play_split_move(EX, perfect(), SOLO, gold_notes=True)  # gold notes need game.notes

    def test_playing_code_holds_no_rule_call(self):
        source = inspect.getsource(team.play_split_move)
        for bad in ("game.clue", "game.fits", "game.first_break", "game.referee_answer", "game.facts",
                    "game.parse", "game.obeys_notes", "game.fitting_by_notes", "game.repair_pattern",
                    "from game import", "valid.txt", "pool.txt", "solver.", "Lexicon", "FakeWorld",
                    "import "):
            self.assertNotIn(bad, source)
        self.assertEqual(source.count("game.notes("), 1)
        lines = source.splitlines()
        at = next(i for i, x in enumerate(lines) if "game.notes(" in x)
        self.assertEqual(lines[at - 1].strip(), "if gold_notes:")
        # Every name the playing code calls on game is pure string work.
        used = set(re.findall(r"game\.(\w+)", source))
        self.assertEqual(used, {"proposer_format_parts", "notes_form", "reader_format_parts", "notes", "render",
                                "render_referee", "render_wordcheck", "render_proposer", "split_words",
                                "spelled_base", "unspell"})
        # A text scan misses getattr(game, ...) or another module (score, grader, solver) reached by
        # another name. So every global, builtin and attribute name the compiled code uses, in the
        # function and in every function nested in it, must be on this list.
        def names(code):
            found = set(code.co_names)
            for const in code.co_consts:
                if inspect.iscode(const):
                    found |= names(const)
            return found

        self.assertEqual(names(team.play_split_move.__code__), {
            # names in team.py and builtins
            "NO_YES", "SPLIT_FORMATS", "Trace", "ValueError", "dict", "isinstance", "len", "list", "next", "range", "str",
            "split_models", "game",
            # pure string work on game
            "proposer_format_parts", "notes_form", "reader_format_parts", "notes", "render", "render_referee",
            "render_wordcheck", "render_proposer", "split_words",
            # a spelled answer's words written without their spaces
            "spelled_base", "unspell",
            # methods of the backends, the trace, lists and dicts
            "append", "call", "calls", "context", "marks_text", "trace", "update"})


class TestFake(unittest.TestCase):
    def test_seeded(self):
        a = team.simulate_split(BOARDS, WORLD, FULL, grader=GRADER)
        b = team.simulate_split(BOARDS, WORLD, FULL, grader=GRADER)
        self.assertEqual(a, b)
        c = team.simulate_split(BOARDS, WORLD, FULL, seed=1, grader=GRADER)
        self.assertNotEqual(a["score"], c["score"])

    def test_fake_reader(self):
        for acc, want in ((1.0, True), (0.0, False)):
            fake = team.FakeBackend(WORLD, reader_acc=acc)
            for fmt in ("pairs-notes", "split-regex-bare"):
                board, wording, words = game.reader_format_parts(fmt)
                for b in BOARDS:
                    out = fake.ask("reader", fmt, game.render(b["history"], board))[0]
                    self.assertEqual(out == game.notes(b["history"], wording, words), want, (fmt, b["id"], out))
                    game.parse_notes(out)  # a wrong note is still notes
        fake = team.FakeBackend(WORLD, reader_acc=0.5)
        text = game.render(EX, "pairs")
        self.assertEqual(fake.ask("reader", "pairs-notes", text), fake.ask("reader", "pairs-notes", text))

    def test_fake_proposer_says_only_allowed_strings(self):
        fake = team.FakeBackend(WORLD, seed=2, proposer_q_wide=0.3, proposer_q_tight=0.3,
                                proposer_nonword_wide=0.5, proposer_nonword_tight=0.5)
        records = team.play_split_boards(BOARDS, fake, SOLO, cache={})
        said = 0
        for r in records:
            for c in r["proposer_calls"]:
                _, _, tried = game.parse_proposer(c["input"])
                self.assertEqual(c["raw"], " ".join(c["words"]))
                self.assertEqual(len(c["words"]), game.PROPOSER_LIST)
                for w in c["words"]:
                    said += 1
                    self.assertNotIn(w, WORLD.held)
                    self.assertNotIn(w, tried)
                    self.assertFalse(team_rows.has_blocked_run(w), w)
                    if w not in WORLD.valid:
                        self.assertNotIn(w, WORLD.near_held)
        self.assertGreater(said, 300)
        one = team.FakeBackend(WORLD).ask("proposer", "notes-one-random", GOLD + " | tried -")[0]
        self.assertRegex(one, r"^[a-z]{5}$")
        self.assertEqual(team.FakeBackend(WORLD).ask("proposer", "notes-list-az", GOLD + " | tried -"),
                         team.FakeBackend(WORLD).ask("proposer", "notes-list-az", GOLD + " | tried -"))

    def test_fake_proposer_repairs_keep_the_pattern(self):
        fake = team.FakeBackend(WORLD, proposer_q_wide=1.0, proposer_q_tight=1.0, proposer_out_wide=1.0,
                                proposer_out_tight=1.0, proposer_nonword_wide=0.0, proposer_nonword_tight=0.0)
        out = fake.ask("proposer", "notes-list-random", GOLD + " | fix whole w h o l e | tried alone whole")[0]
        words = out.split(" ")
        # The repair pattern is _ l o _ e. The four pool words that fit the notes all match it and come
        # first; then words that keep the pattern; when those run out, any pool word.
        self.assertEqual(sorted(words[:4]), ["close", "elope", "globe", "slope"])
        self.assertEqual(len(set(words)), game.PROPOSER_LIST)
        keeping = [w for w in WORLD.pool_list if re.fullmatch(r".lo.e", w) and w not in ("alone", "whole")]
        self.assertEqual(sorted(words[:len(keeping)]), keeping)
        self.assertNotIn("alone", words)
        self.assertNotIn("whole", words)


class TestSummary(unittest.TestCase):
    PERFECT = dict(reader_acc=1.0, referee_acc=1.0, wordcheck_acc=1.0, proposer_q_wide=1.0, proposer_q_tight=1.0,
                   proposer_out_wide=1.0, proposer_out_tight=1.0, proposer_nonword_wide=0.0,
                   proposer_nonword_tight=0.0)

    def test_perfect_fake(self):
        for t in team.SPLIT_TEAMS:
            s = team.simulate_split(BOARDS, WORLD, t, grader=GRADER, **self.PERFECT)
            self.assertEqual((s["share"], s["recall"]["share"], s["fell_back"]), (1.0, 1.0, 0), t)
            self.assertEqual(s["reader_notes"]["exact"], len(BOARDS))
            self.assertEqual(s["calls_per_move"]["reader"], 1.0)
            self.assertEqual(sum(s["failures"].values()), 0)

    def test_fields(self):
        s = team.simulate_split(BOARDS, WORLD, FULL, grader=GRADER, reader_acc=0.8, proposer_q_wide=0.4,
                                proposer_q_tight=0.3, referee_acc=0.95, wordcheck_acc=0.9)
        self.assertEqual(sum(s["failures"].values()), s["boards"] - s["valid"])
        self.assertEqual(set(s["failures"]), set(team.SPLIT_FAILURES))
        self.assertEqual(set(s["calls_per_move"]), {"reader", "proposer", "referee", "wordcheck", "all"})
        self.assertEqual(sum(s["proposer_calls_used"]["histogram"].values()), s["boards"])
        self.assertLessEqual(s["recall_first_call"]["share"], s["recall"]["share"])
        self.assertEqual(sum(v["boards"] for v in s["by_depth"].values()), s["boards"])
        self.assertEqual(sum(v["boards"] for v in s["by_fit_valid"].values()), s["boards"])
        self.assertEqual(s["tight"]["boards"], sum(1 for b in BOARDS if b["fit_valid"] <= 5))
        self.assertIsNone(s["test_mode"])
        self.assertFalse(s["gold_notes"])
        g = team.simulate_split(BOARDS, WORLD, FULL, grader=GRADER, gold_notes=True)
        self.assertTrue(g["gold_notes"])
        self.assertEqual(g["test_mode"], team.GOLD_NOTES_TEST_MODE)
        self.assertIsNone(g["reader_notes"])
        self.assertEqual(sum(g["failures"].values()), g["boards"] - g["valid"])
        self.assertEqual(g["failures"]["reader_wrong"], 0)

    def test_simulation_options(self):
        s = team.simulate_split(BOARDS, WORLD, SOLO, {"proposer": "notes-one-random"}, grader=GRADER,
                                loop={"retries": 5, "repairs": 0})
        self.assertLessEqual(max(int(k) for k, v in s["proposer_calls_used"]["histogram"].items() if v), 6)
        self.assertEqual(s["boards"], len(BOARDS))


class TestTrace(unittest.TestCase):
    def test_one_line_per_call(self):
        backend = team.FakeBackend(WORLD, seed=1, reader_acc=0.9, proposer_q_wide=0.4, proposer_q_tight=0.3,
                                   referee_acc=0.9, wordcheck_acc=0.9)
        calls = []
        real = backend.calls

        def counting(task, fmt, text, temperature, seeds):
            calls.extend([task] * len(seeds))
            return real(task, fmt, text, temperature, seeds)

        backend.calls = counting
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "trace.jsonl")
            trace = team.Trace(path)
            records = team.play_split_boards(BOARDS, backend, FULL, trace=trace)
            trace.close()
            with open(path, encoding="utf-8") as f:
                lines = [json.loads(x) for x in f]
        self.assertEqual([x["task"] for x in lines], calls)
        self.assertEqual(sum(len(r["calls"]) for r in records), len(lines))
        for x in lines:
            self.assertFalse(x["cached"])
            if x["task"] in ("reader", "proposer"):
                self.assertIsNone(x["candidate"])
            else:
                self.assertIsInstance(x["candidate"], int)
            if x["task"] == "reader":
                self.assertIsNone(x["proposer_call"])
            else:
                self.assertIn(x["proposer_kind"], ("first", "retry", "repair"))
                self.assertIsInstance(x["proposer_call"], int)

    def test_cache_keeps_greedy_answers(self):
        backend = team.FakeBackend(WORLD, seed=4, proposer_q_wide=0.3, proposer_q_tight=0.3)
        trace = team.Trace()
        cache = {}
        records = team.play_split_boards(BOARDS[:10] * 2, backend, FULL, trace=trace, cache=cache)
        lines = [x for r in records for x in r["calls"]]
        self.assertEqual(sum(1 for x in lines if not x["cached"] and x["temperature"] == 0), len(cache))
        self.assertEqual({t for t, _, _ in cache}, {"reader", "proposer", "referee", "wordcheck"})
        self.assertTrue(all(x["cached"] for r in records[10:] for x in r["calls"] if x["task"] == "reader"))
        self.assertEqual([r["move"] for r in records[:10]], [r["move"] for r in records[10:]])


class TestCli(unittest.TestCase):
    def run_main(self, args):
        out = io.TextIOWrapper(io.BytesIO(), encoding="utf-8", newline="\n")
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = team.main(args)
        out.flush()
        return code, out.buffer.getvalue().decode("utf-8")

    def test_fake_backend_writes_files(self):
        with tempfile.TemporaryDirectory() as d:
            code, out = self.run_main(["--backend", "fake", "--team", SOLO, "--limit", "15", "--out", d])
            raw = {}
            for name in ("summary.json", "predictions.jsonl", "moves.jsonl", "trace.jsonl"):
                with open(os.path.join(d, name), "rb") as f:
                    raw[name] = f.read()
        self.assertEqual(code, 0)
        for name, data in raw.items():
            self.assertNotIn(b"\r", data, name)
        summary = json.loads(raw["summary.json"])
        self.assertEqual((summary["boards"], summary["score"]["rows"]), (15, 15))
        self.assertEqual(summary["run"]["formats"]["reader"], "pairs-notes")
        self.assertEqual(len(raw["predictions.jsonl"].splitlines()), 15)
        moves = [json.loads(x) for x in raw["moves.jsonl"].splitlines()]
        self.assertEqual(len(moves), 15)
        self.assertNotIn("calls", moves[0])
        self.assertNotIn("TEST MODE", out)

    def test_gold_notes_run_says_test_mode(self):
        with tempfile.TemporaryDirectory() as d:
            code, out = self.run_main(["--backend", "fake", "--team", FULL, "--gold-notes", "--limit", "5",
                                       "--out", d])
            with open(os.path.join(d, "summary.json"), encoding="utf-8") as f:
                summary = json.load(f)
        self.assertTrue(out.startswith("TEST MODE: gold notes from code; not a team result\n"))
        self.assertEqual(summary["test_mode"], team.GOLD_NOTES_TEST_MODE)

    def test_simulate_prints_summary(self):
        code, out = self.run_main(["--simulate", "--team", SOLO, "--limit", "10", "--proposer-format",
                                   "notes-one-random", "--retries", "5", "--repairs", "0"])
        s = json.loads(out)
        self.assertEqual((code, s["boards"], s["team"]), (0, 10, SOLO))
        self.assertNotIn("score", s)

    def test_refusals(self):
        for args in (["--simulate", "--team", "player", "--gold-notes"],
                     ["--simulate", "--grid", "--team", SOLO],
                     ["--simulate", "--team", SOLO, "--reader-format", "pairs-regex"],
                     ["--simulate", "--team", SOLO, "--proposer-format", "notes-list"],
                     ["--simulate", "--team", SOLO, "--max-proposer-calls", "0"],
                     ["--backend", "local", "--team", SOLO, "--limit", "1"]):
            with self.assertRaises(SystemExit, msg=args):
                self.run_main(args)
        self.assertNotIn("torch", sys.modules)


class TestEndpoint(unittest.TestCase):
    def setUp(self):
        os.environ["FIVELETTER_TEST_KEY"] = "test-key"

    def tearDown(self):
        os.environ.pop("FIVELETTER_TEST_KEY", None)

    def test_bodies(self):
        names = {"reader": "five-reader", "proposer": "five-proposer", "referee": "five-referee"}
        b = team.EndpointBackend("http://127.0.0.1:9/v1", names, api_key_env="FIVELETTER_TEST_KEY")
        body = b.body("proposer", "notes-list-random", GOLD + " | tried -", 0.0, None)
        self.assertEqual(body, {"model": "five-proposer", "max_tokens": 48, "temperature": 0.0,
                                "messages": [{"role": "user", "content": GOLD + " | tried -"}]})
        self.assertEqual(b.body("proposer", "notes-list-random", "x", 1.0, 2)["seed"], 2)
        self.assertEqual(b.body("reader", "pairs-notes", "l1u0n0a0r0", 0.0, None)["max_tokens"], 128)

    def test_send_rules(self):
        names = {"reader": "five-reader", "proposer": "five-proposer"}
        b = team.EndpointBackend("http://127.0.0.1:9/v1", names, api_key_env="FIVELETTER_TEST_KEY",
                                 send_rules=True)
        msgs = b.body("proposer", "notes-bare-one-solver", "x", 0.0, None)["messages"]
        self.assertEqual(msgs[0], {"role": "system", "content": game.PROPOSER_INSTRUCTIONS["notes-bare-one-solver"]})
        msgs = b.body("reader", "split-regex", "x", 0.0, None)["messages"]
        self.assertEqual(msgs[0], {"role": "system", "content": game.READER_INSTRUCTIONS["split-regex"]})


class TestRepoRules(unittest.TestCase):
    def test_no_banned_names_in_the_new_files(self):
        for name in ("team.py", "test_split_team.py"):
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
