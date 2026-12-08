"""Tests for the split in game.py: the Reader's notes, the Proposer's input, their parsers and rules texts.

    python -I -m unittest discover -s fiveletter -p "test_split_game.py"

The main check is full information: on every board in the three boards files
and on 2,000 seeded random boards, the valid.txt words that fit the notes are
exactly the words that fit the board, in both wordings. It takes about a
minute.
"""

import hashlib
import json
import os
import random
import re
import sys
import unittest
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import game  # noqa: E402
import solver  # noqa: E402
from make_rows import Lexicon  # noqa: E402

DATA = os.path.join(HERE, "data")
WORDS = os.path.join(HERE, "words")
SPLITS = ("train", "valid", "hidden")


def m(s):
    """"12002" -> (1, 2, 0, 0, 2)."""
    return tuple(int(c) for c in s)


def board(*pairs):
    """board("lunar 10000", "olive 12002") -> [("lunar", (1, 0, 0, 0, 0)), ("olive", (1, 2, 0, 0, 2))]."""
    return [(p.split(" ")[0], m(p.split(" ")[1])) for p in pairs]


def setUpModule():
    global VALID, POOL, POOL_SET, LV, LP, CLEAN, BOARDS
    VALID = solver.read_words(os.path.join(WORDS, "valid.txt"))
    POOL = solver.read_words(os.path.join(WORDS, "pool.txt"))
    POOL_SET = set(POOL)
    LV, LP = Lexicon(VALID), Lexicon(POOL)
    hold = solver.read_hold(os.path.join(WORDS, "hold.sha256"))
    CLEAN = [w for w in VALID if solver.digest(w) not in hold]
    BOARDS = {}
    for split in SPLITS:
        with open(os.path.join(DATA, f"{split}.boards.jsonl"), encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        for row in rows:
            row["history"] = [(g, m(ms)) for g, ms in row["history"]]
        BOARDS[split] = rows


def all_boards():
    return [b for split in SPLITS for b in BOARDS[split]]


def form_parts(form):
    return form.split("-")[0], not form.endswith("-bare")


E1 = game.EXAMPLE  # lunar 10000, olive 12002; the secret was globe
E2 = []
E3 = board("eerie 11000", "geese 01210")   # secret sheep
E4 = board("eerie 12000", "lever 22220")   # secret level
E5 = board("geese 01210", "tease 11011")   # secret sweet
E6 = board("scent 00001", "truth 01020")
E7 = board("alert 10000", "chasm 00100")

E1_NOTES = "lunar olive | _ l _ _ e | has o | spot 1 not l o | out u n a r i v"
E1_REGEX = "lunar olive | ^[^ailnoruv]l[^ainruv][^ainruv]e$ has o"


class WorkedExamples(unittest.TestCase):
    def test_e1_in_every_form(self):
        self.assertEqual(game.render(E1, "pairs"), "l1u0n0a0r0 o1l2i0v0e2")
        self.assertEqual(game.render(E1, "split"), "lunar 10000 olive 12002")
        self.assertEqual(game.notes(E1), E1_NOTES)
        self.assertEqual(game.notes(E1, "notes", True), E1_NOTES)
        self.assertEqual(game.notes(E1, "notes", False), "_ l _ _ e | has o | spot 1 not l o | out u n a r i v")
        self.assertEqual(game.notes(E1, "regex"), E1_REGEX)
        self.assertEqual(game.notes(E1, "regex", False), "^[^ailnoruv]l[^ainruv][^ainruv]e$ has o")

    def test_e1_facts_and_parse(self):
        facts = {"words": ("lunar", "olive"), "fixed": (None, "l", None, None, "e"), "has": ("o",),
                 "bans": (("l", "o"), (), (), (), ()), "only": (), "out": ("u", "n", "a", "r", "i", "v")}
        self.assertEqual(game.facts(E1), facts)
        self.assertEqual(game.parse_notes(E1_NOTES), {**facts, "wording": "notes"})
        self.assertEqual(game.parse_notes(E1_REGEX),
                         {**facts, "out": ("a", "i", "n", "r", "u", "v"), "wording": "regex"})

    def test_e1_fitting_words(self):
        for text in (E1_NOTES, E1_REGEX):
            parsed = game.parse_notes(text)
            self.assertEqual(game.fitting_by_notes(parsed, LP), ["close", "elope", "globe", "slope"])
            self.assertEqual(game.fitting_by_notes(parsed, LV),
                             ["bloke", "close", "cloze", "elope", "globe", "gloze", "slope", "zlote"])

    def test_e2_empty_board(self):
        for wording in game.NOTE_WORDINGS:
            for words in (True, False):
                text = game.notes(E2, wording, words)
                self.assertEqual(text, "_ _ _ _ _ | has - | out -" if wording == "notes" else "^.....$")
                self.assertIsNone(game.parse_notes(text)["words"])
                self.assertEqual(game.fitting_by_notes(game.parse_notes(text), LP), POOL)
        self.assertEqual(game.facts(E2)["words"], ())

    def test_e3_three_e_two_guesses(self):
        self.assertEqual(game.notes(E3), "eerie geese | _ _ e _ _ | has e s | spot 1 not e | spot 2 not e | "
                                         "spot 4 not s | spot 5 not e | only 2 e | out r i g")
        self.assertEqual(game.notes(E3, "regex", False), "^[^egir][^egir]e[^girs][^egir]$ has e s only 2 e")
        self.assertEqual(game.fitting_by_notes(game.parse_notes(game.notes(E3)), LP),
                         "sheen sheep sheet sleek sleep sleet speed steel steep sweep sweet".split())
        self.assertEqual(len(game.fitting_by_notes(game.parse_notes(game.notes(E3)), LV)), 23)

    def test_e4_one_word_left(self):
        self.assertEqual(game.notes(E4), "eerie lever | l e v e _ | has - | spot 5 not e | only 2 e | out r i")
        self.assertEqual(game.notes(E4, "regex"), "eerie lever | ^leve[^eir]$ only 2 e")
        for wording in game.NOTE_WORDINGS:
            parsed = game.parse_notes(game.notes(E4, wording))
            self.assertEqual(game.fitting_by_notes(parsed, LP), ["level"])
            self.assertEqual(game.fitting_by_notes(parsed, LV), ["level"])

    def test_e5_e6_e7(self):
        self.assertEqual(game.notes(E5), "geese tease | _ _ e _ _ | has e s t | spot 1 not t | spot 2 not e | "
                                         "spot 4 not s | spot 5 not e | only 2 e | out g a")
        self.assertEqual(game.notes(E5, "regex"), "geese tease | ^[^agt][^aeg]e[^ags][^aeg]$ has e s t only 2 e")
        self.assertEqual(game.notes(E6), "scent truth | _ _ _ t _ | has r | spot 1 not t | spot 2 not r | "
                                         "spot 5 not t | only 1 t | out s c e n u h")
        self.assertEqual(game.notes(E6, "regex"),
                         "scent truth | ^[^cehnstu][^cehnrsu][^cehnsu]t[^cehnstu]$ has r only 1 t")
        self.assertEqual(game.fitting_by_notes(game.parse_notes(game.notes(E6)), LP), ["dirty", "forty", "party"])
        self.assertEqual(game.notes(E7), "alert chasm | _ _ _ _ _ | has a | spot 1 not a | spot 3 not a | "
                                         "out l e r t c h s m")
        self.assertEqual(game.notes(E7, "regex"), "alert chasm | ^[^acehlmrst][^cehlmrst][^acehlmrst]"
                                                  "[^cehlmrst][^cehlmrst]$ has a")
        self.assertEqual(len(game.fitting_by_notes(game.parse_notes(game.notes(E7)), LP)), 21)

    def test_examples_agree_with_the_board(self):
        for h in (E1, E2, E3, E4, E5, E6, E7):
            for wording in game.NOTE_WORDINGS:
                got = game.fitting_by_notes(game.parse_notes(game.notes(h, wording)), LV)
                self.assertEqual(got, LV.fitting([(g, m(ms)) for g, ms in h]), (h, wording))

    def test_fits_and_obeys_on_e1(self):
        parsed = game.facts(E1)
        # word: fits_notes (= game.fits), obeys fixed/has/bans
        table = {"globe": (True, "TTT"), "cloze": (True, "TTT"), "bloke": (True, "TTT"),
                 "whole": (False, "FTT"), "olive": (False, "TTF"), "glebe": (False, "TFT"),
                 "alone": (False, "TTT")}  # alone obeys all three rules but has the out letters a and n
        for word, (fit, obeys) in table.items():
            self.assertEqual(game.fits_notes(word, parsed), fit, word)
            self.assertEqual(game.fits(word, E1), fit, word)
            got = game.obeys_notes(word, parsed)
            self.assertEqual("".join("T" if got[k] else "F" for k in ("fixed", "has", "bans")), obeys, word)
        for word in ("glob", "globes", "Globe", "glob1", None, 12345):
            self.assertFalse(game.fits_notes(word, parsed), word)

    def test_repair_pattern(self):
        self.assertEqual(game.repair_pattern(game.facts(E1), "whole"), (None, "l", "o", None, "e"))
        e1_pool = game.fitting_by_notes(game.facts(E1), LP)
        self.assertTrue(all(w[1:3] == "lo" and w[4] == "e" for w in e1_pool))
        pattern = game.repair_pattern(game.parse_notes(game.notes(E7)), "aural")
        self.assertEqual(pattern, (None, None, None, "a", None))
        e7_pool = game.fitting_by_notes(game.parse_notes(game.notes(E7)), LP)
        keep = [w for w in e7_pool if all(c is None or w[i] == c for i, c in enumerate(pattern))]
        self.assertEqual(keep, ["byway", "kayak", "pagan"])
        self.assertEqual(solver.load(WORDS).best_of(keep), "byway")
        # Only letters the notes still need, never in a banned spot: olive's o is banned in spot 1.
        self.assertEqual(game.repair_pattern(game.facts(E1), "olive"), (None, "l", None, None, "e"))
        # The fixed letters alone when the word gives nothing new.
        self.assertEqual(game.repair_pattern(game.facts(E1), "brick"), (None, "l", None, None, "e"))

    def test_proposer_inputs(self):
        first = E1_NOTES + " | tried -"
        retry = E1_NOTES + " | tried whole probe alone"
        repair = E1_NOTES + " | fix whole w h o l e | tried alone whole"
        self.assertEqual(game.render_proposer(E1_NOTES, []), first)
        self.assertEqual(game.render_proposer(E1_NOTES, ["whole", "probe", "alone"]), retry)
        self.assertEqual(game.render_proposer(E1_NOTES, ["alone", "whole"], "whole"), repair)
        self.assertEqual(game.render_proposer(E1_REGEX, ["alone", "whole"], "whole"),
                         "lunar olive | ^[^ailnoruv]l[^ainruv][^ainruv]e$ has o | fix whole w h o l e | tried alone whole")
        self.assertEqual(game.render_proposer(game.notes(E2), []), "_ _ _ _ _ | has - | out - | tried -")
        self.assertEqual(game.parse_proposer("_ _ _ _ _ | has - | out - | tried -"),
                         ("_ _ _ _ _ | has - | out -", None, []))
        self.assertEqual(game.parse_proposer(repair), (E1_NOTES, "whole", ["alone", "whole"]))
        self.assertEqual(game.parse_proposer(retry), (E1_NOTES, None, ["whole", "probe", "alone"]))

    def test_split_words(self):
        self.assertEqual(game.split_words(" globe  slope globe Close glob slope elope "), ["globe", "slope", "elope"])
        self.assertEqual(game.split_words(None), [])
        self.assertEqual(game.split_words(""), [])
        self.assertEqual(game.split_words("globe\nslope"), [])
        self.assertEqual(game.split_words("globes globe"), ["globe"])


class RepeatedLetters(unittest.TestCase):
    """Boards where one letter gets two kinds of mark, each worked by hand from the two-pass rule.

    For each: the marks, then the notes, then why. Board order is the order a
    letter first appears on the board.
    """

    def check(self, history, secret, notes_text, regex_text, fit, unfit):
        for guess, marks in history:
            self.assertEqual(game.clue(guess, secret), marks, guess)
        self.assertEqual(game.notes(history), notes_text)
        self.assertEqual(game.notes(history, "regex"), regex_text)
        for wording in game.NOTE_WORDINGS:
            parsed = game.parse_notes(game.notes(history, wording))
            self.assertEqual(game.fitting_by_notes(parsed, LV), LV.fitting(history))
            for w in fit:
                self.assertTrue(game.fits_notes(w, parsed) and game.fits(w, history), (wording, w))
            for w in unfit:
                self.assertFalse(game.fits_notes(w, parsed) or game.fits(w, history), (wording, w))

    def test_two_and_zero(self):
        # geese, secret those. Pass 1: s (spot 4) and e (spot 5) agree -> 2; unused t h o.
        # Pass 2: g, e (spot 2), e (spot 3) -> 0. Marks 00022.
        # e is marked 2 and 0: the word has exactly one e, the one in spot 5, so
        # "only 1 e" and e is banned in spots 2 and 3; has is empty, as the fixed
        # e is the only copy. g has no copy marked 1 or 2, so it is out.
        # chose fits; ensue does not (a second e), nor these (an e in spot 3).
        self.check(board("geese 00022"), "those",
                   "geese | _ _ _ s e | has - | spot 2 not e | spot 3 not e | only 1 e | out g",
                   "geese | ^[^g][^eg][^eg]se$ only 1 e",
                   fit=["those", "chose", "chase", "arose"], unfit=["geese", "eerie", "ensue", "these"])

    def test_one_and_zero(self):
        # abbey, secret bring. Pass 1: no spot agrees; unused b r i n g.
        # Pass 2: a -> 0; b (spot 2) -> 1, using the only b; b (spot 3) -> 0;
        # e, y -> 0. Marks 01000.
        # b is marked 1 and 0: exactly one b, not in spot 2 or 3. a, e, y are out.
        self.check(board("abbey 01000"), "bring",
                   "abbey | _ _ _ _ _ | has b | spot 2 not b | spot 3 not b | only 1 b | out a e y",
                   "abbey | ^[^aey][^abey][^abey][^aey][^aey]$ has b only 1 b",
                   fit=["bring", "blind", "climb"], unfit=["abbey", "bobby", "robin", "lobby"])

    def test_one_and_one(self):
        # spree, secret every. Pass 1: no spot agrees; unused e v e r y.
        # Pass 2: s, p -> 0; r -> 1; e (spot 4) -> 1; e (spot 5) -> 1. Marks 00111.
        # e is marked 1 twice: at least two e, neither in spot 4 or 5, so
        # "has r e e" (r first: it comes first on the board). No e is marked 0,
        # so there is no "only". s and p are out.
        self.check(board("spree 00111"), "every",
                   "spree | _ _ _ _ _ | has r e e | spot 3 not r | spot 4 not e | spot 5 not e | out s p",
                   "spree | ^[^ps][^ps][^prs][^eps][^eps]$ has e e r",
                   fit=["every", "erect", "exert", "leery"], unfit=["spree", "error", "eager", "rebel"])

    def test_two_and_one(self):
        # lever, secret eerie. Pass 1: e (spot 2) agrees -> 2; unused e r i e.
        # Pass 2: l -> 0; v -> 0; e (spot 4) -> 1, using one unused e; r -> 1. Marks 02011.
        # e is marked 2 and 1: e in spot 2 and at least one more e, not in
        # spot 4, so "has e r". r is not in spot 5. l and v are out.
        self.check(board("lever 02011"), "eerie",
                   "lever | _ e _ _ _ | has e r | spot 4 not e | spot 5 not r | out l v",
                   "lever | ^[^lv]e[^lv][^elv][^lrv]$ has e r",
                   fit=["eerie", "genre", "merge", "terse"], unfit=["lever", "sheer", "beret", "meter"])

    def test_two_one_and_zero(self):
        # eerie, secret elder. Pass 1: e (spot 1) agrees -> 2; unused l d e r.
        # Pass 2: e (spot 2) -> 1, using the last e; r -> 1; i -> 0; e (spot 5) -> 0,
        # no e left. Marks 21100. e is marked 2, 1 and 0: exactly two e (only 2 e),
        # one fixed in spot 1 and one more (has e), not in spot 2 or 5. r is in
        # the word, not in spot 3. i is out.
        self.check(board("eerie 21100"), "elder",
                   "eerie | e _ _ _ _ | has e r | spot 2 not e | spot 3 not r | spot 5 not e | only 2 e | out i",
                   "eerie | ^e[^ei][^ir][^i][^ei]$ has e r only 2 e",
                   fit=["elder", "enter", "eager"], unfit=["eerie", "elite", "egret"])


class FullInformation(unittest.TestCase):
    """A word fits the notes exactly when it fits the board."""

    def test_every_board_both_wordings(self):
        wrong = []
        for b in all_boards():
            h = b["history"]
            truth = LV.fitting(h)
            if len(truth) != b["fit_valid"]:
                wrong.append((b["id"], "fit_valid"))
            for wording in game.NOTE_WORDINGS:
                got = game.fitting_by_notes(game.parse_notes(game.notes(h, wording)), LV)
                if got != truth:
                    wrong.append((b["id"], wording))
            pool_fit = [w for w in got if w in POOL_SET]
            if len(pool_fit) != b["fit_pool"]:
                wrong.append((b["id"], "fit_pool"))
        self.assertEqual(wrong, [])
        self.assertEqual(sum(len(BOARDS[s]) for s in SPLITS), 21300)

    def test_pool_lexicon_matches_fit_pool(self):
        # The Lexicon over pool.txt, as the Proposer rows use it.
        wrong = [b["id"] for b in all_boards()
                 if len(game.fitting_by_notes(game.parse_notes(game.notes(b["history"])), LP)) != b["fit_pool"]]
        self.assertEqual(wrong, [])

    def test_random_boards_every_form(self):
        rng = random.Random(20261208)
        repeats = [w for w in CLEAN if len(set(w)) < 5]
        wrong = []
        for k in range(2000):
            secret = rng.choice(repeats if k % 2 else CLEAN)
            h = []
            for _ in range(rng.randint(1, 6)):
                g = rng.choice(repeats if rng.random() < 0.5 else CLEAN)
                h.append((g, game.clue(g, secret)))
            truth = LV.fitting(h)
            if secret not in truth:
                wrong.append((k, "secret"))
            for form in game.NOTE_FORMS:
                wording, words = form_parts(form)
                text = game.notes(h, wording, words)
                if game.fitting_by_notes(game.parse_notes(text), LV) != truth:
                    wrong.append((k, form, text))
        self.assertEqual(wrong[:5], [])


def canon(parsed, with_out):
    """The parts as sets and a multiset, so the two wordings compare."""
    return (parsed["fixed"], Counter(parsed["has"]), [set(b) for b in parsed["bans"]], set(parsed["only"]),
            set(parsed["out"]) if with_out else None)


class RoundTrip(unittest.TestCase):
    def test_every_board_every_form(self):
        wrong = []
        for b in all_boards():
            h = b["history"]
            for form in game.NOTE_FORMS:
                wording, words = form_parts(form)
                text = game.notes(h, wording, words)
                parsed = game.parse_notes(text)
                if game.render_notes(parsed, wording) != text or parsed["wording"] != wording:
                    wrong.append((b["id"], form, "round trip"))
                if (parsed["words"] is None) != (not words or not h):
                    wrong.append((b["id"], form, "words"))
                if words and h and parsed["words"] != tuple(g for g, _ in h):
                    wrong.append((b["id"], form, "guess words"))
            facts = game.facts(h)
            notes_parse = game.parse_notes(game.notes(h, "notes"))
            regex_parse = game.parse_notes(game.notes(h, "regex"))
            if {k: v for k, v in notes_parse.items() if k != "wording"} != {**facts, "words": facts["words"] or None}:
                wrong.append((b["id"], "facts"))
            opened = None in notes_parse["fixed"]
            if canon(notes_parse, opened) != canon(regex_parse, opened):
                wrong.append((b["id"], "wordings"))
        self.assertEqual(wrong[:5], [])

    def test_proposer_round_trip(self):
        rng = random.Random(7)
        for b in BOARDS["valid"][:200]:
            for form in game.NOTE_FORMS:
                text = game.notes(b["history"], *form_parts(form))
                tried = rng.sample(CLEAN, rng.randint(0, 4))
                fix = tried[0] if tried and rng.random() < 0.5 else None
                self.assertEqual(game.parse_proposer(game.render_proposer(text, tried, fix)), (text, fix, tried))


class Refusals(unittest.TestCase):
    def test_parse_notes_refuses(self):
        for text in [
            "",
            None,
            "_ l _ _ e | has o",                                          # no out part
            "lunar | _ l _ _ e | has o | spot 2 not x | out -",           # a ban on a fixed spot
            "_ _ _ _ _ | has - | spot 3 not a | spot 1 not b | out -",     # spots out of order
            "_ _ _ _ _ | has - | spot 3 not a | spot 3 not b | out -",     # a spot twice
            "^[^ba]....$",                                                # class not in a to z order
            "^[^aa]....$",                                                # a letter twice in a class
            "_ _ _ _ _ | has - | out a a",                                # out letter twice
            "_ _ _ _ _ | has - | spot 1 not a a | out -",                  # ban letter twice
            "_ _ _ _ _ | has - | only 1 a | only 2 a | out -",            # two counts for one letter
            "^.....$ only 1 a only 2 a",
            E1_NOTES + " ",                                               # trailing space
            " " + E1_NOTES,
            E1_NOTES.upper(),
            "lunar olive | _ l _ _ | has o | out -",                      # four spots
            "lunar olive | _ l _ _ e _ | has o | out -",                  # six spots
            "lunar olive | _ l _ _ e | has o | spot 6 not a | out -",
            "lunar olive | _ l _ _ e | has o | only 0 a | out -",
            "lunar olive | _ l _ _ e | out u n a r i v | has o",          # parts out of order
            "lunar olive | _ l _ _ e | has o | out u n a r i v | spot 1 not l o",
            "lunar olive | _ l _ _ e | has | out -",
            "luna olive | _ l _ _ e | has o | out -",                     # a four-letter guess
            "lunar olive _ l _ _ e | has o | out -",
            "^[^ailnoruv]l[^ainruv][^ainruv]e",                           # no $
            "^[^]l...e$",
            "^....$",
            "^......$",
            "^.....$ has",
            "^.....$ has -",
            "lunar olive | ^.....$ | has o",
        ]:
            with self.assertRaises(ValueError, msg=repr(text)):
                game.parse_notes(text)

    def test_parse_proposer_refuses(self):
        for text in [
            "_ _ _ _ _ | has - | out - | fix whole w h o l x | tried whole",  # spelling differs
            "notes | tried",
            "notes | tried -  ",
            "notes | tried whole,probe",
            "notes | tried Whole",
            "notes",
            "",
            None,
        ]:
            with self.assertRaises(ValueError, msg=repr(text)):
                game.parse_proposer(text)

    def test_render_proposer_refuses_a_bad_fix(self):
        for fix in ("who", "WHOLE", "whole "):
            with self.assertRaises(ValueError):
                game.render_proposer(E1_NOTES, [], fix)

    def test_unknown_wording(self):
        with self.assertRaises(ValueError):
            game.notes(E1, "pattern")
        with self.assertRaises(ValueError):
            game.render_notes(game.facts(E1), "pattern")
        with self.assertRaises(ValueError):
            game.notes_form("pattern", True)


class Formats(unittest.TestCase):
    def test_names(self):
        self.assertEqual(game.NOTE_FORMS, ("notes", "notes-bare", "regex", "regex-bare"))
        self.assertEqual(game.READER_FORMATS, ("pairs-notes", "pairs-notes-bare", "pairs-regex", "pairs-regex-bare",
                                               "split-notes", "split-notes-bare", "split-regex", "split-regex-bare"))
        self.assertEqual(len(game.PROPOSER_FORMATS), 16)
        self.assertEqual(game.PROPOSER_FORMATS[:5], ("notes-list-random", "notes-list-az", "notes-one-random",
                                                     "notes-one-solver", "notes-bare-list-random"))
        self.assertEqual(game.PROPOSER_FORMATS[-1], "regex-bare-one-solver")
        self.assertEqual(game.SPLIT_TASKS, ("reader", "proposer"))
        self.assertEqual((game.PROPOSER_LIST, game.PROPOSER_MAX_TOKENS), (8, 48))
        self.assertEqual((game.READER_MAX_CHARS, game.READER_MAX_TOKENS), (256, 128))
        self.assertEqual(game.READER_CHARS, "abcdefghijklmnopqrstuvwxyz0123456789 _-|^$[].")

    def test_helpers(self):
        self.assertEqual(game.reader_format_parts("split-regex-bare"), ("split", "regex", False))
        self.assertEqual(game.reader_format_parts("pairs-notes"), ("pairs", "notes", True))
        self.assertEqual(game.proposer_format_parts("notes-bare-one-solver"), ("notes", False, "one-solver"))
        self.assertEqual(game.proposer_format_parts("regex-list-az"), ("regex", True, "list-az"))
        for fmt in game.READER_FORMATS:
            board_fmt, wording, words = game.reader_format_parts(fmt)
            self.assertEqual(f"{board_fmt}-{game.notes_form(wording, words)}", fmt)
        for fmt in game.PROPOSER_FORMATS:
            wording, words, target = game.proposer_format_parts(fmt)
            self.assertEqual(f"{game.notes_form(wording, words)}-{target}", fmt)
        for bad in ("pairs", "rows-notes", "notes", "pairs-notes-", "notes-list", "notes-one-best", "", "regex-bare"):
            with self.assertRaises(ValueError, msg=bad):
                game.reader_format_parts(bad)
            with self.assertRaises(ValueError, msg=bad):
                game.proposer_format_parts(bad)

    def test_reader_output_fits_its_shape(self):
        # Every gold note on every board uses only the Reader's characters and fits its length.
        longest = 0
        for b in all_boards():
            for form in game.NOTE_FORMS:
                text = game.notes(b["history"], *form_parts(form))
                self.assertTrue(set(text) <= set(game.READER_CHARS), text)
                self.assertFalse(text.startswith(" ") or text.endswith(" "), text)
                longest = max(longest, len(text))
        self.assertLessEqual(longest, game.READER_MAX_CHARS)


class RulesText(unittest.TestCase):
    def test_keys(self):
        self.assertEqual(tuple(game.READER_INSTRUCTIONS), game.READER_FORMATS)
        self.assertEqual(tuple(game.PROPOSER_INSTRUCTIONS), game.PROPOSER_FORMATS)

    def test_reader_text_holds_its_example_and_stays_short(self):
        for fmt, text in game.READER_INSTRUCTIONS.items():
            board_fmt, wording, words = game.reader_format_parts(fmt)
            self.assertIn(f"\n{game.render(game.EXAMPLE, board_fmt)} gives {game.notes(game.EXAMPLE, wording, words)}\n",
                          text, fmt)
            self.assertIn(f"\n{game.EMPTY_BOARD} gives {game.notes([], wording, words)}\n", text, fmt)
            self.assertTrue(text.endswith("\nWrite the notes only."), fmt)
            self.short(text, fmt)

    def test_proposer_text_holds_its_example_and_stays_short(self):
        answers = {"list-random": "globe slope close elope", "list-az": "close elope globe slope",
                   "one-random": "globe", "one-solver": "slope"}
        for fmt, text in game.PROPOSER_INSTRUCTIONS.items():
            wording, words, target = game.proposer_format_parts(fmt)
            first = game.notes(game.EXAMPLE, wording, words)
            self.assertIn(f"\n{first} | tried - gives {answers[target]}\n", text, fmt)
            self.assertIn(f"\n{first} | fix whole w h o l e | tried alone whole gives {answers[target]}\n", text, fmt)
            self.assertTrue(text.endswith("\nWrite the words only." if target.startswith("list")
                                          else "\nWrite the word only."), fmt)
            self.short(text, fmt)
        # The example answers follow the rules they teach.
        for answer in answers.values():
            for w in answer.split(" "):
                self.assertTrue(game.fits(w, game.EXAMPLE) and w in POOL_SET, w)
        self.assertEqual(answers["list-az"].split(" "), sorted(answers["list-az"].split(" ")))
        self.assertEqual(sorted(answers["list-random"].split(" ")), game.fitting_by_notes(game.facts(E1), LP))
        self.assertEqual(solver.load(WORDS).best(game.EXAMPLE), answers["one-solver"])
        self.assertFalse(game.fits("whole", game.EXAMPLE) or game.fits("alone", game.EXAMPLE))

    def short(self, text, fmt):
        # Short: under 1,400 characters and at most 20 lines.
        self.assertLess(len(text), 1400, fmt)
        self.assertLessEqual(text.count("\n") + 1, 20, fmt)
        self.assertNotIn("\r", text)

    def test_pairs_notes_text(self):
        self.assertEqual(game.READER_INSTRUCTIONS["pairs-notes"], "\n".join([
            "Five-letter word game note taker. The input is a board: every guess so far, each letter with a mark:",
            "2 means the letter is in that spot.",
            "1 means the letter is in the word, in another spot.",
            "0 means the letter is not in the word, or the word has no more copies of it than the copies marked "
            "2 or 1.",
            "Board: one line, oldest guess first, one space between guesses; each letter is followed by its mark. "
            "An empty board reads (no guesses yet).",
            "Write notes that hold everything the board says: a word fits the notes exactly when it fits the board.",
            "Notes are parts joined by \" | \", in this order:",
            "the guesses, oldest first;",
            "the five spots: the letter marked 2 there, or _;",
            "has, then each letter the word needs that is not in a spot yet, once per copy (has - for none);",
            "spot N not, then the letters of the word that cannot be in open spot N (only spots that have some);",
            "only N x, for each letter marked 0 beside copies marked 2 or 1: the word has exactly N copies of x;",
            "out, then the letters not in the word (out - for none).",
            "Inside a part, letters go in the order they first appear on the board.",
            "Examples:",
            "l1u0n0a0r0 o1l2i0v0e2 gives lunar olive | _ l _ _ e | has o | spot 1 not l o | out u n a r i v",
            "(no guesses yet) gives _ _ _ _ _ | has - | out -",
            "Write the notes only.",
        ]))

    def test_notes_list_random_text(self):
        self.assertEqual(game.PROPOSER_INSTRUCTIONS["notes-list-random"], "\n".join([
            "Five-letter word game word finder. The input is notes about the secret word, then the words already "
            "tried.",
            "The notes are parts joined by \" | \": the guesses so far; the five spots, a known letter or _; has: "
            "letters the word also needs, once per copy; spot N not: letters that cannot be in spot N; only N x: "
            "the word has exactly N copies of x; out: letters not in the word. - means none.",
            "On a repair, fix comes next, with a rejected word written whole and spelled out: keep its letters "
            "that the notes still need, in the spots where it has them, and find words that fit with them there.",
            "Last comes tried and every word already rejected, or tried -. Never write a tried word.",
            "Reply with up to 8 different common English words of five lowercase letters that fit the notes and "
            "were not tried, one space between words.",
            "Examples:",
            "lunar olive | _ l _ _ e | has o | spot 1 not l o | out u n a r i v | tried - gives globe slope close "
            "elope",
            "lunar olive | _ l _ _ e | has o | spot 1 not l o | out u n a r i v | fix whole w h o l e | tried alone "
            "whole gives globe slope close elope",
            "Write the words only.",
        ]))


class OldApi(unittest.TestCase):
    def test_old_names_unchanged(self):
        # sha256 of these values as they were before the split was added.
        blob = json.dumps([game.FORMATS, game.TEAM_FORMATS, game.TEAM_TASKS, game.INSTRUCTIONS,
                           game.TEAM_INSTRUCTIONS, game.EMPTY_BOARD, game.SYMBOLS, game.EXAMPLE], sort_keys=True)
        self.assertEqual(hashlib.sha256(blob.encode()).hexdigest(),
                         "7352eb0486c3c1533fff3f8523525dd98264b07a1c64f31dfa35096f7d8e56ac")


class Names(unittest.TestCase):
    def test_no_banned_names_in_the_new_files(self):
        texts = {}
        for name in ("game.py", "test_split_game.py"):
            with open(os.path.join(HERE, name), encoding="utf-8") as f:
                texts[name] = f.read()
        texts.update({f"reader {k}": v for k, v in game.READER_INSTRUCTIONS.items()})
        texts.update({f"proposer {k}": v for k, v in game.PROPOSER_INSTRUCTIONS.items()})
        for name, text in texts.items():
            text = text.lower()
            for bad in (w[::-1] for w in ("eldrow", "semit kroy wen", "edom drah")):
                self.assertNotIn(bad, text, name)
            self.assertIsNone(re.search(r"\bn" + "yt\\b", text), name)

    def test_lf_only(self):
        for name in ("game.py", "test_split_game.py"):
            with open(os.path.join(HERE, name), "rb") as f:
                self.assertNotIn(b"\r", f.read(), name)


if __name__ == "__main__":
    unittest.main()
