"""Tests for game.py.

    python -I -m unittest discover -s fiveletter -p "test_*.py"
"""

import os
import random
import re
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import game  # noqa: E402

# The worked example: the secret word is globe.
BOARD = [("lunar", (1, 0, 0, 0, 0)), ("olive", (1, 2, 0, 0, 2))]


def m(s):
    """"12002" -> (1, 2, 0, 0, 2)."""
    return tuple(int(c) for c in s)


def other_clue(guess, answer):
    """A second clue, written apart from game.clue: it counts per letter.

    For each letter: the 2s are the spots where guess and answer agree. Of the
    other copies of that letter in the guess, the leftmost k get 1, where k is
    the smaller of how many such copies there are and how many copies of the
    letter the answer has beyond its 2s. The rest get 0.
    """
    marks = [0] * 5
    for c in set(guess):
        spots = [i for i in range(5) if guess[i] == c]
        exact = [i for i in spots if answer[i] == c]
        rest = [i for i in spots if answer[i] != c]
        for i in exact:
            marks[i] = 2
        k = min(len(rest), answer.count(c) - len(exact))
        for i in rest[:k]:
            marks[i] = 1
    return tuple(marks)


class Clue(unittest.TestCase):
    # Each case worked by hand from the two-pass rule. "Pass 1" lists the 2s
    # and the answer letters left unused; "pass 2" walks the other spots left
    # to right.
    CASES = [
        # lunar/globe. Pass 1: no spot agrees; unused g l o b e.
        # Pass 2: l is unused -> 1; u n a r are not in globe -> 0.
        ("lunar", "globe", "10000"),
        # olive/globe. Pass 1: l (spot 2) and e (spot 5) agree -> 2; unused g o b.
        # Pass 2: o unused -> 1; i, v -> 0.
        ("olive", "globe", "12002"),
        # steel/sleet. Pass 1: s, e, e agree (spots 1, 3, 4); unused l, t.
        # Pass 2: t (spot 2) -> 1; l (spot 5) -> 1.
        ("steel", "sleet", "21221"),
        # eerie/steel. Pass 1: none; unused s t e e l.
        # Pass 2: e -> 1, e -> 1 (both e used), r -> 0, i -> 0, e -> 0.
        ("eerie", "steel", "11000"),
        # geese/elegy. Pass 1: e (spot 3) agrees; unused e l g y.
        # Pass 2: g -> 1; e (spot 2) -> 1 (last e used); s -> 0; e (spot 5) -> 0.
        ("geese", "elegy", "11200"),
        # llama/allay. Pass 1: l (spot 2) agrees; unused a l a y.
        # Pass 2: l (spot 1) -> 1; a (spot 3) -> 1; m -> 0; a (spot 5) -> 1.
        ("llama", "allay", "12101"),
        # abbey/babes. Pass 1: b (spot 3) and e (spot 4) agree; unused b a s.
        # Pass 2: a -> 1; b (spot 2) -> 1; y -> 0.
        ("abbey", "babes", "11220"),
        # speed/erase. Pass 1: none; unused e r a s e.
        # Pass 2: s -> 1; p -> 0; e -> 1; e -> 1 (second e); d -> 0.
        ("speed", "erase", "10110"),
        # mamma/madam. Pass 1: m (spot 1) and a (spot 2) agree; unused d a m.
        # Pass 2: m (spot 3) -> 1 (last m used); m (spot 4) -> 0; a (spot 5) -> 1.
        ("mamma", "madam", "22101"),
        # array/radar. Pass 1: a (spot 4) agrees; unused r a d r.
        # Pass 2: a (spot 1) -> 1; r (spot 2) -> 1; r (spot 3) -> 1 (both r used); y -> 0.
        ("array", "radar", "11120"),
        # which/which: every spot agrees.
        ("which", "which", "22222"),
        # One copy 2, the other 0: hello/world. Pass 1: l (spot 4) agrees;
        # unused w o r d. Pass 2: h, e -> 0; l (spot 3) -> 0, no l left; o -> 1.
        ("hello", "world", "00021"),
        # One copy 1, the other 0: speed/abide. Pass 1: none; unused a b i d e.
        # Pass 2: s, p -> 0; e (spot 3) -> 1; e (spot 4) -> 0; d -> 1.
        ("speed", "abide", "00101"),
        # Both copies 1: otter/tasty. Pass 1: none; unused t a s t y.
        # Pass 2: o -> 0; t -> 1; t -> 1; e, r -> 0.
        ("otter", "tasty", "01100"),
    ]

    def test_hand_worked_cases(self):
        for guess, answer, want in self.CASES:
            with self.subTest(guess=guess, answer=answer):
                self.assertEqual(game.clue(guess, answer), m(want))
                self.assertEqual(other_clue(guess, answer), m(want))

    def test_matches_a_second_implementation_on_random_pairs(self):
        rng = random.Random(20261206)
        alphabet = "abcdef"  # six letters, so most words repeat a letter
        for _ in range(200_000):
            guess = "".join(rng.choice(alphabet) for _ in range(5))
            answer = "".join(rng.choice(alphabet) for _ in range(5))
            if game.clue(guess, answer) != other_clue(guess, answer):
                self.fail(f"{guess} vs {answer}: {game.clue(guess, answer)} "
                          f"!= {other_clue(guess, answer)}")

    def test_wrong_length_raises(self):
        for guess, answer in [("lunar", "glob"), ("luna", "globe"), ("", "")]:
            with self.assertRaises(ValueError):
                game.clue(guess, answer)


class Fits(unittest.TestCase):
    def test_worked_example(self):
        for word in ("close", "slope", "globe"):
            with self.subTest(word=word):
                self.assertTrue(game.fits(word, BOARD))
                self.assertIsNone(game.first_break(word, BOARD))
        for word in ("whole", "probe", "alone", "olive"):
            with self.subTest(word=word):
                self.assertFalse(game.fits(word, BOARD))
                self.assertIsNotNone(game.first_break(word, BOARD))

    def test_marks_as_digit_strings(self):
        board = [("lunar", "10000"), ("olive", "12002")]
        self.assertTrue(game.fits("close", board))
        self.assertFalse(game.fits("whole", board))

    def test_empty_board_fits_everything(self):
        self.assertTrue(game.fits("zzzzz", []))
        self.assertIsNone(game.first_break("zzzzz", []))

    def test_bad_marks_raise(self):
        for marks in ["1000", "100003", (1, 0, 0, 0, 3), "1000x"]:
            with self.subTest(marks=marks), self.assertRaises(ValueError):
                game.fits("close", [("lunar", marks)])


def reason_holds(word, guess, marks, reason):
    """True when a first_break reason is a true statement about word and this guess."""
    marked = lambda c: sum(1 for g, x in zip(guess, marks) if g == c and x > 0)  # noqa: E731
    zero = lambda c: any(g == c and x == 0 for g, x in zip(guess, marks))  # noqa: E731
    r = re.fullmatch(r"(\w) must be in spot (\d) \(guess \d+\)", reason)
    if r:
        c, i = r[1], int(r[2]) - 1
        return guess[i] == c and marks[i] == 2 and word[i] != c
    r = re.fullmatch(r"the word has no (\w) \(guess \d+\)", reason)
    if r:
        c = r[1]
        return c in guess and marked(c) == 0 and c in word
    r = re.fullmatch(r"(\w) cannot be in spot (\d) \(guess \d+\)", reason)
    if r:
        c, i = r[1], int(r[2]) - 1
        return guess[i] == c and marks[i] != 2 and word[i] == c
    r = re.fullmatch(r"the word must contain (\w) \(guess \d+\)", reason)
    if r:
        return marked(r[1]) == 1 and r[1] not in word
    r = re.fullmatch(r"the word needs at least (\d) copies of (\w) \(guess \d+\)", reason)
    if r:
        n, c = int(r[1]), r[2]
        return n >= 2 and marked(c) == n and word.count(c) < n
    r = re.fullmatch(r"the word has exactly (\d) cop(?:y|ies) of (\w) \(guess \d+\)", reason)
    if r:
        n, c = int(r[1]), r[2]
        return n == marked(c) >= 1 and zero(c) and word.count(c) > n
    r = re.fullmatch(r"no word fits guess \d+: its marks put the (\w) of spot (\d) in the "
                     r"word but not the (\w) of spot (\d), and the earlier copy always "
                     r"counts first", reason)
    if r:
        c, j, i = r[1], int(r[2]) - 1, int(r[4]) - 1
        return (r[3] == c and i < j and guess[i] == guess[j] == c
                and marks[i] == 0 and marks[j] == 1)
    return False


class FirstBreak(unittest.TestCase):
    def test_every_kind_of_reason(self):
        cases = [
            # whole fits guess 1, but has h in spot 2 where olive's l is a 2.
            ("whole", BOARD, (1, "l must be in spot 2 (guess 2)")),
            # alone has n, which lunar marks 0 with no 1 or 2.
            ("alone", BOARD, (0, "the word has no n (guess 1)")),
            # olsde has o in spot 1, where olive's o is a 1, and fits the rest.
            ("olsde", BOARD,
             (1, "o cannot be in spot 1 (guess 2)")),
            # probe has r, which lunar marks 0 (it also lacks the l lunar marks 1).
            ("probe", BOARD, (0, "the word has no r (guess 1)")),
            # ghost has no l, which lunar marks 1.
            ("ghost", [("lunar", "10000")], (0, "the word must contain l (guess 1)")),
            # eerie/level gives 12000: e in spot 2, exactly 2 e, none in spot 1
            # or 5. beeef passes every other check but has 3 e.
            ("beeef", [("eerie", "12000")],
             (0, "the word has exactly 2 copies of e (guess 1)")),
            # eerie/steel gives 11000: at least 2 e, none in spots 1, 2 or 5.
            ("abeyx", [("eerie", "11000")],
             (0, "the word needs at least 2 copies of e (guess 1)")),
            # speed/abide gives 00101: one e marked 1 and the other 0, so
            # exactly one e, in neither spot 3 nor spot 4.
            ("xdeey", [("speed", "00101")],
             (0, "e cannot be in spot 3 (guess 1)")),
            ("eedxy", [("speed", "00101")],
             (0, "the word has exactly 1 copy of e (guess 1)")),
            # A 0 on an l that also has a 2 (hello/world): the word has one l.
            ("wolld", [("hello", "00021")],
             (0, "l cannot be in spot 3 (guess 1)")),
            ("lowld", [("hello", "00021")],
             (0, "the word has exactly 1 copy of l (guess 1)")),
            # Marks no word can get: a 1 after a 0 for the same letter.
            ("qqqaq", [("aabcd", "01000")],
             (0, "no word fits guess 1: its marks put the a of spot 2 in the word "
                 "but not the a of spot 1, and the earlier copy always counts first")),
            # The first guess broken is the one reported.
            ("abcde", [("fghij", "00000"), ("abcdx", "00000"), ("abcdy", "00000")],
             (1, "the word has no a (guess 2)")),
        ]
        for word, board, want in cases:
            with self.subTest(word=word, board=board):
                self.assertFalse(game.fits(word, board))
                self.assertEqual(game.first_break(word, board), want)
                self.assertTrue(reason_holds(word, board[want[0]][0],
                                             game._marks(board[want[0]][1]), want[1]))

    def test_none_exactly_when_fits_on_random_boards(self):
        rng = random.Random(7)
        alphabet = "abcdef"
        word5 = lambda: "".join(rng.choice(alphabet) for _ in range(5))  # noqa: E731
        kinds = set()
        for trial in range(30_000):
            answer = word5()
            history = []
            for _ in range(rng.randint(1, 4)):
                guess = word5()
                marks = game.clue(guess, answer)
                if trial % 3 == 0:  # some boards carry marks no answer gives
                    marks = tuple(rng.randint(0, 2) for _ in range(5))
                history.append((guess, marks))
            word = answer if trial % 5 == 0 else word5()
            got = game.first_break(word, history)
            self.assertEqual(got is None, game.fits(word, history), (word, history))
            if got is not None:
                k, reason = got
                # k is the first guess the word breaks.
                broken = [i for i, (g, ms) in enumerate(history) if game.clue(g, word) != ms]
                self.assertEqual(k, broken[0])
                self.assertNotIn("would get the marks", reason)  # the fallback
                guess, marks = history[k]
                self.assertTrue(reason_holds(word, guess, game._marks(marks), reason),
                                (word, guess, marks, reason))
                kinds.add(next(w for w in ("must be in spot", "has no", "cannot be in spot",
                                           "must contain", "needs at least", "exactly",
                                           "no word fits") if w in reason))
        self.assertEqual(kinds, {"must contain", "needs at least", "must be in spot", "has no",
                                 "cannot be in spot", "exactly", "no word fits"})


class Board(unittest.TestCase):
    PAIRS = "l1u0n0a0r0 o1l2i0v0e2"
    SPLIT = "lunar 10000 olive 12002"
    ROWS = "1. l u n a r\n   * . . . .\n2. o l i v e\n   * + . . +"

    def test_render_the_worked_example(self):
        self.assertEqual(game.render(BOARD, "pairs"), self.PAIRS)
        self.assertEqual(game.render(BOARD, "split"), self.SPLIT)
        self.assertEqual(game.render(BOARD, "rows"), self.ROWS)
        self.assertEqual(game.render([("lunar", "10000"), ("olive", "12002")], "rows"), self.ROWS)

    def test_parse_the_worked_example(self):
        self.assertEqual(game.parse(self.PAIRS), BOARD)
        self.assertEqual(game.parse(self.SPLIT), BOARD)
        self.assertEqual(game.parse(self.ROWS), BOARD)

    def test_empty_board(self):
        for fmt in game.FORMATS:
            self.assertEqual(game.render([], fmt), game.EMPTY_BOARD)
        self.assertEqual(game.EMPTY_BOARD, "(no guesses yet)")
        self.assertEqual(game.parse(game.EMPTY_BOARD), [])
        self.assertEqual(game.parse("  (no guesses yet)\n"), [])

    def test_ten_or_more_guesses_keep_the_marks_under_the_letters(self):
        history = [("lunar", "10000")] * 10
        lines = game.render(history, "rows").split("\n")
        self.assertEqual(lines[18], "10. l u n a r")
        self.assertEqual(lines[19], "    * . . . .")
        self.assertEqual(game.parse("\n".join(lines)), [("lunar", (1, 0, 0, 0, 0))] * 10)

    def test_round_trips_on_random_histories(self):
        rng = random.Random(11)
        for _ in range(3_000):
            history = [("".join(rng.choice(game.LETTERS) for _ in range(5)),
                        tuple(rng.randint(0, 2) for _ in range(5)))
                       for _ in range(rng.randint(0, 14))]
            for fmt in game.FORMATS:
                text = game.render(history, fmt)
                self.assertEqual(game.parse(text), history)
                self.assertEqual(game.parse("\n  " + text + " \n"), history)
                self.assertEqual(game.render(game.parse(text), fmt), text)

    def test_trailing_newline_and_surrounding_whitespace(self):
        self.assertEqual(game.parse(self.PAIRS + "\n"), BOARD)
        self.assertEqual(game.parse("\n " + self.SPLIT + " \n"), BOARD)
        self.assertEqual(game.parse(" \t" + self.PAIRS + "  "), BOARD)
        self.assertEqual(game.parse(self.ROWS + "\n"), BOARD)
        self.assertEqual(game.parse("\n" + self.ROWS + "\n\n"), BOARD)

    def test_parse_rejects_anything_else(self):
        bad = [
            "",
            "no guesses yet",
            "(No guesses yet)",
            "l1u0n0a0r",                       # too short
            "l1u0n0a0r0o",                     # too long
            "l1u0n0a0r0o1l2i0v0e2",            # no space between guesses
            "l1u0n0a0r0  o1l2i0v0e2",          # two spaces
            "l1u0n0a0r0\no1l2i0v0e2",          # a newline between guesses
            "l1u0n0a0r3",                      # bad mark
            "L1u0n0a0r0",                      # a capital letter
            "l+u.n.a.r.",                      # rows marks in pairs
            "lunar",                           # split: marks missing
            "lunar 1000",                      # split: four marks
            "lunar 10003",                     # split: bad mark
            "Lunar 10000",                     # split: a capital letter
            "lunar  10000",                    # split: two spaces
            "lunar 10000 olive",               # split: second marks missing
            "lunar 10000\nolive 12002",        # split: a newline between guesses
            "lunar 10000 o1l2i0v0e2",          # mixed formats
            "10000 lunar",                     # split: marks first
            "1. l u n a r",                    # marks missing
            "1. l u n a r\n   * . . . 0",      # pairs mark in rows
            "1. l u n a r\n   * . . .",        # four marks
            "1. lunar\n   * . . . .",          # letters not spaced
            "1. L u n a r\n   * . . . .",      # a capital letter
            "2. l u n a r\n   * . . . .",      # numbered wrong
            "1. l u n a r\n  * . . . .",       # marks not under the letters
            "1. l u n a r\n    * . . . .",
            "1. l u n a r\n   *  . . . .",
            "1. l u n a r\n   * . . . .\no1l2i0v0e2",   # mixed formats
            "l1u0n0a0r0\n   * . . . .",                 # mixed formats
            "1. l u n a r\n   * . . . .\n\n2. o l i v e\n   * + . . +",  # a blank line
            "1. l u n a r\r\n   * . . . .",    # a carriage return inside
            "1. l u n a r\n   * . . . .\n2. o l i v e",
            "1. l u n a r\n   * . . . .\n1. o l i v e\n   * + . . +",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(ValueError):
                game.parse(text)

    def test_render_rejects_bad_input(self):
        for history, fmt in [
            ([("Lunar", "10000")], "pairs"),
            ([("luna", "10000")], "rows"),
            ([("lunar", "1000")], "pairs"),
            ([("lunar", "10003")], "rows"),
            ([("lunar", "1000")], "split"),
            ([("Lunar", "10000")], "split"),
            ([("lunar", "10000")], "grid"),
        ]:
            with self.subTest(history=history, fmt=fmt), self.assertRaises(ValueError):
                game.render(history, fmt)


class Instructions(unittest.TestCase):
    def test_one_text_per_format(self):
        self.assertEqual(set(game.INSTRUCTIONS), set(game.FORMATS))

    def test_each_text_shows_the_worked_example_in_its_format(self):
        for fmt in game.FORMATS:
            text = game.INSTRUCTIONS[fmt]
            with self.subTest(fmt=fmt):
                self.assertIn("\n" + game.render(BOARD, fmt) + "\n", text)
                self.assertIn("close fits; whole does not", text)
                self.assertIn(game.EMPTY_BOARD, text)
                prose = text.replace(game.render(BOARD, fmt), "")
                self.assertLess(len(prose.split()), 130)

    def test_the_texts_differ_only_where_the_format_differs(self):
        # Put every text in one shape: the pairs example board, and the marks
        # written as 2, 1 and 0. Then only the line that describes the board
        # may differ.
        swap = {"+": "2", "*": "1", ".": "0"}
        shaped = {}
        for fmt in game.FORMATS:
            text = game.INSTRUCTIONS[fmt].replace(game.render(BOARD, fmt), game.render(BOARD, "pairs"))
            lines = text.split("\n")
            if fmt == "rows":
                # Swap a mark symbol where it stands as a word of its own.
                # A symbol that ends a sentence carries the full stop: "*." reads "1.".
                swap.update({k + ".": v + "." for k, v in list(swap.items())})
                lines = [" ".join(swap.get(w, w) for w in line.split(" ")) for line in lines]
            shaped[fmt] = lines
        first = shaped[game.FORMATS[0]]
        for fmt, lines in shaped.items():
            self.assertEqual(len(lines), len(first), fmt)
            for x, y in zip(first, lines):
                if x.startswith("Board:"):
                    self.assertTrue(y.startswith("Board:"), fmt)
                    self.assertEqual(x.split(". ")[-1], y.split(". ")[-1], fmt)  # the empty-board sentence
                else:
                    self.assertEqual(x, y, fmt)


if __name__ == "__main__":
    unittest.main()
