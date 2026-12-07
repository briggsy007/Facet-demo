"""Tests for solver.py. They use small word lists written here, not words/.

    python -I -m unittest discover -s fiveletter -p "test_*.py"
"""

import contextlib
import hashlib
import io
import json
import os
import random
import sys
import tempfile
import unittest
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import game  # noqa: E402
import solver  # noqa: E402

POOL = sorted(set("""
bakes cakes lakes makes males mazes light might night sight tight sighs fight
crane crate trace grace brace bread break bleak steak stake skate slate plate
place plane plank blank flank crank drank drink brink brine bride pride prime
crime grime globe close slope whole probe alone olive lunar
""".split()))

# Worked by hand below, in HandWorked.
HAND = ["bakes", "cakes", "lakes", "makes", "males", "mazes"]


def other_ranking(pool, history):
    """The solver's order, worked out apart from solver.py: (word, groups, sum of squares)."""
    cands = [w for w in pool if game.fits(w, history)]
    out = []
    for g in cands:
        sizes = Counter(game.clue(g, c) for c in cands).values()
        out.append((g, len(sizes), sum(n * n for n in sizes)))
    return sorted(out, key=lambda s: (-s[1], s[2], s[0]))


def random_boards(pool, seed, n):
    """n boards from games played by random fitting pool moves, some opened by a non-pool word."""
    rng = random.Random(seed)
    s = solver.Solver(pool)
    boards = []
    while len(boards) < n:
        answer = rng.choice(pool)
        first = "".join(rng.choice(game.LETTERS) for _ in range(5)) if rng.random() < 0.3 else None
        history = s.play(answer, first=first, choose=lambda h, c: rng.choice(c))
        boards.extend(history[:k] for k in range(len(history)))
    return boards[:n]


def run_main(argv, s, stdin=""):
    out, err = io.StringIO(), io.StringIO()
    old = sys.stdin
    sys.stdin = io.StringIO(stdin)
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = solver.main(argv, solver=s)
    finally:
        sys.stdin = old
    return code, out.getvalue(), err.getvalue()


class Code(unittest.TestCase):
    def test_each_clue_has_its_own_base_3_number(self):
        self.assertEqual(sorted(solver._CODE.values()), list(range(243)))
        self.assertEqual(solver._CODE[(1, 0, 0, 0, 0)], 81)
        self.assertEqual(solver._CODE[(0, 0, 0, 0, 2)], 2)
        self.assertEqual(solver.SOLVED, 242)


class HandWorked(unittest.TestCase):
    """The pool bakes cakes lakes makes males mazes, on the empty board.

    males: bakes 02022, cakes 02022, lakes 02122 (l is in lakes, not in spot 3),
           makes 22022, mazes 22022, males 22222
           -> 4 groups of sizes 2 1 2 1, sum of squares 10
    lakes: bakes 02222, cakes 02222, makes 02222, males 12022, mazes 02022,
           lakes 22222 -> 4 groups of sizes 3 1 1 1, sum of squares 12
    bakes: cakes 02222, lakes 02222, makes 02222, males 02022, mazes 02022,
           bakes 22222 -> 3 groups of sizes 3 2 1, sum of squares 14
    cakes, makes and mazes also split 3 2 1 (makes: bakes cakes lakes 02222,
    males mazes 22022; mazes: bakes cakes lakes 02022, makes males 22022).
    So males beats lakes on the sum of squares, lakes beats bakes on groups,
    and bakes, cakes, makes, mazes follow in alphabetical order.
    """

    ORDER = ["males", "lakes", "bakes", "cakes", "makes", "mazes"]

    def test_the_best_split(self):
        s = solver.Solver(HAND)
        self.assertEqual(s.best([]), "males")
        self.assertEqual(s.ranked([], 6), self.ORDER)
        self.assertEqual(s.openers(6), self.ORDER)
        self.assertEqual(s.opener_scores(3), [("males", 4, 10), ("lakes", 4, 12), ("bakes", 3, 14)])

    def test_the_best_split_on_a_board(self):
        # ppppp marks 00000 on every word here, so all six still fit and plank
        # does not, and the order is the same as on the empty board.
        s = solver.Solver(HAND + ["plank"])
        board = [("ppppp", (0, 0, 0, 0, 0))]
        self.assertEqual(s.candidates(board), sorted(HAND))
        self.assertEqual(s.best(board), "males")
        self.assertEqual(s.ranked(board, 6), self.ORDER)


class SmallBoards(unittest.TestCase):
    def test_three_candidates_are_scored(self):
        # males marks 02022 on both rakes and takes: 2 groups. rakes and takes
        # tell all three apart: 3 groups. So rakes, not the alphabetical males.
        self.assertEqual(solver.Solver(["males", "rakes", "takes"]).best([]), "rakes")

    def test_two_candidates_take_the_first_in_alphabetical_order(self):
        self.assertEqual(solver.Solver(["takes", "males"]).best([]), "males")
        self.assertEqual(solver.Solver(["rakes", "takes"]).best([]), "rakes")
        s = solver.Solver(POOL)
        seen = 0
        for board in random_boards(POOL, 3, 400):
            cands = s.candidates(board)
            if len(cands) == 2:
                seen += 1
                self.assertEqual(s.best(board), cands[0])
                self.assertEqual(s.ranked(board, 5), cands)
        self.assertGreater(seen, 10)

    def test_one_candidate(self):
        s = solver.Solver(POOL)
        board = [("lakes", game.clue("lakes", "males"))]
        self.assertEqual(s.candidates(board), ["males"])
        self.assertEqual(s.best(board), "males")
        self.assertEqual(s.ranked(board, 3), ["males"])

    def test_a_board_no_pool_word_fits(self):
        s = solver.Solver(POOL)
        with self.assertRaises(ValueError):
            s.best([("lakes", (2, 2, 2, 2, 1))])


class Best(unittest.TestCase):
    def test_best_always_fits(self):
        s = solver.Solver(POOL)
        boards = random_boards(POOL, 1, 600)
        self.assertGreater(len({len(b) for b in boards}), 3)
        for board in boards:
            move = s.best(board)
            self.assertIn(move, POOL)
            self.assertTrue(game.fits(move, board), (board, move))
            # best_of gives the same move from the fitting words, in any order.
            self.assertEqual(s.best_of(list(reversed(s.candidates(board)))), move)

    def test_ranked_matches_a_second_ranking(self):
        s = solver.Solver(POOL)
        for board in random_boards(POOL, 2, 300):
            want = [w for w, _, _ in other_ranking(POOL, board)]
            self.assertEqual(s.ranked(board, 1000), want, board)
            self.assertEqual(s.ranked(board, 3), want[:3])
            self.assertEqual(s.best(board), want[0] if len(want) > 2 else min(want))
        self.assertEqual(s.openers(10), [w for w, _, _ in other_ranking(POOL, [])][:10])
        self.assertEqual(s.openers(10), s.ranked([], 10))

    def test_with_and_without_the_clue_table(self):
        cold = solver.Solver(POOL)
        # Leave out boards every pool word fits: their moves come from the first-move scores.
        boards = [b for b in random_boards(POOL, 4, 200) if len(cold.candidates(b)) < len(POOL)]
        self.assertGreater(len(boards), 100)
        before = [cold.ranked(b, 1000) for b in boards]
        self.assertIsNone(cold._table)
        cold.openers(1)
        self.assertIsNotNone(cold._table)
        self.assertEqual([cold.ranked(b, 1000) for b in boards], before)


class Play(unittest.TestCase):
    def check_game(self, history, answer):
        self.assertLessEqual(len(history), solver.MAX_MOVES)
        self.assertEqual(history[-1], (answer, (2, 2, 2, 2, 2)))
        for k, (guess, marks) in enumerate(history):
            self.assertEqual(marks, game.clue(guess, answer))
            self.assertTrue(game.fits(guess, history[:k]), (history, k))
            if k < len(history) - 1:
                self.assertNotEqual(marks, (2, 2, 2, 2, 2))

    def test_every_answer_with_best(self):
        s = solver.Solver(POOL)
        for answer in POOL:
            self.check_game(s.play(answer), answer)

    def test_given_first_moves(self):
        s = solver.Solver(POOL)
        for first in ("lunar", "zzzzz", "males"):
            for answer in POOL:
                history = s.play(answer, first=first)
                self.assertEqual(history[0][0], first)
                self.check_game(history, answer)

    def test_another_policy(self):
        s = solver.Solver(POOL)
        rng = random.Random(7)
        seen = []

        def choose(history, cands):
            self.assertEqual(cands, s.candidates(history))
            seen.append(len(history))
            return rng.choice(cands)

        for answer in POOL:
            self.check_game(s.play(answer, choose=choose), answer)
        self.assertIn(0, seen)

    def test_the_safety_stop(self):
        # aaaaa, bbbbb, ... with no letter of the secret word: each marks 00000
        # and fits the ones before it, so the game never ends.
        s = solver.Solver(POOL)
        spare = [c * 5 for c in game.LETTERS if c not in "males"]
        with self.assertRaises(RuntimeError):
            s.play("males", choose=lambda h, c: spare[len(h)])

    def test_bad_moves_are_refused(self):
        s = solver.Solver(POOL)
        with self.assertRaises(ValueError):
            s.play("nosuch")
        with self.assertRaises(ValueError):
            s.play("zzzzz")  # not a pool word
        with self.assertRaises(ValueError):
            s.play("males", first="Males")
        with self.assertRaises(ValueError):
            s.play("males", first="lakes", choose=lambda h, c: "lakes")  # does not fit
        with self.assertRaises(ValueError):
            s.play("males", first="lakes", choose=lambda h, c: "bakes")  # k is marked 0


class Hold(unittest.TestCase):
    # Plain words stand in for held ones here.
    def test_the_pool_must_not_hold_a_held_word(self):
        with self.assertRaises(ValueError):
            solver.Solver(POOL, hold={solver.digest("males")})

    def test_play_refuses_a_held_move(self):
        s = solver.Solver(HAND, hold={solver.digest("zzzzz")})
        with self.assertRaises(ValueError):
            s.play("males", first="zzzzz")
        with self.assertRaises(ValueError):
            s.play("males", choose=lambda h, c: "zzzzz")
        self.assertEqual(s.play("males")[-1][0], "males")

    def test_digest(self):
        self.assertEqual(solver.digest("males"),
                         hashlib.sha256(b"males").hexdigest())


class Determinism(unittest.TestCase):
    def test_same_pool_same_output(self):
        shuffled = POOL[:]
        random.Random(5).shuffle(shuffled)
        a = json.dumps(solver.Solver(POOL).stats())
        b = json.dumps(solver.Solver(shuffled + POOL[:4]).stats())
        self.assertEqual(a, b)

    def test_same_board_same_move(self):
        s, t = solver.Solver(POOL), solver.Solver(list(reversed(POOL)))
        t.openers(1)  # one with the clue table, one without
        for board in random_boards(POOL, 6, 200):
            self.assertEqual(s.best(board), t.best(board))
            self.assertEqual(s.best(board), s.best(board))


class Stats(unittest.TestCase):
    def test_stats(self):
        s = solver.Solver(POOL)
        r = s.stats()
        lengths = [len(s.play(w)) for w in POOL]
        self.assertEqual(r["games"], len(POOL))
        self.assertEqual(sum(r["histogram"].values()), len(POOL))
        self.assertEqual(r["histogram"], {str(n): c for n, c in sorted(Counter(lengths).items())})
        self.assertEqual(r["max_moves"], max(lengths))
        self.assertEqual(r["mean_moves"], round(sum(lengths) / len(POOL), 4))
        self.assertEqual(r["solved_within_8"], round(sum(n <= 8 for n in lengths) / len(POOL), 4))
        self.assertEqual(r["opener"], s.openers(1)[0])
        self.assertEqual([o["word"] for o in r["openers"]], s.openers(20))
        self.assertTrue(all(s.play(w)[0][0] == r["opener"] for w in POOL))


class Cli(unittest.TestCase):
    def test_board_in_either_format(self):
        s = solver.Solver(POOL)
        board = [("lunar", (1, 0, 0, 0, 0)), ("olive", (1, 2, 0, 0, 2))]
        want = s.best(board)
        self.assertEqual(want, "close")  # close, globe and slope fit; close comes first
        for fmt in game.FORMATS:
            code, out, _ = run_main(["--board", game.render(board, fmt)], s)
            self.assertEqual((code, out), (0, want + "\n"))
        code, out, _ = run_main(["--board", "-"], s, stdin=game.render(board, "rows") + "\n")
        self.assertEqual((code, out), (0, want + "\n"))
        code, out, _ = run_main(["--board", game.EMPTY_BOARD], s)
        self.assertEqual(out, s.openers(1)[0] + "\n")

    def test_bad_board(self):
        s = solver.Solver(POOL)
        for text in ("l1u0n0a0r", "lakes 22221", "l2a2k2e2s1"):
            code, out, err = run_main(["--board", text], s)
            self.assertEqual((code, out), (1, ""))
            self.assertTrue(err.startswith("error: "))

    def test_stats_prints_one_json_object(self):
        s = solver.Solver(HAND)
        code, out, _ = run_main(["--stats"], s)
        self.assertEqual(code, 0)
        self.assertEqual(out.count("\n"), 1)
        self.assertEqual(json.loads(out), solver.Solver(HAND).stats())


class Files(unittest.TestCase):
    def write(self, d, name, text):
        with open(os.path.join(d, name), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)

    def test_load(self):
        with tempfile.TemporaryDirectory() as d:
            self.write(d, "pool.txt", "\n".join(HAND[:4] + ["males", "mazes"]) + "\n")
            self.write(d, "hold.sha256", solver.digest("zzzzz") + "\n")
            s = solver.load(d)
            self.assertEqual(s.words, sorted(HAND))
            self.assertEqual(s.hold, {solver.digest("zzzzz")})

    def test_bad_lists(self):
        bad_words = ["males\nbakes\n", "bakes\nbakes\n", "Bakes\n", "bakes\r\nmales\r\n", "bake\n"]
        with tempfile.TemporaryDirectory() as d:
            for text in bad_words:
                self.write(d, "pool.txt", text)
                with self.assertRaises(ValueError, msg=text):
                    solver.read_words(os.path.join(d, "pool.txt"))
            for text in ("abc\n", solver.digest("x").upper() + "\n"):
                self.write(d, "hold.sha256", text)
                with self.assertRaises(ValueError, msg=text):
                    solver.read_hold(os.path.join(d, "hold.sha256"))
            self.write(d, "hold.sha256", "")
            self.assertEqual(solver.read_hold(os.path.join(d, "hold.sha256")), set())
            # The committed file starts with a note line; notes are skipped.
            self.write(d, "hold.sha256", "# a note\n" + solver.digest("zzzzz") + "\n")
            self.assertEqual(solver.read_hold(os.path.join(d, "hold.sha256")), {solver.digest("zzzzz")})


if __name__ == "__main__":
    unittest.main()
