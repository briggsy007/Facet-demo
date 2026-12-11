"""Tests for compare_runs.py: two runs compared game by game, on hand-made runs.

    python -I -m unittest discover -s fiveletter -p "test_compare_runs.py"
"""

import contextlib
import io
import json
import math
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import compare_runs  # noqa: E402


def write_run(d, games):
    """A run folder with a games.jsonl of (secret, won, guesses_used) games."""
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "games.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for i, (secret, won, used) in enumerate(games, 1):
            f.write(json.dumps({"id": f"g{i:04d}", "secret": secret, "won": won, "guesses_used": used}) + "\n")
    return d


SECRETS = ["tepid", "gofer", "shiny", "react", "awoke", "lance", "mango", "nutty"]
# A wins 1-6 except shiny; B wins all but tepid, gofer and mango. Only A: tepid, gofer. Only B: shiny, nutty.
A = [("tepid", True, 4), ("gofer", True, 5), ("shiny", False, 6), ("react", True, 3), ("awoke", True, 4),
     ("lance", True, 6), ("mango", False, 6), ("nutty", False, 6)]
B = [("tepid", False, 6), ("gofer", False, 6), ("shiny", True, 4), ("react", True, 4), ("awoke", True, 3),
     ("lance", True, 5), ("mango", False, 6), ("nutty", True, 5)]


class TestCompare(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)

    def run_pair(self, a, b):
        return (write_run(os.path.join(self.d.name, "a"), a), write_run(os.path.join(self.d.name, "b"), b))

    def test_counts(self):
        ra, rb = self.run_pair(A, B)
        c = compare_runs.compare(compare_runs.read_games(ra), compare_runs.read_games(rb))
        self.assertEqual({k: c[k] for k in ("games", "wins_a", "wins_b", "only_a", "only_b", "both", "neither")},
                         {"games": 8, "wins_a": 5, "wins_b": 5, "only_a": 2, "only_b": 2, "both": 3, "neither": 1})
        self.assertEqual((c["only_a_secrets"], c["only_b_secrets"]), (["tepid", "gofer"], ["shiny", "nutty"]))
        self.assertEqual(c["sign_test_p"], 1.0)
        # Both won react, awoke and lance: A in 3, 4, 6 guesses; B in 4, 3, 5.
        self.assertEqual((c["mean_guesses_both_a"], c["mean_guesses_both_b"]), (4.333, 4.0))
        # A games.jsonl path works as well as its folder.
        same = compare_runs.compare(compare_runs.read_games(os.path.join(ra, "games.jsonl")),
                                    compare_runs.read_games(rb))
        self.assertEqual(same, c)

    def test_sign_test(self):
        self.assertEqual(compare_runs.sign_test(0, 0), 1.0)
        self.assertEqual(compare_runs.sign_test(5, 0), 2 / 32)
        self.assertEqual(compare_runs.sign_test(0, 5), 2 / 32)
        self.assertEqual(compare_runs.sign_test(8, 1), 2 * 10 / 512)
        self.assertEqual(compare_runs.sign_test(3, 3), 1.0)
        # Against the sum written out for 2 of 12: P(X <= 2) = (1 + 12 + 66) / 4096, doubled.
        self.assertAlmostEqual(compare_runs.sign_test(2, 10), 2 * 79 / 4096, places=12)
        for b, c in ((1, 7), (4, 9), (20, 35)):
            self.assertEqual(compare_runs.sign_test(b, c), compare_runs.sign_test(c, b))
            n = b + c
            want = min(1.0, 2 * sum(math.comb(n, j) for j in range(min(b, c) + 1)) / 2 ** n)
            self.assertEqual(compare_runs.sign_test(b, c), want)

    def test_a_clear_difference(self):
        a = [(s, True, 4) for s in SECRETS]
        b = [(s, i >= 6, 5) for i, s in enumerate(SECRETS)]
        c = compare_runs.compare(*(compare_runs.read_games(x) for x in self.run_pair(a, b)))
        self.assertEqual((c["only_a"], c["only_b"], c["both"], c["neither"]), (6, 0, 2, 0))
        self.assertEqual(c["sign_test_p"], round(2 / 64, 6))
        self.assertEqual((c["mean_guesses_both_a"], c["mean_guesses_both_b"]), (4.0, 5.0))
        none = compare_runs.compare(*(compare_runs.read_games(x) for x in self.run_pair(
            [(s, False, 6) for s in SECRETS], [(s, False, 6) for s in SECRETS])))
        self.assertEqual((none["both"], none["mean_guesses_both_a"], none["sign_test_p"]), (0, None, 1.0))

    def test_refuses_runs_that_cannot_be_paired(self):
        ra, rb = self.run_pair(A, B[::-1])
        with self.assertRaisesRegex(ValueError, "differ in order, first at game 1"):
            compare_runs.compare(compare_runs.read_games(ra), compare_runs.read_games(rb))
        ra, rb = self.run_pair(A, B[:5])
        with self.assertRaisesRegex(ValueError, "played 8 and 5 games"):
            compare_runs.compare(compare_runs.read_games(ra), compare_runs.read_games(rb))
        with open(os.path.join(rb, "games.jsonl"), "a", encoding="utf-8") as f:
            f.write('{"id": "g0006", "secr')
        with self.assertRaisesRegex(ValueError, "line 6 is not whole"):
            compare_runs.read_games(rb)

    def test_cli(self):
        ra, rb = self.run_pair(A, B)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = compare_runs.main([ra, rb])
        self.assertEqual(code, 0)
        lines = out.getvalue().splitlines()
        self.assertEqual(lines[0], "games: 8")
        self.assertEqual(lines[1], "wins: A 5, B 5")
        self.assertEqual(lines[2], "only A won: 2 tepid gofer")
        self.assertIn("two-sided p = 1.0", out.getvalue())
        ra, rb = self.run_pair(A, B[::-1])
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            self.assertEqual(compare_runs.main([ra, rb]), 1)
            self.assertEqual(compare_runs.main([ra]), 2)
        self.assertIn("cannot be paired", err.getvalue())

    def test_warns_of_unfinished_runs_and_other_seeds(self):
        ra, rb = self.run_pair(A, B)

        def run(*paths):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                self.assertEqual(compare_runs.main(list(paths)), 0)
            return out.getvalue(), err.getvalue()

        # Hand-made runs: no summary.json and no run.json.
        out, err = run(ra, rb)
        self.assertEqual(err.count("has no summary.json"), 2)
        self.assertNotIn("seeds differ", err)
        self.assertTrue(out.endswith("sample seed: A unknown, B unknown\n"), out)
        for d, seed in ((ra, 5), (rb, None)):
            settings = {"team": "reader+proposer+referee"} if seed is None else {"sample_seed": seed}
            for name, data in (("run.json", {"version": 1, "settings": settings}), ("summary.json", {})):
                with open(os.path.join(d, name), "w", encoding="utf-8", newline="\n") as f:
                    json.dump(data, f)
        out, err = run(ra, os.path.join(rb, "games.jsonl"))
        self.assertNotIn("summary.json", err)
        self.assertIn("warning: the runs' sample seeds differ (A 5, B none)", err)
        self.assertTrue(out.endswith("sample seed: A 5, B none\n"), out)
        os.remove(os.path.join(rb, "summary.json"))
        with open(os.path.join(rb, "run.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump({"version": 1, "settings": {"sample_seed": 5}}, f)
        out, err = run(ra, rb)
        self.assertEqual(err, "warning: run B has no summary.json: it stopped before its last game, so these "
                              "counts are not its result\n")
        self.assertTrue(out.endswith("sample seed: A 5, B 5\n"), out)


if __name__ == "__main__":
    unittest.main()
