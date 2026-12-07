"""Tests for the committed boards files in data/, built by make_rows.py.

    python -I -m unittest discover -s fiveletter -p "test_rows.py"

These read the files as committed. They do not rebuild them; for that, run
python -I fiveletter/make_rows.py --check.
"""

import hashlib
import json
import os
import random
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import game  # noqa: E402
import solver  # noqa: E402

DATA = os.path.join(HERE, "data")
WORDS = os.path.join(HERE, "words")
# file -> (answer list, boards, id pattern)
FILES = {
    "hidden": ("answers_b.txt", 300, r"h\d{3}"),
    "valid": ("answers_v.txt", 1000, r"v\d{4}"),
    "train": ("answers_a.txt", 20000, r"t\d{5}"),
}
FIELDS = ["id", "history", "move", "answer", "source", "depth", "fit_valid", "fit_pool"]
SOURCES = {"solver", "common", "wide"}


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def setUpModule():
    global ROWS, LISTS, HOLD, RAW
    LISTS = {name: solver.read_words(os.path.join(WORDS, name))
             for name in ("valid.txt", "pool.txt", "answers_a.txt", "answers_v.txt", "answers_b.txt")}
    HOLD = solver.read_hold(os.path.join(WORDS, "hold.sha256"))
    ROWS, RAW = {}, {}
    for name in FILES:
        data = read_bytes(os.path.join(DATA, f"{name}.boards.jsonl"))
        RAW[name] = data
        ROWS[name] = [json.loads(line) for line in data.decode("utf-8").split("\n") if line]


def all_rows():
    return [r for name in FILES for r in ROWS[name]]


def key(row):
    return tuple((g, m) for g, m in row["history"])


class Shape(unittest.TestCase):
    def test_counts(self):
        for name, (_, n, _) in FILES.items():
            self.assertEqual(len(ROWS[name]), n, name)

    def test_bytes_are_lf_jsonl(self):
        for name, data in RAW.items():
            self.assertNotIn(b"\r", data, name)
            self.assertTrue(data.endswith(b"\n"), name)
            self.assertNotIn(b"\n\n", data, name)

    def test_fields_and_types(self):
        for r in all_rows():
            self.assertEqual(list(r), FIELDS, r["id"])
            self.assertIn(r["source"], SOURCES, r["id"])
            self.assertEqual(r["depth"], len(r["history"]), r["id"])
            for g, m in r["history"]:
                self.assertRegex(g, r"^[a-z]{5}$")
                self.assertRegex(m, r"^[012]{5}$")

    def test_ids_unique_and_in_order(self):
        seen = set()
        for name, (_, _, pattern) in FILES.items():
            for n, r in enumerate(ROWS[name], 1):
                self.assertRegex(r["id"], f"^{pattern}$")
                self.assertEqual(int(r["id"][1:]), n, r["id"])
                self.assertNotIn(r["id"], seen)
                seen.add(r["id"])


class Distinct(unittest.TestCase):
    def test_histories_distinct_within_and_across_files(self):
        # The empty board is the one exception across files: see the next test.
        seen = {}
        for name in FILES:
            for r in ROWS[name]:
                k = key(r)
                if not k:
                    continue
                self.assertNotIn(k, seen, f"{r['id']} repeats {seen.get(k)}")
                seen[k] = r["id"]

    def test_empty_board_once_in_valid_and_once_in_train(self):
        empty = {name: sum(1 for r in ROWS[name] if not r["history"]) for name in FILES}
        self.assertEqual(empty, {"hidden": 0, "valid": 1, "train": 1})


class Answers(unittest.TestCase):
    def test_answer_lists_partition_the_pool(self):
        a, v, b = (set(LISTS[n]) for n in ("answers_a.txt", "answers_v.txt", "answers_b.txt"))
        self.assertFalse(a & v or a & b or v & b)
        self.assertEqual(a | v | b, set(LISTS["pool.txt"]))
        self.assertTrue(set(LISTS["pool.txt"]) <= set(LISTS["valid.txt"]))

    def test_answers_come_from_the_right_list(self):
        for name, (answers, _, _) in FILES.items():
            allowed = set(LISTS[answers])
            for r in ROWS[name]:
                self.assertIn(r["answer"], allowed, r["id"])

    def test_hidden(self):
        rows = ROWS["hidden"]
        self.assertEqual(len({r["answer"] for r in rows}), 300)
        by_source = {}
        for r in rows:
            by_source[r["source"]] = by_source.get(r["source"], 0) + 1
            self.assertGreaterEqual(r["depth"], 1, r["id"])
        self.assertEqual(by_source, {"solver": 100, "common": 100, "wide": 100})


class Boards(unittest.TestCase):
    def test_history_matches_answer(self):
        for r in all_rows():
            for g, m in r["history"]:
                self.assertEqual("".join(map(str, game.clue(g, r["answer"]))), m, r["id"])

    def test_no_board_holds_its_secret_word(self):
        for r in all_rows():
            self.assertNotIn(r["answer"], [g for g, _ in r["history"]], r["id"])

    def test_no_held_guess(self):
        for r in all_rows():
            for g, _ in r["history"]:
                self.assertNotIn(solver.digest(g), HOLD, r["id"])

    def test_every_guess_fits_the_board_before_it(self):
        # Every source plays only moves that fit, so each guess fits the guesses before it.
        for r in all_rows():
            h = r["history"]
            for k in range(1, len(h)):
                self.assertTrue(game.fits(h[k][0], h[:k]), r["id"])

    def test_guesses_come_from_their_source_list(self):
        pool, valid = set(LISTS["pool.txt"]), set(LISTS["valid.txt"])
        for r in all_rows():
            allowed = valid if r["source"] == "wide" else pool
            for g, _ in r["history"]:
                self.assertIn(g, allowed, r["id"])

    def test_move_fits_and_is_a_pool_word(self):
        pool = set(LISTS["pool.txt"])
        for r in all_rows():
            self.assertIn(r["move"], pool, r["id"])
            self.assertTrue(game.fits(r["move"], r["history"]), r["id"])

    def test_fit_counts_on_a_sample(self):
        rows = random.Random(200).sample(all_rows(), 200)
        for r in rows:
            h = r["history"]
            self.assertEqual(r["fit_valid"], sum(1 for w in LISTS["valid.txt"] if game.fits(w, h)), r["id"])
            self.assertEqual(r["fit_pool"], sum(1 for w in LISTS["pool.txt"] if game.fits(w, h)), r["id"])

    def test_fit_counts_are_bounded(self):
        for r in all_rows():
            self.assertGreaterEqual(r["fit_pool"], 1, r["id"])  # the secret word always fits
            self.assertLessEqual(r["fit_pool"], r["fit_valid"], r["id"])

    def test_move_is_the_solvers_move_on_a_sample(self):
        # make_rows.py finds the fitting pool words its own faster way; this
        # checks it lands on solver.best's move. Small boards only, to stay quick.
        s = solver.default()
        small = [r for r in all_rows() if r["history"] and r["fit_pool"] <= 60]
        for r in random.Random(100).sample(small, 100):
            self.assertEqual(s.best(r["history"]), r["move"], r["id"])


class Manifest(unittest.TestCase):
    def setUp(self):
        with open(os.path.join(DATA, "manifest.json"), encoding="utf-8") as f:
            self.m = json.load(f)

    def test_hashes_and_counts_match(self):
        for name, (answers, n, _) in FILES.items():
            info = self.m["files"][f"{name}.boards.jsonl"]
            self.assertEqual(info["sha256"], hashlib.sha256(RAW[name]).hexdigest(), name)
            self.assertEqual((info["rows"], info["answers"]), (n, answers), name)
            self.assertEqual(sum(info["by_source"].values()), n)
            self.assertEqual(sum(info["by_depth"].values()), n)
            self.assertEqual(sum(info["by_fit_valid"].values()), n)
        for name, digest in self.m["word_lists"].items():
            data = read_bytes(os.path.join(WORDS, name))
            self.assertEqual(digest, hashlib.sha256(data).hexdigest(), name)


if __name__ == "__main__":
    unittest.main()
