"""Tests for score.py.

    python -I -m unittest discover -s banking77 -p "test_*.py"
"""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import score  # noqa: E402

REFS = [
    {"id": "a", "output": "card_arrival"},
    {"id": "b", "output": "Refund_not_showing_up"},
    {"id": "c", "output": "atm_support"},
]


def lines(*rows):
    return [r if isinstance(r, str) else json.dumps(r) for r in rows]


class IsCorrect(unittest.TestCase):
    def test_exact(self):
        self.assertTrue(score.is_correct("card_arrival", "card_arrival"))

    def test_ignores_case_and_surrounding_space(self):
        self.assertTrue(score.is_correct("  refund_NOT_showing_up\n", "Refund_not_showing_up"))

    def test_inner_difference_is_wrong(self):
        self.assertFalse(score.is_correct("card arrival", "card_arrival"))
        self.assertFalse(score.is_correct("card_arrival.", "card_arrival"))
        self.assertFalse(score.is_correct('"card_arrival"', "card_arrival"))

    def test_non_string_is_wrong(self):
        for bad in (None, 3, ["card_arrival"], {"intent": "card_arrival"}, True):
            self.assertFalse(score.is_correct(bad, "card_arrival"))


class Score(unittest.TestCase):
    def test_all_right(self):
        r = score.score(REFS, lines(
            {"id": "a", "output": "card_arrival"},
            {"id": "b", "output": "refund_not_showing_up"},
            {"id": "c", "output": " ATM_SUPPORT "},
        ))
        self.assertEqual((r["correct"], r["scored"], r["accuracy"]), (3, 3, 1.0))

    def test_missing_counts_as_wrong(self):
        r = score.score(REFS, lines({"id": "a", "output": "card_arrival"}))
        self.assertEqual((r["correct"], r["missing"], r["scored"]), (1, 2, 3))
        self.assertAlmostEqual(r["accuracy"], 0.3333)

    def test_malformed_output_is_wrong(self):
        r = score.score(REFS, lines(
            {"id": "a", "output": {"intent": "card_arrival"}},
            {"id": "b"},
            {"id": "c", "output": "atm_support"},
        ))
        self.assertEqual((r["correct"], r["malformed"]), (1, 2))

    def test_unreadable_lines_do_not_score(self):
        r = score.score(REFS, lines("not json", '["a", "card_arrival"]', {"output": "x"}, ""))
        self.assertEqual((r["correct"], r["missing"], r["unreadable_lines"]), (0, 3, 3))

    def test_duplicate_id_is_wrong(self):
        r = score.score(REFS, lines(
            {"id": "a", "output": "card_arrival"},
            {"id": "a", "output": "card_arrival"},
        ))
        self.assertEqual((r["correct"], r["malformed"]), (0, 1))

    def test_extra_ids_reported_not_scored(self):
        r = score.score(REFS, lines({"id": "zzz", "output": "card_arrival"}))
        self.assertEqual((r["extra"], r["scored"], r["correct"]), (1, 3, 0))

    def test_integer_ids_match_string_ids(self):
        r = score.score([{"id": 7, "output": "atm_support"}], lines({"id": "7", "output": "atm_support"}))
        self.assertEqual(r["correct"], 1)

    def test_duplicate_reference_ids_refused(self):
        with self.assertRaises(ValueError):
            score.score([{"id": "a", "output": "x"}, {"id": "a", "output": "y"}], [])


class Main(unittest.TestCase):
    def test_split_filter_and_output(self):
        with tempfile.TemporaryDirectory() as d:
            refs = os.path.join(d, "refs.jsonl")
            preds = os.path.join(d, "preds.jsonl")
            with open(refs, "w", encoding="utf-8") as f:
                f.write(json.dumps({"id": "a", "output": "card_arrival", "split": "hidden"}) + "\n")
                f.write(json.dumps({"id": "b", "output": "atm_support", "split": "train"}) + "\n")
            with open(preds, "w", encoding="utf-8") as f:
                f.write(json.dumps({"id": "a", "output": "Card_Arrival"}) + "\n")
            import contextlib
            import io

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                score.main([refs, preds, "--split", "hidden"])
            r = json.loads(out.getvalue())
            self.assertEqual((r["scored"], r["correct"], r["extra"]), (1, 1, 0))

    def test_byte_order_mark_does_not_cost_the_first_row(self):
        with tempfile.TemporaryDirectory() as d:
            refs = os.path.join(d, "refs.jsonl")
            preds = os.path.join(d, "preds.jsonl")
            with open(refs, "w", encoding="utf-8-sig") as f:
                f.write(json.dumps({"id": "a", "output": "card_arrival"}) + "\n")
            with open(preds, "w", encoding="utf-8-sig") as f:
                f.write(json.dumps({"id": "a", "output": "card_arrival"}) + "\n")
            import contextlib
            import io

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                score.main([refs, preds])
            r = json.loads(out.getvalue())
            self.assertEqual((r["correct"], r["unreadable_lines"]), (1, 0))


if __name__ == "__main__":
    unittest.main()
