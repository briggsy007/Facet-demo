"""Tests for score.py. Run: python -I -m unittest discover -s massive -p "test_*.py" """

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score  # noqa: E402

REF = json.dumps({"intent": "alarm_set", "slots": [
    {"type": "time", "value": "five am"}, {"type": "date", "value": "this week"}]})


def ans(intent, *slots):
    return json.dumps({"intent": intent, "slots": [{"type": t, "value": v} for t, v in slots]})


class ScoreRow(unittest.TestCase):
    def test_exact_match_is_fully_right(self):
        r = score.score_row(REF, REF)
        self.assertTrue(r["full"] and r["intent"] and r["slots"] and r["valid"])

    def test_case_and_spacing_are_ignored(self):
        p = ans(" Alarm_Set ", ("TIME", "  Five   AM "), ("date", "this\tweek"))
        self.assertTrue(score.score_row(REF, p)["full"])

    def test_extra_words_in_a_slot_are_wrong(self):
        p = ans("alarm_set", ("time", "at five am"), ("date", "this week"))
        r = score.score_row(REF, p)
        self.assertTrue(r["intent"])
        self.assertFalse(r["slots"] or r["full"])

    def test_wrong_type_is_wrong(self):
        p = ans("alarm_set", ("timeofday", "five am"), ("date", "this week"))
        self.assertFalse(score.score_row(REF, p)["slots"])

    def test_missing_or_extra_slot_is_wrong(self):
        self.assertFalse(score.score_row(REF, ans("alarm_set", ("time", "five am")))["slots"])
        extra = ans("alarm_set", ("time", "five am"), ("date", "this week"), ("date", "this week"))
        self.assertFalse(score.score_row(REF, extra)["slots"])

    def test_order_matters_only_in_the_strict_count(self):
        p = ans("alarm_set", ("date", "this week"), ("time", "five am"))
        r = score.score_row(REF, p)
        self.assertFalse(r["slots"] or r["full"])
        self.assertTrue(r["slots_any_order"] and r["full_any_order"])

    def test_wrong_intent_right_slots(self):
        p = ans("alarm_query", ("time", "five am"), ("date", "this week"))
        r = score.score_row(REF, p)
        self.assertTrue(r["slots"])
        self.assertFalse(r["intent"] or r["full"])

    def test_empty_slots(self):
        ref = ans("audio_volume_mute")
        self.assertTrue(score.score_row(ref, ans("audio_volume_mute"))["full"])
        self.assertFalse(score.score_row(ref, ans("audio_volume_mute", ("x", "y")))["full"])

    def test_already_parsed_output_is_accepted(self):
        self.assertTrue(score.score_row(REF, json.loads(REF))["full"])

    def test_malformed_answers_are_wrong_and_never_raise(self):
        bad = [
            None, "", "not json", "{", "[]", "null", "42", '"alarm_set"',
            '{"slots": []}', '{"intent": 5, "slots": []}',
            '```json\n' + REF + '\n```',
            REF + " trailing",
            "[" * 100000,  # deep nesting
            b"\xff\xfe", 3.5, ["alarm_set"],
        ]
        for p in bad:
            with self.subTest(p=repr(p)[:40]):
                r = score.score_row(REF, p)
                self.assertFalse(r["full"] or r["intent"] or r["slots"] or r["valid"])

    def test_bad_slots_keep_intent(self):
        for slots in ['"none"', "null", '[{"type": "time"}]', '[{"type": "time", "value": 5}]', '["time"]']:
            with self.subTest(slots=slots):
                p = '{"intent": "alarm_set", "slots": ' + slots + "}"
                r = score.score_row(REF, p)
                self.assertTrue(r["intent"])
                self.assertFalse(r["slots"] or r["full"] or r["valid"])

    def test_missing_slots_key_is_wrong_even_for_empty_reference(self):
        self.assertFalse(score.score_row(ans("audio_volume_mute"), '{"intent": "audio_volume_mute"}')["full"])


class ScoreFile(unittest.TestCase):
    def test_totals_dropped_missing_and_bad_lines(self):
        refs = [
            {"id": "1", "output": REF},
            {"id": "2", "output": ans("audio_volume_mute")},
            {"id": "3", "output": ans("weather_query", ("place_name", "boston"))},
            {"id": "4", "output": REF},
        ]
        lines = [
            json.dumps({"id": "1", "output": REF}),
            json.dumps({"id": "2", "output": "garbage"}),
            "this line is not json",
            json.dumps({"id": "1", "output": "a repeat: ignored"}),
            json.dumps({"id": 4, "output": REF}),  # a numeric id matches "4"
            json.dumps({"id": "99", "output": REF}),
            json.dumps(["no", "object"]),
        ]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "p.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            preds, bad, repeated = score.read_predictions(path)
        self.assertEqual((bad, repeated), (2, 1))
        t = score.score(refs, preds, dropped=["4"])
        self.assertEqual(t["rows"], 3)
        self.assertEqual(t["full"], 1)
        self.assertEqual(t["intent"], 1)
        self.assertEqual(t["missing"], 1)
        self.assertEqual(t["invalid"], 1)
        self.assertEqual(score.score(refs, preds)["full"], 2)

    def test_a_byte_order_mark_loses_no_prediction(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "p.jsonl")
            with open(path, "w", encoding="utf-8-sig") as f:
                f.write(json.dumps({"id": "1", "output": REF}) + "\n")
            preds, bad, repeated = score.read_predictions(path)
        self.assertEqual((list(preds), bad, repeated), (["1"], 0, 0))

    def test_references_score_perfectly_against_themselves(self):
        test = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "test.jsonl")
        if not os.path.exists(test):
            self.skipTest("run prepare.py first")
        refs = score.read_jsonl(test)
        t = score.score(refs, {r["id"]: r["output"] for r in refs})
        self.assertEqual(t["full"], len(refs))
        self.assertEqual(t["missing"] + t["invalid"], 0)


if __name__ == "__main__":
    unittest.main()
