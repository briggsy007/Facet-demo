"""Tests for score.py and export.py.

    python -I -m unittest discover -s fiveletter -p "test_*.py"

The grader here is built from a small stand-in word list in a temporary
folder, so the tests do not depend on words/valid.txt.
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import build_grader  # noqa: E402
import export  # noqa: E402
import game  # noqa: E402
import score  # noqa: E402

WORDS = ["alone", "close", "crane", "globe", "lunar", "olive", "probe", "slope", "whole"]
EX = [list(p) for p in game.EXAMPLE]  # the worked example board; secret globe


def board(id_, history, move, source, depth, fit_valid):
    return {"id": id_, "history": history, "move": move, "answer": "globe", "source": source,
            "depth": depth, "fit_valid": fit_valid, "fit_pool": fit_valid}


BOARDS = [
    board("t1", EX, "globe", "solver", 2, 3),
    board("t2", [], "crane", "solver", 0, 200),
    board("t3", [["lunar", "10000"]], "globe", "random", 1, 50),
    board("t4", EX, "close", "random", 2, 3),
    board("t5", [["crane", "00002"]], "globe", "solver", 1, 1),
    board("t6", EX, "globe", "solver", 2, 12),
    board("t7", [], "crane", "random", 0, 8636),
    board("t8", EX, "globe", "solver", 2, 3),
    board("t9", EX, "globe", "random", 2, 25),
]

PREDICTIONS = [
    {"id": "t1", "output": "globe"},     # valid, the solver's move
    {"id": "t2", "output": " Crane"},    # not five lowercase letters
    {"id": "t3", "output": "zzzzz"},     # not a word in the list
    {"id": "t4", "output": "whole"},     # breaks a mark
    # t5: missing
    {"id": "t6", "output": "close"},     # given twice: not valid
    {"id": "t6", "output": "close"},
    {"id": "t7", "output": "slope"},     # valid, not the solver's move
    {"id": "t8"},                        # no output: no answer
    {"id": "t9", "output": "close"},     # valid
    {"id": "t3x", "output": "globe\n"},  # no such board: extra (a newline would fail anyway)
    {"id": "zz", "output": "globe"},     # no such board: extra
]
UNREADABLE = ["not json", '["t1", "globe"]', '{"output": "globe"}', '{"id": true, "output": "globe"}',
              '{"id": null}']


def lines(rows):
    return [r if isinstance(r, str) else json.dumps(r) for r in rows]


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        words = os.path.join(cls.tmp.name, "valid.txt")
        with open(words, "w", encoding="utf-8", newline="\n") as f:
            f.write("".join(w + "\n" for w in WORDS))
        cls.grader_path = os.path.join(cls.tmp.name, "grader.py")
        with open(cls.grader_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(build_grader.build(words))
        cls.grader = score.load_grader(cls.grader_path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def write(self, name, rows, encoding="utf-8"):
        path = os.path.join(self.tmp.name, name)
        with open(path, "w", encoding=encoding, newline="\n") as f:
            f.write("".join(line + "\n" for line in lines(rows)))
        return path


class Wilson(unittest.TestCase):
    def test_hand_computed(self):
        # 8 of 10, z = 1.96: center (0.8 + 0.19207) / 1.38415 = 0.71674,
        # half 1.95996 * sqrt(0.016 + 0.0096037) / 1.38415 = 0.22658.
        self.assertEqual(score.wilson(8, 10), [0.4902, 0.9433])

    def test_edges(self):
        self.assertEqual(score.wilson(0, 10)[0], 0.0)
        self.assertEqual(score.wilson(10, 10)[1], 1.0)
        self.assertIsNone(score.wilson(0, 0))


class Score(Base):
    def setUp(self):
        self.r = score.score(BOARDS, lines(PREDICTIONS + UNREADABLE), "pairs", self.grader)

    def test_headline(self):
        r = self.r
        self.assertEqual((r["rows"], r["valid"], r["share"]), (9, 3, 0.3333))
        self.assertEqual(r["wilson95"], score.wilson(3, 9))
        self.assertEqual(r["matches_solver"], 1)

    def test_failures_by_kind(self):
        self.assertEqual(self.r["failures"], {
            "no answer or missing prediction": 2,
            "duplicate id": 1,
            "not five lowercase letters": 1,
            "not a word in the list": 1,
            "breaks a mark": 1,
            "board not readable": 0,
            "grader error": 0,
        })
        self.assertEqual(sum(self.r["failures"].values()) + self.r["valid"], self.r["rows"])

    def test_missing_duplicate_unreadable_extra(self):
        r = self.r
        self.assertEqual((r["missing"], r["duplicate_ids"], r["unreadable_lines"], r["extra"]), (1, 1, 5, 2))

    def test_by_source(self):
        self.assertEqual(self.r["by_source"], {
            "random": {"rows": 4, "valid": 2, "share": 0.5},
            "solver": {"rows": 5, "valid": 1, "share": 0.2},
        })

    def test_by_depth(self):
        self.assertEqual(self.r["by_depth"], {
            "0": {"rows": 2, "valid": 1, "share": 0.5},
            "1": {"rows": 2, "valid": 0, "share": 0.0},
            "2": {"rows": 5, "valid": 2, "share": 0.4},
        })

    def test_by_fit_valid(self):
        self.assertEqual(self.r["by_fit_valid"], {
            "1": {"rows": 1, "valid": 0, "share": 0.0},
            "2-5": {"rows": 3, "valid": 1, "share": 0.3333},
            "6-20": {"rows": 1, "valid": 0, "share": 0.0},
            "21-100": {"rows": 2, "valid": 1, "share": 0.5},
            "over 100": {"rows": 2, "valid": 1, "share": 0.5},
        })
        self.assertEqual([score.fit_bin(n) for n in (1, 2, 5, 6, 20, 21, 100, 101, 0, None, True)],
                         ["1", "2-5", "2-5", "6-20", "6-20", "21-100", "21-100", "over 100",
                          "other", "other", "other"])

    def test_both_formats_score_the_same(self):
        rows = score.score(BOARDS, lines(PREDICTIONS + UNREADABLE), "rows", self.grader)
        self.assertEqual({k: v for k, v in rows.items() if k != "format"},
                         {k: v for k, v in self.r.items() if k != "format"})

    def test_no_predictions_at_all(self):
        r = score.score(BOARDS, [], "pairs", self.grader)
        self.assertEqual((r["valid"], r["rows"], r["failures"]["no answer or missing prediction"]), (0, 9, 9))

    def test_duplicate_is_not_valid_even_when_both_lines_are_right(self):
        r = score.score(BOARDS[:1], lines([{"id": "t1", "output": "globe"}] * 2), "pairs", self.grader)
        self.assertEqual((r["valid"], r["failures"]["duplicate id"], r["matches_solver"]), (0, 1, 0))

    def test_integer_ids_match_string_ids(self):
        b = dict(BOARDS[0], id=7)
        r = score.score([b], lines([{"id": "7", "output": "globe"}]), "pairs", self.grader)
        self.assertEqual(r["valid"], 1)

    def test_duplicate_board_ids_refused(self):
        with self.assertRaises(ValueError):
            score.score([BOARDS[0], BOARDS[0]], [], "pairs", self.grader)

    def test_wrong_rows(self):
        r = score.score(BOARDS, lines(PREDICTIONS), "pairs", self.grader, wrong=3)
        self.assertEqual([(w["id"], w["kind"]) for w in r["wrong"]], [
            ("t2", "not five lowercase letters"),
            ("t3", "not a word in the list"),
            ("t4", "breaks a mark"),
        ])
        self.assertEqual(r["wrong"][2]["reason"], "l must be in spot 2 (guess 2)")
        self.assertEqual(r["wrong"][2]["board"], "l1u0n0a0r0 o1l2i0v0e2")
        self.assertNotIn("wrong", self.r)

    def test_the_trace_holds_the_board_text_and_the_move(self):
        seen = []

        class Spy:
            @staticmethod
            def check(trace):
                seen.append(dict(trace))
                return True, "fits"

        score.score(BOARDS[:1], lines([{"id": "t1", "output": "x"}]), "rows", Spy)
        self.assertEqual(seen, [{"input": game.render(game.EXAMPLE, "rows"), "output": "x"}])

    def test_whitespace_around_a_move_is_not_valid(self):
        preds = lines([{"id": "t1", "output": "globe\n"}])
        r = score.score(BOARDS[:1], preds, "pairs", self.grader)
        self.assertEqual((r["valid"], r["matches_solver"], r["failures"]["not five lowercase letters"]),
                         (0, 0, 1))

    def test_a_grader_that_raises_or_misbehaves_counts_as_not_valid(self):
        class Raises:
            @staticmethod
            def check(trace):
                raise RuntimeError("boom")

        class Odd:
            @staticmethod
            def check(trace):
                return "yes"

        class Unreadable:
            @staticmethod
            def check(trace):
                return False, "board not readable"

        preds = lines([{"id": "t1", "output": "globe"}])
        for grader, kind in ((Raises, "grader error"), (Odd, "grader error"), (Unreadable, "board not readable")):
            with self.subTest(kind=kind):
                r = score.score(BOARDS[:1], preds, "pairs", grader)
                self.assertEqual((r["valid"], r["failures"][kind]), (0, 1))


class Main(Base):
    def run_main(self, args):
        out = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
        with contextlib.redirect_stdout(out):
            self.assertEqual(score.main(args), 0)
        data = out.buffer.getvalue()
        self.assertNotIn(b"\r", data)
        return json.loads(data)

    def test_files_and_flags(self):
        boards = self.write("boards.jsonl", BOARDS)
        preds = self.write("preds.jsonl", PREDICTIONS + UNREADABLE)
        r = self.run_main([boards, preds, "--format", "rows", "--grader", self.grader_path, "--wrong", "2"])
        self.assertEqual((r["format"], r["rows"], r["valid"], len(r["wrong"])), ("rows", 9, 3, 2))

    def test_byte_order_mark_does_not_cost_the_first_row(self):
        boards = self.write("bom-boards.jsonl", BOARDS[:1], encoding="utf-8-sig")
        preds = self.write("bom-preds.jsonl", [{"id": "t1", "output": "globe"}], encoding="utf-8-sig")
        r = self.run_main([boards, preds, "--format", "pairs", "--grader", self.grader_path])
        self.assertEqual((r["valid"], r["unreadable_lines"]), (1, 0))

    def test_exported_rows_score_full_marks(self):
        # The solver's move is always valid, so its own rows score 1.0.
        boards = self.write("all.jsonl", BOARDS)
        for fmt in game.FORMATS:
            with self.subTest(fmt=fmt):
                rows_path = os.path.join(self.tmp.name, f"rows-{fmt}.jsonl")
                export.main([boards, "--format", fmt, "--out", rows_path])
                r = self.run_main([boards, rows_path, "--format", fmt, "--grader", self.grader_path])
                self.assertEqual((r["valid"], r["share"], r["matches_solver"]), (9, 1.0, 9))


class Export(Base):
    def test_rows(self):
        rows = export.export_rows(BOARDS, "pairs")
        self.assertEqual(rows[0], {"id": "t1", "input": "l1u0n0a0r0 o1l2i0v0e2", "output": "globe"})
        self.assertEqual(rows[1]["input"], game.EMPTY_BOARD)
        self.assertEqual(list(rows[0]), ["id", "input", "output"])
        rows = export.export_rows(BOARDS, "rows", limit=2)
        self.assertEqual([r["id"] for r in rows], ["t1", "t2"])
        self.assertEqual(rows[0]["input"], game.render(game.EXAMPLE, "rows"))

    def test_bad_input_refused(self):
        with self.assertRaises(ValueError):
            export.export_rows([BOARDS[0], BOARDS[0]], "pairs")
        with self.assertRaises(ValueError):
            export.export_rows(BOARDS, "grid")

    def test_file_is_lf_and_the_same_every_time(self):
        boards = self.write("export-boards.jsonl", BOARDS)
        outs = []
        for name in ("a.jsonl", "b.jsonl"):
            path = os.path.join(self.tmp.name, name)
            export.main([boards, "--format", "rows", "--limit", "4", "--out", path])
            with open(path, "rb") as f:
                outs.append(f.read())
        self.assertEqual(outs[0], outs[1])
        self.assertNotIn(b"\r", outs[0])
        self.assertEqual(outs[0].count(b"\n"), 4)
        self.assertEqual(json.loads(outs[0].split(b"\n")[3])["id"], "t4")

    def test_instructions(self):
        for fmt in game.FORMATS:
            with self.subTest(fmt=fmt):
                path = os.path.join(self.tmp.name, f"rules-{fmt}.txt")
                self.assertEqual(export.main(["--instructions", "--format", fmt, "--out", path]), 0)
                with open(path, "rb") as f:
                    self.assertEqual(f.read(), (game.INSTRUCTIONS[fmt] + "\n").encode("utf-8"))
        with contextlib.redirect_stderr(io.StringIO()):
            for argv in (["--format", "pairs"], ["x.jsonl", "--instructions", "--format", "pairs"]):
                with self.subTest(argv=argv), self.assertRaises(SystemExit):
                    export.main(argv)


if __name__ == "__main__":
    unittest.main()
