"""Tests for the split team's rows in data/ (built by split_rows.py) and their export.

    python -I -m unittest discover -s fiveletter -p "test_split_rows.py"

These read the files as committed and check every row against the real rules.
They rebuild only a small version of the files (300 Proposer train rows); for
the full rebuild, run python -I fiveletter/split_rows.py --check (about 3
minutes).
"""

import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import export  # noqa: E402
import game  # noqa: E402
import solver  # noqa: E402
import split_rows  # noqa: E402
import team_rows  # noqa: E402
from make_rows import Lexicon  # noqa: E402

DATA = os.path.join(HERE, "data")
WORDS = os.path.join(HERE, "words")
SPLITS = ("train", "valid", "hidden")
READER = {"train": (12000, r"nt\d{5}"), "valid": (1000, r"nv\d{4}"), "hidden": (300, r"nh\d{3}")}
PROPOSER = {"train": (20000, r"pt\d{5}"), "valid": (1000, r"pv\d{4}"), "hidden": (300, r"ph\d{3}")}
READER_FIELDS = ["id", "board", "history", "depth", "fit_valid", "fit_pool", "source"]
PROPOSER_FIELDS = ["id", "board", "kind", "history", "tried", "tried_kinds", "fix", "fix_kind", "fix_adds",
                   "random", "az", "solver", "targets", "depth", "fit_valid", "fit_pool"]

# Board E1: game.EXAMPLE (the README's example board), secret globe. Pool words that fit: close elope globe slope.
E1 = [["lunar", "10000"], ["olive", "12002"]]
E1_NOTES = "lunar olive | _ l _ _ e | has o | spot 1 not l o | out u n a r i v"
E1_FIRST = {"id": "e1", "board": "x", "kind": "first", "history": E1, "tried": [], "tried_kinds": [],
            "fix": None, "fix_kind": None, "fix_adds": 0, "random": ["globe", "slope", "close", "elope"],
            "az": ["close", "elope", "globe", "slope"], "solver": "slope", "targets": 4, "depth": 2,
            "fit_valid": 8, "fit_pool": 4}
E1_REPAIR = dict(E1_FIRST, id="e2", kind="repair", tried=["alone", "whole"], tried_kinds=["random", "near"],
                 fix="whole", fix_kind="near", fix_adds=1)


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def setUpModule():
    global W, HOLD, POOL_LEX, RAW, READ, PROP, BOARDS, MANIFEST
    W = team_rows.Words()
    HOLD = solver.read_hold(os.path.join(WORDS, "hold.sha256"))
    POOL_LEX = Lexicon(W.pool_list)
    RAW, READ, PROP = {}, {}, {}
    for split in SPLITS:
        for task, rows in (("reader", READ), ("proposer", PROP)):
            name = f"{task}.{split}.jsonl"
            RAW[name] = read_bytes(os.path.join(DATA, name))
            rows[split] = [json.loads(line) for line in RAW[name].decode("utf-8").split("\n") if line]
    BOARDS = {s: team_rows.read_jsonl(os.path.join(DATA, f"{s}.boards.jsonl")) for s in SPLITS}
    with open(os.path.join(DATA, "split_manifest.json"), encoding="utf-8") as f:
        MANIFEST = json.load(f)


def held(s):
    return solver.digest(s) in HOLD


def history(r):
    return team_rows.history_of(r)


def key(h):
    return json.dumps(h)


def matches(word, pattern):
    return all(not c or word[i] == c for i, c in enumerate(pattern))


class Files(unittest.TestCase):
    def test_lf_utf8_and_fields(self):
        for name, data in RAW.items():
            self.assertNotIn(b"\r", data, name)
            self.assertTrue(data.endswith(b"\n"), name)
            data.decode("utf-8")
        for split in SPLITS:
            for task, rows, plan, fields in (("reader", READ, READER, READER_FIELDS),
                                             ("proposer", PROP, PROPOSER, PROPOSER_FIELDS)):
                n, pattern = plan[split]
                self.assertEqual(len(rows[split]), n, (task, split))
                ids = [r["id"] for r in rows[split]]
                self.assertEqual(len(set(ids)), n, (task, split))
                for r in rows[split]:
                    self.assertEqual(list(r), fields)
                    self.assertRegex(r["id"], f"^{pattern}$")
                # One JSON line per row, written with default separators.
                lines = RAW[f"{task}.{split}.jsonl"].decode("utf-8").split("\n")[:-1]
                self.assertEqual(lines, [json.dumps(r) for r in rows[split]])

    def test_manifest(self):
        for task, files in (("reader", READ), ("proposer", PROP)):
            for split in SPLITS:
                name = f"{task}.{split}.jsonl"
                info = MANIFEST[task]["files"][name]
                self.assertEqual(info["sha256"], hashlib.sha256(RAW[name]).hexdigest(), name)
                self.assertEqual(info["rows"], len(files[split]), name)
                self.assertEqual(sum(info["by_depth"].values()), len(files[split]), name)
                self.assertEqual(sum(info["by_fit_valid"].values()), len(files[split]), name)
                if task == "proposer":
                    self.assertEqual(sum(info["by_kind"].values()), len(files[split]), name)
                    self.assertEqual(sum(info["by_tried_kind"].values()),
                                     sum(len(r["tried"]) for r in files[split]), name)
                    self.assertEqual(set(info["target_cover"]), set(game.PROPOSER_TARGETS), name)
        self.assertEqual(MANIFEST["seeds"], split_rows.SEEDS)
        self.assertEqual(MANIFEST["proposer"]["list"], game.PROPOSER_LIST)
        self.assertEqual(len(MANIFEST["inputs"]), 6)
        runs = "".join(d + "\n" for d in sorted(split_rows.SPLIT_BLOCKED_RUNS)).encode("ascii")
        self.assertEqual(MANIFEST["proposer"]["split_blocked_runs_sha256"], hashlib.sha256(runs).hexdigest())
        for name, digest in MANIFEST["inputs"].items():
            self.assertEqual(digest, hashlib.sha256(read_bytes(os.path.join(HERE, name))).hexdigest(), name)

    def test_target_cover_counts(self):
        info = MANIFEST["proposer"]["files"]["proposer.train.jsonl"]["target_cover"]
        rows = PROP["train"]
        counts = {"list-random": Counter(x for r in rows for x in r["random"]),
                  "list-az": Counter(x for r in rows for x in r["az"]),
                  "one-random": Counter(r["random"][0] for r in rows),
                  "one-solver": Counter(r["solver"] for r in rows)}
        for variant, c in counts.items():
            vals = sorted(c[x] for x in W.pool_list)
            self.assertEqual(info[variant], {"min": vals[0], "p5": vals[len(vals) // 20],
                                             "median": vals[len(vals) // 2], "max": vals[-1],
                                             "never": vals.count(0)}, variant)
        # Every pool word is a list target somewhere in the training rows.
        self.assertEqual(info["list-random"]["never"], 0)


class BlockedRuns(unittest.TestCase):
    def test_split_runs(self):
        # Extra runs for the split rows only, kept as digests; none is already in team_rows.
        self.assertTrue(split_rows.SPLIT_BLOCKED_RUNS)
        for d in split_rows.SPLIT_BLOCKED_RUNS:
            self.assertRegex(d, "^[0-9a-f]{64}$")
        self.assertFalse(split_rows.SPLIT_BLOCKED_RUNS & team_rows.BLOCKED_RUNS)
        self.assertFalse(split_rows.blocked("crane"))
        # blocked() finds a split run at any place in a string (a harmless run stands in here).
        with mock.patch.object(split_rows, "SPLIT_BLOCKED_RUNS", frozenset({solver.digest("qzx")})):
            for s in ("qzxab", "aqzxb", "abqzx"):
                self.assertTrue(split_rows.blocked(s), s)
            self.assertFalse(split_rows.blocked("qzaxb"))


class Reader(unittest.TestCase):
    def test_valid_and_hidden_are_the_boards_in_order(self):
        for split in ("valid", "hidden"):
            rows, boards = READ[split], BOARDS[split]
            self.assertEqual([r["board"] for r in rows], [b["id"] for b in boards])
            for r, b in zip(rows, boards):
                self.assertEqual({k: r[k] for k in READER_FIELDS[1:]},
                                 {"board": b["id"], **{k: b[k] for k in READER_FIELDS[2:]}})

    def test_train_rule(self):
        rows = READ["train"]
        boards = {b["id"]: b for b in BOARDS["train"]}
        self.assertEqual(len({r["board"] for r in rows}), split_rows.READER_TRAIN)
        for r in rows:
            b = boards[r["board"]]
            self.assertEqual({k: r[k] for k in READER_FIELDS[2:]}, {k: b[k] for k in READER_FIELDS[2:]})
        deep = {b["id"] for b in BOARDS["train"] if b["depth"] >= split_rows.READER_DEEP}
        self.assertEqual(len(deep), 6740)
        self.assertLessEqual(deep, {r["board"] for r in rows})
        self.assertIn(0, {r["depth"] for r in rows})
        # Shuffled: not in file order.
        self.assertNotEqual([r["board"] for r in rows], sorted(r["board"] for r in rows))

    def test_notes_labels_hold_the_board(self):
        # The label of every Reader row, in the default form, accepts exactly the pool words that fit the board.
        for split in SPLITS:
            for r in READ[split]:
                h = history(r)
                text = export.export_split_rows([r], "reader", "pairs-notes")[0]["output"]
                self.assertEqual(text, game.notes(h))
                got = game.fitting_by_notes(game.parse_notes(text), POOL_LEX)
                self.assertEqual(got, POOL_LEX.fitting(h), r["id"])
                self.assertEqual(len(got), r["fit_pool"], r["id"])


class Proposer(unittest.TestCase):
    def test_valid_and_hidden_are_the_boards_in_order(self):
        for split in ("valid", "hidden"):
            rows, boards = PROP[split], BOARDS[split]
            self.assertEqual([r["board"] for r in rows], [b["id"] for b in boards])
            for r, b in zip(rows, boards):
                self.assertEqual(r["history"], b["history"])
                self.assertEqual((r["kind"], r["tried"], r["fix"], r["fix_kind"], r["fix_adds"]),
                                 ("first", [], None, None, 0))

    def test_train_kinds_and_no_repeated_input(self):
        rows = PROP["train"]
        self.assertEqual(Counter(r["kind"] for r in rows), {"first": 8000, "tried": 8000, "repair": 4000})
        keys = [(key(r["history"]), tuple(r["tried"]), r["fix"]) for r in rows]
        self.assertEqual(len(set(keys)), len(keys))
        for kind in ("first", "tried", "repair"):
            boards = [r["board"] for r in rows if r["kind"] == kind]
            self.assertEqual(len(set(boards)), len(boards), kind)
        boards = {b["id"]: b for b in BOARDS["train"]}
        for r in rows:
            b = boards[r["board"]]
            self.assertEqual((r["history"], r["depth"], r["fit_valid"], r["fit_pool"]),
                             (b["history"], b["depth"], b["fit_valid"], b["fit_pool"]))
            if r["kind"] != "first":
                self.assertTrue(r["history"], r["id"])
            if r["kind"] == "tried":
                self.assertTrue(1 <= len(r["tried"]) <= split_rows.TRIED_MAX, r["id"])
            if r["kind"] == "repair":
                self.assertTrue(1 <= len(r["tried"]) <= split_rows.TRIED_MAX, r["id"])
        # The empty board is a first row.
        self.assertEqual([r["kind"] for r in rows if not r["history"]], ["first"])

    def test_every_row_against_the_rules(self):
        boards = {b["id"]: b for s in SPLITS for b in BOARDS[s]}
        for split in SPLITS:
            for r in PROP[split]:
                with self.subTest(r["id"]):
                    self.check_row(r, boards[r["board"]])

    def check_row(self, r, board):
        h = history(r)
        fit = POOL_LEX.fitting(h)
        tried = r["tried"]
        self.assertEqual(len(tried), len(r["tried_kinds"]))
        self.assertEqual(len(set(tried)), len(tried))
        for x, kind in zip(tried, r["tried_kinds"]):
            self.assertFalse(game.fits(x, h), x)
            self.assertFalse(held(x), x)
            self.assertIn(kind, split_rows.REJECT_KINDS)
            if kind == "nonword":
                self.assertNotIn(x, W.valid)
            else:
                self.assertIn(x, W.valid)
            if kind == "near":
                self.assertTrue(any(game.fits(x, h[:j] + h[j + 1:]) for j in range(len(h))), x)
            if kind == "keep":
                self.assertTrue(all(not c or x[i] == c for i, c in enumerate(game.facts(h)["fixed"])), x)
            if x not in W.valid:
                self.assertFalse(team_rows.has_blocked_run(x), x)
                self.assertFalse(split_rows.blocked(x), x)
                self.assertNotIn(x, W.near_held)
                self.assertTrue(W.looks_like_a_word(x), x)
        if r["kind"] == "repair":
            self.assertIn(r["fix"], tried)
            self.assertEqual(r["tried_kinds"][tried.index(r["fix"])], r["fix_kind"])
            facts = game.facts(h)
            pattern = game.repair_pattern(facts, r["fix"])
            targets = [x for x in fit if matches(x, pattern)]
            self.assertEqual(r["fix_adds"], sum(1 for c in pattern if c) - sum(1 for c in facts["fixed"] if c))
        else:
            self.assertIsNone(r["fix"])
            self.assertIsNone(r["fix_kind"])
            self.assertEqual(r["fix_adds"], 0)
            targets = fit
            self.assertEqual(r["solver"], board["move"])
        self.assertTrue(targets)
        self.assertEqual(r["targets"], len(targets))
        self.assertEqual(r["az"], sorted(targets)[:game.PROPOSER_LIST])
        self.assertEqual(len(r["random"]), min(game.PROPOSER_LIST, len(targets)))
        self.assertEqual(len(set(r["random"])), len(r["random"]))
        self.assertLessEqual(set(r["random"]) | {r["solver"]}, set(targets))
        for x in r["random"] + r["az"] + [r["solver"]]:
            self.assertIn(x, W.pool)
            self.assertFalse(held(x), x)
            self.assertNotIn(x, tried)
            self.assertTrue(game.fits(x, h), x)

    def test_repair_solver_is_the_solver_choice(self):
        s = solver.load()
        rows = [r for r in PROP["train"] if r["kind"] == "repair"][:300]
        for r in rows:
            pattern = game.repair_pattern(game.facts(history(r)), r["fix"])
            targets = [x for x in POOL_LEX.fitting(history(r)) if matches(x, pattern)]
            self.assertEqual(r["solver"], s.best_of(targets), r["id"])

    def test_no_board_in_two_splits(self):
        # Rows keep the split of their board; no board is in two splits (the empty board aside).
        seen = {}
        for split in SPLITS:
            seen[split] = {key(r["history"]) for r in READ[split] + PROP[split]}
            self.assertEqual(seen[split], {key(b["history"]) for b in BOARDS[split]} & seen[split])
        empty = key([])
        self.assertEqual(seen["train"] & seen["valid"], {empty})
        self.assertEqual(seen["train"] & seen["hidden"], set())
        self.assertEqual(seen["valid"] & seen["hidden"], set())


class Rebuild(unittest.TestCase):
    def test_small_build_is_reproducible(self):
        a = split_rows.build(proposer_train=300)
        b = split_rows.build(proposer_train=300)
        self.assertEqual(a, b)
        # The files that do not depend on the Proposer train size equal the committed ones.
        for name in ("reader.train.jsonl", "reader.valid.jsonl", "reader.hidden.jsonl",
                     "proposer.valid.jsonl", "proposer.hidden.jsonl"):
            self.assertEqual(a[name], RAW[name], name)
        self.assertEqual(Counter(json.loads(line)["kind"]
                                 for line in a["proposer.train.jsonl"].decode("utf-8").splitlines()),
                         {"first": 120, "tried": 120, "repair": 60})
        # A child process with another string hash seed gives the same bytes.
        code = ("import hashlib, json, sys; sys.path.insert(0, sys.argv[1]); import split_rows; "
                "f = split_rows.build(proposer_train=300); "
                "print(json.dumps({k: hashlib.sha256(v).hexdigest() for k, v in f.items()}))")
        want = {k: hashlib.sha256(v).hexdigest() for k, v in a.items()}
        for seed in ("0", "12345"):
            env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
            env["PYTHONHASHSEED"] = seed
            out = subprocess.run([sys.executable, "-s", "-c", code, HERE], env=env, capture_output=True,
                                 text=True, check=True)
            self.assertEqual(json.loads(out.stdout), want, seed)


class Export(unittest.TestCase):
    def test_e1_rows(self):
        self.assertEqual(solver.load().best(team_rows.history_of({"history": E1})), "slope")
        want = {"list-random": "globe slope close elope", "list-az": "close elope globe slope",
                "one-random": "globe", "one-solver": "slope"}
        for target, output in want.items():
            out = export.export_split_rows([E1_FIRST, E1_REPAIR], "proposer", f"notes-{target}")
            self.assertEqual(out[0], {"id": "e1", "input": E1_NOTES + " | tried -", "output": output})
            self.assertEqual(out[1], {"id": "e2", "input": E1_NOTES + " | fix whole w h o l e | tried alone whole",
                                      "output": output})
        out = export.export_split_rows([E1_FIRST], "proposer", "regex-bare-one-solver")[0]
        self.assertEqual(out["input"], "^[^ailnoruv]l[^ainruv][^ainruv]e$ has o | tried -")
        reader = {"id": "n1", "board": "x", "history": E1, "depth": 2, "fit_valid": 8, "fit_pool": 4,
                  "source": "solver"}
        self.assertEqual(export.export_split_rows([reader], "reader", "pairs-notes"),
                         [{"id": "n1", "input": "l1u0n0a0r0 o1l2i0v0e2", "output": E1_NOTES}])
        self.assertEqual(export.export_split_rows([reader], "reader", "split-regex-bare"),
                         [{"id": "n1", "input": "lunar 10000 olive 12002",
                           "output": "^[^ailnoruv]l[^ainruv][^ainruv]e$ has o"}])
        # The repair targets keep whole's letters: _ l o _ e.
        self.assertEqual(game.repair_pattern(game.facts(history(E1_REPAIR)), "whole"), (None, "l", "o", None, "e"))

    def test_every_format_on_the_committed_files(self):
        for split in ("valid", "hidden"):
            for fmt in game.READER_FORMATS:
                board, wording, words = game.reader_format_parts(fmt)
                out = export.export_split_rows(READ[split], "reader", fmt)
                for src, row in zip(READ[split], out):
                    self.assertEqual(list(row), ["id", "input", "output"])
                    self.assertEqual(game.parse(row["input"]), history(src))
                    self.assertEqual(row["output"], game.notes(src["history"], wording, words))
            for fmt in game.PROPOSER_FORMATS:
                wording, words, target = game.proposer_format_parts(fmt)
                out = export.export_split_rows(PROP[split], "proposer", fmt)
                for src, row in zip(PROP[split], out):
                    notes, fix, tried = game.parse_proposer(row["input"])
                    self.assertEqual((notes, fix, tried),
                                     (game.notes(src["history"], wording, words), src["fix"], src["tried"]))
                    listed = game.split_words(row["output"])
                    self.assertEqual(listed, row["output"].split(" "))
                    if target.startswith("list"):
                        self.assertLessEqual(len(listed), game.PROPOSER_LIST)
                    else:
                        self.assertEqual(len(listed), 1)
        # A train row of each kind exports in every format.
        rows = [next(r for r in PROP["train"] if r["kind"] == k) for k in ("first", "tried", "repair")]
        for fmt in game.PROPOSER_FORMATS:
            out = export.export_split_rows(rows, "proposer", fmt)
            self.assertIn(" | fix ", out[2]["input"])

    def test_broken_rows_are_refused(self):
        r = E1_FIRST
        broken = [
            dict(r, random=["globe", "whole"]),            # whole does not fit
            dict(r, az=["close", "elope", "alone"]),       # alone does not fit
            dict(r, solver="olive"),                       # olive does not fit
            dict(r, random=["globe", "globe"]),            # a repeat
            dict(r, az=["elope", "close"]),                # not in a to z order
            dict(r, tried=["globe"]),                      # a target was tried, and a tried word fits
            dict(r, tried=["slope", "whole"], random=["globe"], az=["close"], solver="close"),  # tried word fits
            dict(E1_REPAIR, tried=["alone"]),              # fix word not in tried
            dict(r, random=[]),                            # nothing to write
        ]
        for row in broken:
            with self.subTest(row), self.assertRaises(ValueError):
                export.export_split_rows([row], "proposer", "notes-list-random")
        with self.assertRaises(ValueError):
            export.export_split_rows([r, r], "proposer", "notes-list-random")
        for task, fmt in (("proposer", "pairs-notes"), ("reader", "notes-list-random"), ("reader", "pairs"),
                          ("referee", "notes-list-random"), ("proposer", "notes")):
            with self.assertRaises(ValueError):
                export.export_split_rows([r], task, fmt)
        for task, fmt in (("reader", "pairs"), ("proposer", "pairs-notes"), ("referee", "pairs-notes"),
                          ("board", "notes-list-random")):
            with self.assertRaises(ValueError):
                export.instructions(task, fmt)
        self.assertEqual(export.ALL_TASKS, export.TASKS + game.SPLIT_TASKS)
        self.assertEqual(export.SPLIT_EXPORT_TASKS, game.SPLIT_TASKS)

    def test_main(self):
        quiet = contextlib.redirect_stdout(io.StringIO())
        loud = contextlib.redirect_stderr(io.StringIO())
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "rows.jsonl")
            for task, fmt in (("reader", "pairs-notes"), ("proposer", "notes-list-random")):
                src = os.path.join(DATA, f"{task}.train.jsonl")
                self.assertEqual(export.main([src, "--task", task, "--format", fmt, "--limit", "5", "--out", out]), 0)
                data = read_bytes(out)
                self.assertNotIn(b"\r", data)
                rows = [json.loads(line) for line in data.decode("utf-8").splitlines()]
                self.assertEqual(rows, export.export_split_rows(READ["train"] if task == "reader" else PROP["train"],
                                                                task, fmt, limit=5))
            for fmt in game.READER_FORMATS:
                self.assertEqual(export.main(["--instructions", "--task", "reader", "--format", fmt, "--out", out]), 0)
                self.assertEqual(read_bytes(out).decode("utf-8"), game.READER_INSTRUCTIONS[fmt] + "\n")
            for fmt in game.PROPOSER_FORMATS:
                self.assertEqual(export.main(["--instructions", "--task", "proposer", "--format", fmt,
                                              "--out", out]), 0)
                self.assertEqual(read_bytes(out).decode("utf-8"), game.PROPOSER_INSTRUCTIONS[fmt] + "\n")
            for bad in (["--instructions", "--task", "reader", "--format", "pairs"],
                        ["--instructions", "--task", "proposer", "--format", "pairs-notes"],
                        ["--instructions", "--task", "board", "--format", "pairs-notes"],
                        ["--instructions", "--task", "referee", "--format", "notes-list-az"]):
                with quiet, loud, self.assertRaises(SystemExit):
                    export.main(bad + ["--out", out])


class Words(unittest.TestCase):
    def test_no_banned_names_in_the_new_files(self):
        names = ["split_rows.py", "test_split_rows.py", "export.py"] + [
            os.path.join("data", n) for n in sorted(RAW)] + [os.path.join("data", "split_manifest.json")]
        for name in names:
            text = read_bytes(os.path.join(HERE, name)).decode("utf-8").lower()
            for bad in (w[::-1] for w in ("eldrow", "semit kroy wen", "edom drah")):
                self.assertNotIn(bad, text, name)
            self.assertIsNone(re.search(r"\bn" + "yt\\b", text), name)

    def test_no_held_word_anywhere(self):
        for name, data in RAW.items():
            strings = set(re.findall(r"\b[a-z]{5}\b", data.decode("utf-8")))
            self.assertEqual([s for s in sorted(strings) if held(s)], [], name)


if __name__ == "__main__":
    unittest.main()
