"""Tests for the rows for whole games (built by play_rows.py), their mixes and their export.

    python -I -m unittest discover -s fiveletter -p "test_play_rows.py"

These read the files as committed and check every row against the real rules.
They rebuild only a small version of the files (300 games rows, 100 Reader
rows, the drill for 32 words); for the full rebuild, run
python -I fiveletter/play_rows.py --check (about 9 minutes). No GPU and no
torch: the training code is only asked for its rows.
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import export  # noqa: E402
import game  # noqa: E402
import play_rows  # noqa: E402
import solver  # noqa: E402
import split_rows  # noqa: E402
import team_rows  # noqa: E402
import train_local  # noqa: E402

DATA = os.path.join(HERE, "data")
WORDS = os.path.join(HERE, "words")
COUNTS = {"games": 12000, "drill-strict": 2798, "drill-full": 4046, "reader": 4000}
PROPOSER_FIELDS = ["id", "board", "kind", "history", "tried", "tried_kinds", "fix", "fix_kind", "fix_adds",
                   "random", "az", "solver", "targets", "depth", "fit_valid", "fit_pool", "source", "secret", "unfit"]
GAMES_FIELDS = PROPOSER_FIELDS + ["target_set", "game"]
DRILL_FIELDS = PROPOSER_FIELDS + ["rank", "target_set"]
READER_FIELDS = ["id", "board", "history", "depth", "fit_valid", "fit_pool", "source", "unfit", "secret", "game"]
FIELDS = {"games": GAMES_FIELDS, "drill-strict": DRILL_FIELDS, "drill-full": DRILL_FIELDS, "reader": READER_FIELDS}
SMALL = {"games_rows": 300, "reader_rows": 100}


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def read_words(name):
    return solver.read_words(os.path.join(WORDS, name))


def strip_id(r):
    return {k: v for k, v in r.items() if k != "id"}


def setUpModule():
    global C, RAW, ROWS, MANIFEST, POOL, ANSWERS, HOLD, DRILL_WORDS, SMALL_FILES
    C = play_rows.Context()
    RAW, ROWS = {}, {}
    for name, fname in play_rows.FILES.items():
        RAW[name] = read_bytes(os.path.join(DATA, fname))
        ROWS[name] = [json.loads(line) for line in RAW[name].decode("utf-8").split("\n") if line]
    with open(os.path.join(DATA, play_rows.MANIFEST), encoding="utf-8") as f:
        MANIFEST = json.load(f)
    POOL = read_words("pool.txt")
    ANSWERS = {k: read_words(f"answers_{k}.txt") for k in ("a", "v", "b")}
    HOLD = solver.read_hold(os.path.join(WORDS, "hold.sha256"))
    DRILL_WORDS = sorted(set(["watch", "globe"] + POOL[:30]))
    SMALL_FILES = play_rows.build(drill_words=DRILL_WORDS, **SMALL)


class Files(unittest.TestCase):
    def test_lf_utf8_one_object_per_line(self):
        for name, data in RAW.items():
            self.assertNotIn(b"\r", data, name)
            self.assertTrue(data.endswith(b"\n"), name)
            lines = data.decode("utf-8").split("\n")[:-1]
            self.assertEqual(lines, [json.dumps(r) for r in ROWS[name]], name)
            self.assertEqual(len(ROWS[name]), COUNTS[name], name)
            ids = [r["id"] for r in ROWS[name]]
            self.assertEqual(ids, [f"{play_rows.PREFIX[name]}{k:05d}" for k in range(1, len(ids) + 1)], name)
            for r in ROWS[name]:
                self.assertEqual(list(r), FIELDS[name], r["id"])
        manifest = read_bytes(os.path.join(DATA, play_rows.MANIFEST))
        self.assertNotIn(b"\r", manifest)

    def test_ids_do_not_collide_with_the_older_rows(self):
        ours = {r["id"] for rows in ROWS.values() for r in rows}
        for name in ("reader.train.jsonl", "proposer.train.jsonl", "reader.valid.jsonl", "proposer.valid.jsonl",
                     "reader.hidden.jsonl", "proposer.hidden.jsonl"):
            theirs = {r["id"] for r in team_rows.read_jsonl(os.path.join(DATA, name))}
            self.assertFalse(ours & theirs, name)

    def test_manifest(self):
        for name, fname in play_rows.FILES.items():
            info = MANIFEST["files"][fname]
            self.assertEqual(info["sha256"], hashlib.sha256(RAW[name]).hexdigest(), name)
            self.assertEqual(info["rows"], len(ROWS[name]), name)
        for name, digest in MANIFEST["inputs"].items():
            self.assertEqual(digest, hashlib.sha256(read_bytes(os.path.join(HERE, name))).hexdigest(), name)
        self.assertEqual(list(MANIFEST["inputs"]), list(play_rows.INPUTS))
        self.assertEqual(MANIFEST["seeds"], play_rows.SEEDS)
        self.assertEqual(MANIFEST["openers"], solver.load().openers(play_rows.OPENERS))
        runs = "".join(d + "\n" for d in sorted(split_rows.SPLIT_BLOCKED_RUNS)).encode("ascii")
        self.assertEqual(MANIFEST["split_blocked_runs_sha256"], hashlib.sha256(runs).hexdigest())
        walk = MANIFEST["walk"]
        self.assertEqual(sum(walk["games_by_policy"].values()), walk["games"])
        self.assertEqual(walk["turns_by_depth"]["0"], walk["games"])


class Rules(unittest.TestCase):
    def test_check_rows_on_the_committed_files(self):
        for name in play_rows.FILES:
            play_rows.check_rows(C, name, ROWS[name])

    def test_check_rows_refuses_broken_rows(self):
        row = next(r for r in ROWS["games"] if r["kind"] == "tried" and r["targets"] > 1)
        valid_board = next(b for b in team_rows.read_jsonl(os.path.join(DATA, "valid.boards.jsonl")) if b["history"])
        h = team_rows.history_of(row)
        unfit = next(x for x in C.w.pool_list if not game.fits(x, h))
        broken = [
            dict(row, random=[unfit] + row["random"][1:]),        # a target that does not fit
            dict(row, tried=row["tried"] + [row["az"][0]]),       # a target was tried
            dict(row, solver=row["az"][-1] if row["az"][-1] != row["solver"] else row["az"][0]),
            dict(row, unfit=row["unfit"] + 1),
            dict(row, fit_pool=row["fit_pool"] + 1),
            dict(row, secret=next(x for x in C.w.pool_list if not game.fits(x, h))),
            dict(row, history=valid_board["history"]),            # a board of the validation file
        ]
        for r in broken:
            with self.subTest(r), self.assertRaises(SystemExit):
                play_rows.check_rows(C, "games", [r])
        with self.assertRaises(SystemExit):
            play_rows.check_rows(C, "games", [row, dict(row, id="pg99999")])  # the same input twice
        drill = ROWS["drill-full"][0]
        with self.assertRaises(SystemExit):
            play_rows.check_rows(C, "games", [drill])                       # a pin row is not a games row
        with self.assertRaises(SystemExit):
            play_rows.check_rows(C, "drill-full", [dict(drill, history=drill["history"][:-1])])

    def test_every_proposer_row_with_game_fits(self):
        # Independent of play_rows: targets fit and are pool words, not held and not tried; tried words do not fit;
        # the marks follow from the secret, which is never a guess on its own board.
        pool, valid = set(POOL), set(read_words("valid.txt"))
        for name in ("games", "drill-strict", "drill-full"):
            for r in ROWS[name]:
                h = team_rows.history_of(r)
                if r["secret"] is not None:
                    for g, ms in r["history"]:
                        self.assertEqual("".join(map(str, game.clue(g, r["secret"]))), ms, r["id"])
                        self.assertNotEqual(g, r["secret"], r["id"])
                for x in r["random"] + r["az"] + [r["solver"]]:
                    self.assertIn(x, pool, r["id"])
                    self.assertNotIn(solver.digest(x), HOLD, r["id"])
                    self.assertNotIn(x, r["tried"], r["id"])
                    self.assertTrue(game.fits(x, h), r["id"])
                for x in r["tried"]:
                    self.assertFalse(game.fits(x, h), r["id"])
                    self.assertNotIn(solver.digest(x), HOLD, r["id"])
                    if x not in valid:
                        self.assertFalse(split_rows.blocked(x), r["id"])
                self.assertEqual(len(set(r["random"])), min(game.PROPOSER_LIST, r["targets"]), r["id"])
                self.assertEqual(r["az"], sorted(r["az"]), r["id"])
                self.assertEqual(r["depth"], len(h), r["id"])

    def test_solver_and_pins_by_brute_force(self):
        # A sample, with the slow, plain path: every pool word through game.fits, and solver.best.
        s = solver.load()
        boards = {}
        for r in ROWS["games"]:
            if r["target_set"] == "fit_pool":
                boards.setdefault(json.dumps(r["history"]), r)
        sample = list(boards.values())[::40]
        self.assertGreater(len(sample), 100)
        for r in sample:
            h = team_rows.history_of(r)
            fit = [x for x in POOL if game.fits(x, h)]
            self.assertEqual((r["targets"], r["az"]), (len(fit), fit[:game.PROPOSER_LIST]), r["id"])
            self.assertEqual(r["solver"], s.best(h), r["id"])
        for r in ROWS["drill-full"][::40]:
            h = team_rows.history_of(r)
            self.assertEqual([x for x in POOL if game.fits(x, h)], [r["secret"]], r["id"])

    def test_no_board_of_the_validation_or_hidden_files(self):
        taken = set()
        for split in ("valid", "hidden"):
            for b in team_rows.read_jsonl(os.path.join(DATA, f"{split}.boards.jsonl")):
                taken.add(json.dumps(b["history"]))
        for name, rows in ROWS.items():
            self.assertFalse({json.dumps(r["history"]) for r in rows if r["history"]} & taken, name)

    def test_drill_strict_holds_no_validation_or_hidden_secret_as_a_target(self):
        held_out = set(ANSWERS["v"]) | set(ANSWERS["b"])
        for r in ROWS["drill-strict"]:
            self.assertFalse(held_out & set(r["random"] + r["az"] + [r["solver"]]), r["id"])
            self.assertNotIn(r["secret"], held_out, r["id"])

    def test_no_held_word_anywhere(self):
        for name, data in RAW.items():
            strings = set(re.findall(r"\b[a-z]{5}\b", data.decode("utf-8")))
            self.assertEqual([s for s in sorted(strings) if solver.digest(s) in HOLD], [], name)

    def test_no_repeated_input_but_the_openers(self):
        for name in ("games", "drill-strict", "drill-full"):
            keys = Counter((json.dumps(r["history"]), tuple(r["tried"])) for r in ROWS[name])
            repeats = {k: n for k, n in keys.items() if n > 1}
            if name == "games":
                self.assertEqual(repeats, {("[]", ()): play_rows.OPENER_ROWS})
            else:
                self.assertEqual(repeats, {}, name)
        self.assertEqual(len({json.dumps(r["history"]) for r in ROWS["reader"]}), COUNTS["reader"])

    def test_tried_words_are_never_on_the_board(self):
        for r in ROWS["games"]:
            self.assertFalse(set(r["tried"]) & {g for g, _ in r["history"]}, r["id"])


class TurnMix(unittest.TestCase):
    def test_counts_by_depth_kind_and_source(self):
        rows = ROWS["games"]
        info = MANIFEST["files"]["proposer.games.jsonl"]
        depths = Counter(r["depth"] for r in rows)
        self.assertEqual(info["by_depth"], {str(d): depths[d] for d in sorted(depths)})
        self.assertEqual(set(depths), {0, 1, 2, 3, 4, 5})
        self.assertEqual(depths[0], play_rows.OPENER_ROWS)
        self.assertEqual(Counter(r["kind"] for r in rows), info["by_kind"])
        self.assertEqual(set(info["by_kind"]), {"first", "tried"})
        self.assertEqual(Counter(r["source"] for r in rows), info["by_source"])
        self.assertEqual(set(info["by_source"]), set(play_rows.SOURCES))
        for policy in play_rows.POLICIES:
            for kind in ("first", "tried"):
                self.assertTrue(any(r["source"] == policy and r["kind"] == kind for r in rows), (policy, kind))
        # Some boards hold a guess that did not fit, as in real play under the standard rules.
        self.assertTrue(any(r["unfit"] for r in rows))
        for r in rows:
            if r["kind"] == "tried":
                self.assertTrue(1 <= len(r["tried"]) <= play_rows.TRIED_MAX, r["id"])
            self.assertEqual(r["target_set"], "openers" if not r["history"] else "fit_pool", r["id"])

    def test_opener_rows(self):
        rows = [r for r in ROWS["games"] if r["target_set"] == "openers"]
        openers = MANIFEST["openers"]
        self.assertEqual(len(rows), play_rows.OPENER_ROWS)
        for r in rows:
            self.assertEqual((r["kind"], r["history"], r["tried"], r["solver"], r["targets"], r["source"]),
                             ("first", [], [], "trace", 20, "openers"))
            self.assertEqual(len(r["random"]), 8)
            self.assertLessEqual(set(r["random"]), set(openers))
        self.assertGreater(len({tuple(r["random"]) for r in rows}), 90)

    def test_reader_rows(self):
        rows = ROWS["reader"]
        info = MANIFEST["files"]["reader.games.jsonl"]
        self.assertGreaterEqual(sum(1 for r in rows if r["unfit"] >= 1) / len(rows), 0.5)
        self.assertEqual(info["unfit_share"], round(sum(1 for r in rows if r["unfit"] >= 1) / len(rows), 4))
        self.assertEqual(set(r["depth"] for r in rows), {1, 2, 3, 4, 5})
        for r in rows[:500]:
            out = export.export_split_rows([r], "reader", "pairs-notes")[0]
            self.assertEqual(out["output"], game.notes(r["history"]))
            self.assertEqual(game.parse(out["input"]), team_rows.history_of(r))


class Drill(unittest.TestCase):
    def test_words_and_ranks(self):
        for name, words in (("drill-strict", ANSWERS["a"]), ("drill-full", POOL)):
            rows = ROWS[name]
            self.assertEqual([r["secret"] for r in rows], [w for w in words for _ in range(2)], name)
            self.assertEqual([r["rank"] for r in rows], [1, 2] * len(words), name)
            for a, b in zip(rows[::2], rows[1::2]):
                self.assertNotEqual(a["history"], b["history"], a["id"])
            info = MANIFEST["files"][play_rows.FILES[name]]
            self.assertEqual(info["words"], len(words))
        full = {(r["secret"], r["rank"]): strip_id(r) for r in ROWS["drill-full"]}
        for r in ROWS["drill-strict"]:
            self.assertEqual(strip_id(r), full[(r["secret"], r["rank"])], r["id"])

    def test_a_small_drill_gives_the_same_rows(self):
        small = [json.loads(line) for line in SMALL_FILES["proposer.drill-full.jsonl"].decode().splitlines()]
        full = {(r["secret"], r["rank"]): strip_id(r) for r in ROWS["drill-full"]}
        self.assertEqual(sorted({r["secret"] for r in small}), DRILL_WORDS)
        for r in small:
            self.assertEqual(strip_id(r), full[(r["secret"], r["rank"])], r["id"])


class Mixes(unittest.TestCase):
    WANT = {("games", 11000): (0, 11000), ("games", 5000): (0, 5000),
            ("games+drill-strict", 11000): (2798, 8202), ("games+drill-strict", 5000): (1399, 3601),
            ("games+drill-full", 11000): (4046, 6954), ("games+drill-full", 5000): (2023, 2977)}

    def test_proposer_mixes(self):
        for (name, size), (drill, games) in self.WANT.items():
            rows = play_rows.mix_rows(name, size)
            self.assertEqual(len(rows), size)
            self.assertEqual(len({r["id"] for r in rows}), size)
            want = {"pg": games}
            if drill:
                want["ps" if name.endswith("strict") else "pf"] = drill
            self.assertEqual(Counter(r["id"][:2] for r in rows), want, (name, size))
            self.assertEqual(rows, play_rows.mix_rows(name, size), (name, size))
            if drill and size < play_rows.DRILL_ALL_FROM:
                self.assertEqual({r["rank"] for r in rows if r["kind"] == "drill"}, {1})
            info = MANIFEST["mixes"][f"{name}:{size}"]
            self.assertEqual(info["rows"], size)
            self.assertEqual(info["from_file"], dict(sorted(want.items())))
            self.assertEqual(Counter(info["by_kind"]), Counter(r["kind"] for r in rows))
            self.assertEqual(info["by_depth"], split_rows.by_depth(rows))
        self.assertEqual(play_rows.mix_rows("games", 5000), ROWS["games"][:5000])

    def test_reader_mix(self):
        rows = play_rows.mix_rows("reader-games", 10000)
        self.assertEqual(Counter(r["id"][:2] for r in rows), {"ng": 4000, "nt": 6000})
        train = team_rows.read_jsonl(os.path.join(DATA, "reader.train.jsonl"))
        self.assertEqual(sorted(r["id"] for r in rows if r["id"].startswith("nt")),
                         sorted(r["id"] for r in train[:6000]))
        self.assertEqual(rows, play_rows.mix_rows("reader-games", 10000))

    def test_refusals(self):
        for name, size in (("games", 0), ("games", 12001), ("games+drill-full", 2023), ("games+drill-full", 16047),
                           ("games+drill-strict", 1399), ("reader-games", 4000), ("reader-games", 16001),
                           ("nothing", 100), ("games", 1.5), ("games", True)):
            with self.subTest((name, size)), self.assertRaises(ValueError):
                play_rows.mix_rows(name, size)
        self.assertEqual(len(play_rows.mix_rows("games+drill-full", 16046)), 16046)


class Export(unittest.TestCase):
    def test_main_with_a_mix(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "rows.jsonl")
            for args, n in ((["--task", "proposer", "--mix", "games+drill-strict", "--size", "5000",
                              "--format", "notes-list-random-spelled"], 5000),
                            (["--task", "reader", "--mix", "reader-games", "--size", "4500",
                              "--format", "pairs-notes"], 4500)):
                self.assertEqual(export.main(args + ["--out", out]), 0)
                data = read_bytes(out)
                self.assertNotIn(b"\r", data)
                rows = [json.loads(line) for line in data.decode("utf-8").splitlines()]
                self.assertEqual(len(rows), n)
                task = args[1]
                want = export.export_split_rows(play_rows.mix_rows(args[3], n), task, args[7])
                self.assertEqual(rows, want)

    def test_every_proposer_row_exports(self):
        for name in ("games", "drill-strict", "drill-full"):
            for fmt in ("notes-list-random", "notes-list-random-spelled"):
                out = export.export_split_rows(ROWS[name], "proposer", fmt)
                self.assertEqual(len(out), len(ROWS[name]))
                for src, row in zip(ROWS[name][:200], out):
                    notes, fix, tried = game.parse_proposer(row["input"])
                    self.assertEqual((notes, fix, tried), (game.notes(src["history"]), None, src["tried"]))
                    words = game.split_words(game.unspell(row["output"]) if fmt.endswith("spelled") else row["output"])
                    self.assertEqual(words, src["random"])

    def test_argparse_refusals(self):
        quiet = contextlib.redirect_stdout(io.StringIO())
        loud = contextlib.redirect_stderr(io.StringIO())
        src = os.path.join(DATA, "proposer.games.jsonl")
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "rows.jsonl")
            for bad in ([src, "--task", "proposer", "--mix", "games", "--format", "notes-list-random"],
                        [src, "--task", "proposer", "--size", "100", "--format", "notes-list-random"],
                        ["--task", "reader", "--mix", "games", "--format", "pairs-notes"],
                        ["--task", "proposer", "--mix", "reader-games", "--format", "notes-list-random"],
                        ["--task", "proposer", "--mix", "games", "--size", "0", "--format", "notes-list-random"],
                        ["--task", "proposer", "--mix", "games", "--size", "12001", "--format", "notes-list-random"],
                        ["--task", "proposer", "--mix", "nothing", "--format", "notes-list-random"],
                        ["--task", "proposer", "--mix", "games", "--instructions", "--format", "notes-list-random"]):
                with self.subTest(bad), quiet, loud, self.assertRaises(SystemExit):
                    export.main(bad + ["--out", out])
            # The new files also export directly, like any Proposer or Reader file.
            self.assertEqual(export.main([src, "--task", "proposer", "--format", "notes-list-random-spelled",
                                          "--limit", "5", "--out", out]), 0)
            self.assertEqual(len(read_bytes(out).decode("utf-8").splitlines()), 5)


class TrainLocal(unittest.TestCase):
    def test_rows_for_training(self):
        self.assertEqual(train_local.train_rows_for("proposer", 300), train_local.pick_train_rows("proposer", 300))
        self.assertEqual(train_local.train_rows_for("proposer", 5000, "games"), play_rows.mix_rows("games", 5000))
        self.assertEqual(train_local.train_rows_for("reader", 4500, "reader-games"),
                         play_rows.mix_rows("reader-games", 4500))
        for task, n, mix in (("reader", 5000, "games"), ("proposer", 5000, "reader-games"),
                             ("proposer", 20000, "games")):
            with self.subTest((task, n, mix)), self.assertRaises(SystemExit):
                train_local.train_rows_for(task, n, mix)
        self.assertEqual(train_local.MIX_NAMES, tuple(play_rows.MIXES))
        self.assertEqual(train_local.MIX_TASKS, play_rows.MIXES)
        self.assertNotIn("torch", sys.modules)

    def test_parser_refuses_a_mix_of_another_task(self):
        quiet = contextlib.redirect_stdout(io.StringIO())
        loud = contextlib.redirect_stderr(io.StringIO())
        for bad in (["--task", "reader", "--format", "pairs-notes", "--mix", "games"],
                    ["--task", "proposer", "--format", "notes-list-random", "--mix", "reader-games"],
                    ["--task", "proposer", "--format", "notes-list-random", "--mix", "nothing"]):
            with self.subTest(bad), quiet, loud, self.assertRaises(SystemExit):
                train_local.main(bad)
        self.assertNotIn("torch", sys.modules)


class Rebuild(unittest.TestCase):
    def test_small_build_is_reproducible(self):
        files = SMALL_FILES
        self.assertEqual(set(files), set(play_rows.FILES.values()) | {play_rows.MANIFEST})
        games = [json.loads(line) for line in files["proposer.games.jsonl"].decode("utf-8").splitlines()]
        self.assertEqual(len(games), 300)
        # The walk is the same walk: every board row of the small build is a row of the committed file.
        committed = {json.dumps(strip_id(r), sort_keys=True) for r in ROWS["games"]}
        for r in games:
            if r["history"]:
                self.assertIn(json.dumps(strip_id(r), sort_keys=True), committed, r["id"])
        self.assertIsNone(json.loads(files[play_rows.MANIFEST])["mixes"])
        # Child processes with other string hash seeds give the same bytes.
        code = ("import hashlib, json, sys; sys.path.insert(0, sys.argv[1]); import play_rows; "
                f"f = play_rows.build(drill_words={DRILL_WORDS!r}, **{SMALL!r}); "
                "print(json.dumps({k: hashlib.sha256(v).hexdigest() for k, v in f.items()}))")
        want = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
        for seed in ("0", "12345"):
            env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
            env["PYTHONHASHSEED"] = seed
            out = subprocess.run([sys.executable, "-s", "-c", code, HERE], env=env, capture_output=True,
                                 text=True, check=True)
            self.assertEqual(json.loads(out.stdout), want, seed)


class TestRepoRules(unittest.TestCase):
    def test_no_banned_names_in_the_new_files(self):
        names = ["play_rows.py", "test_play_rows.py"] + [os.path.join("data", f) for f in play_rows.FILES.values()]
        names.append(os.path.join("data", play_rows.MANIFEST))
        for name in names:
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
