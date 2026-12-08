"""Tests for team.py (the loop and its backends) and the parts of train_local.py
that need no model: the output shapes, their token tables and the scoring.

    python -I -m unittest discover -s fiveletter -p "test_team.py"

Everything runs on the CPU with fake backends; no model is loaded and torch
is never imported.
"""

import contextlib
import http.server
import io
import json
import os
import sys
import tempfile
import threading
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import game  # noqa: E402
import score  # noqa: E402
import team  # noqa: E402
import train_local  # noqa: E402

EX = [list(p) for p in game.EXAMPLE]  # lunar 10000, olive 12002; secret globe
END = 99  # the end-of-turn token id in the made-up vocabulary


def setUpModule():
    global WORLD, BOARDS, GRADER
    WORLD = team.FakeWorld()
    BOARDS = team.read_boards("valid", 40)
    GRADER = score.load_grader()


class Scripted(team.Backend):
    """Answers from a list, in order, for one task; records every call."""

    def __init__(self, answers, tries=2):
        super().__init__(temperature=1.0, tries=tries)
        self.answers = list(answers)
        self.asked = []

    def calls(self, task, fmt, text, temperature, seeds):
        out = []
        for seed in seeds:
            a = self.answers.pop(0) if self.answers else ""
            self.asked.append((task, text, temperature, seed))
            self.record(task, fmt, text, a, seconds=0.0, tokens_in=10, tokens_out=2)
            out.append(a)
        return out


class Agreeing(team.Backend):
    """A broken referee: it always gives the marks the board shows for the guess asked."""

    def __init__(self):
        super().__init__()
        self.board = {}

    def calls(self, task, fmt, text, temperature, seeds):
        guess, _ = game.parse_referee(text)
        a = team.marks_text(self.board[guess])
        for _ in seeds:
            self.record(task, fmt, text, a, seconds=0.0)
        return [a] * len(seeds)


class Contrary(team.Backend):
    """A broken referee: it never gives the board's marks."""

    def calls(self, task, fmt, text, temperature, seeds):
        for _ in seeds:
            self.record(task, fmt, text, "22222", seconds=0.0)
        return ["22222"] * len(seeds)


def perfect():
    return team.FakeBackend(WORLD, player_valid=1.0, referee_acc=1.0, wordcheck_acc=1.0, seed=3)


class TestShapes(unittest.TestCase):
    PIECES = ["a", "b", "ab", "abc", "abcde", "abcdef", "Ġa", "A", "0", "1", "2", "01", "012", "3",
              "yes", "y", "es", "e", "s", "no", "n", "o", "yesno", "ye", "<|im_end|>", ""]

    def ids(self, *pieces):
        return {self.PIECES.index(p) for p in pieces}

    def test_player_table(self):
        shape = train_local.SHAPES["player"]
        self.assertEqual(shape.max_chars, 5)
        table = shape.table(self.PIECES)
        lower = ("a", "b", "ab", "abc", "abcde", "yes", "y", "es", "e", "s", "no", "n", "o", "yesno", "ye")
        self.assertEqual(set(table[0]), self.ids(*lower))
        self.assertEqual(table[0][self.PIECES.index("abc")], 3)
        self.assertEqual(set(table[4]), self.ids("a", "b", "y", "e", "s", "n", "o"))
        self.assertEqual(table[5], {})
        self.assertEqual(shape.allowed(table, 5, END), {END})
        self.assertNotIn(END, shape.allowed(table, 4, END))
        self.assertEqual(shape.state_after(table, [self.PIECES.index("ab"), self.PIECES.index("abc")]), 5)
        self.assertIsNone(shape.state_after(table, [self.PIECES.index("abcde"), self.PIECES.index("a")]))
        self.assertTrue(shape.matches("crane"))
        self.assertFalse(shape.matches("Crane"))
        self.assertFalse(shape.matches("cran"))

    def test_referee_table(self):
        shape = train_local.SHAPES["referee"]
        table = shape.table(self.PIECES)
        self.assertEqual(set(table[0]), self.ids("0", "1", "2", "01", "012"))
        self.assertEqual(set(table[3]), self.ids("0", "1", "2", "01"))
        self.assertEqual(set(table[4]), self.ids("0", "1", "2"))
        self.assertEqual(shape.allowed(table, 5, END), {END})
        self.assertTrue(shape.matches("00102"))
        self.assertFalse(shape.matches("00103"))

    def test_wordcheck_table(self):
        shape = train_local.SHAPES["wordcheck"]
        self.assertEqual(shape.max_chars, 3)
        table = shape.table(self.PIECES)
        self.assertEqual(set(table[0]), self.ids("yes", "y", "ye", "no", "n"))
        after_y = table[0][self.PIECES.index("y")]
        self.assertEqual(set(table[after_y]), self.ids("e", "es"))
        after_n = table[0][self.PIECES.index("n")]
        self.assertEqual(set(table[after_n]), self.ids("o"))
        yes = table[0][self.PIECES.index("yes")]
        self.assertEqual(shape.allowed(table, yes, END), {END})
        self.assertEqual(shape.state_after(table, [self.PIECES.index("ye"), self.PIECES.index("s")]), yes)
        self.assertTrue(shape.matches("no"))
        self.assertFalse(shape.matches("n"))
        self.assertFalse(shape.matches("yesno"))

    def test_bad_shapes(self):
        with self.assertRaises(ValueError):
            train_local.Shape("loop", [{"a": 0}], {0})
        with self.assertRaises(ValueError):  # no token can spell a digit
            train_local.SHAPES["referee"].table(["a", "b"])


class TestScoring(unittest.TestCase):
    def test_referee(self):
        rows = [
            {"id": "r1", "guess": "x", "word": "x", "marks": "00102", "kind": "game"},
            {"id": "r2", "guess": "x", "word": "x", "marks": "22000", "kind": "repeat"},
            {"id": "r3", "guess": "x", "word": "x", "marks": "10000", "kind": "random"},
            {"id": "r4", "guess": "x", "word": "x", "marks": "00000", "kind": "game"},
        ]
        s = train_local.score_referee(rows, ["00102", "22010", "01100", None])
        self.assertEqual((s["rows"], s["right"], s["wrong"], s["share"]), (4, 1, 3, 0.25))
        self.assertEqual(s["wilson95"], score.wilson(1, 4))
        self.assertEqual(s["not_five_marks"], 1)
        self.assertEqual(s["wrong_by_spots"], {"1": 1, "2": 0, "3": 1, "4": 0, "5": 0})
        m = s["marks"]
        self.assertEqual((m["total"], m["right"], m["share"]), (20, 11, 0.55))
        self.assertEqual(m["by_spot"], [0.5, 0.5, 0.5, 0.5, 0.75])
        self.assertEqual(m["confusion"], {"0": {"0": 7, "1": 3, "2": 0}, "1": {"0": 1, "1": 1, "2": 0},
                                          "2": {"0": 0, "1": 0, "2": 3}})
        self.assertEqual(m["by_true_mark"], {"0": round(7 / 15, 4), "1": 0.5, "2": 1.0})
        self.assertEqual(s["by_kind"], {"game": {"rows": 2, "right": 1, "share": 0.5},
                                        "random": {"rows": 1, "right": 0, "share": 0.0},
                                        "repeat": {"rows": 1, "right": 0, "share": 0.0}})
        self.assertEqual(s["by_nonzero_marks"], {"0": {"rows": 1, "right": 0, "share": 0.0},
                                                 "1": {"rows": 1, "right": 0, "share": 0.0},
                                                 "2": {"rows": 2, "right": 1, "share": 0.5}})
        with self.assertRaises(ValueError):
            train_local.score_referee(rows, ["00102"])

    def test_wordcheck(self):
        rows = [
            {"id": "w1", "letters": "crane", "answer": "yes", "kind": "common"},
            {"id": "w2", "letters": "cupid", "answer": "yes", "kind": "other"},
            {"id": "w3", "letters": "crant", "answer": "no", "kind": "one_change"},
            {"id": "w4", "letters": "racne", "answer": "no", "kind": "shuffle"},
            {"id": "w5", "letters": "brane", "answer": "no", "kind": "one_change"},
        ]
        s = train_local.score_wordcheck(rows, ["yes", "no", "no", "yes", "maybe"])
        self.assertEqual((s["rows"], s["right"], s["share"]), (5, 2, 0.4))
        self.assertEqual(s["confusion"], {"yes": {"yes": 1, "no": 1, "other": 0},
                                          "no": {"yes": 1, "no": 1, "other": 1}})
        self.assertEqual(s["by_kind"]["one_change"],
                         {"rows": 2, "right": 1, "yes": 0, "no": 1, "other": 1, "share": 0.5})
        self.assertEqual(s["by_kind"]["shuffle"], {"rows": 1, "right": 0, "yes": 1, "no": 0, "other": 0, "share": 0.0})


class TestTrainLocalWithoutModel(unittest.TestCase):
    def test_no_torch(self):
        self.assertNotIn("torch", sys.modules)

    def test_rules_and_rows(self):
        self.assertEqual(train_local.rules("player", "pairs"), game.INSTRUCTIONS["pairs"])
        self.assertEqual(train_local.rules("referee", "spaced"), game.TEAM_INSTRUCTIONS["referee"]["spaced"])
        ref = train_local.upload_rows("referee", "spaced", [{"id": "r", "guess": "crane", "word": "globe",
                                                             "marks": "00002", "kind": "game"}])
        self.assertEqual(ref, [{"id": "r", "input": "guess c r a n e word g l o b e", "output": "00002"}])
        wc = train_local.upload_rows("wordcheck", "hyphen", [{"id": "w", "letters": "words", "answer": "yes"}])
        self.assertEqual(wc[0]["input"], "w-o-r-d-s")
        with self.assertRaises(ValueError):
            train_local.upload_rows("referee", "pairs", [])

    def test_train_rows_fixed(self):
        a = train_local.pick_train_rows("wordcheck", 50)
        b = train_local.pick_train_rows("wordcheck", 50)
        self.assertEqual(a, b)
        self.assertEqual(len({r["id"] for r in a}), 50)

    def test_cli_refuses_wrong_format_before_loading(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            train_local.main(["--task", "referee", "--format", "pairs"])
        self.assertNotIn("torch", sys.modules)


class TestLoop(unittest.TestCase):
    def test_perfect_models_always_valid(self):
        for t in team.TEAMS:
            records = team.play_boards(BOARDS, perfect(), 8, t)
            s = team.judge(BOARDS, records, t, "split", WORLD.valid, GRADER)
            self.assertEqual(s["share"], 1.0, t)
            self.assertEqual(s["fell_back"], 0)

    def test_perfect_referee_picks_first_valid(self):
        player = Scripted(["whole", "probe", "close", "slope"])
        r = team.play_move(EX, {"player": player, "referee": perfect()}, k=4, team="player+referee")
        self.assertEqual(r["candidates"], ["whole", "probe", "close", "slope"])
        self.assertEqual((r["move"], r["chosen"], r["fallback"]), ("close", 2, False))
        self.assertEqual(r["checks"][0]["referee"], ["10000", "11002"])  # whole breaks guess 2
        self.assertEqual(r["checks"][1]["referee"], ["00001"])  # probe breaks guess 1: stop there
        self.assertEqual(r["checks"][2]["referee"], ["10000", "12002"])
        self.assertEqual(len(r["checks"]), 3)
        self.assertEqual(player.asked[0][2:], (0.0, None))  # the first candidate is greedy
        self.assertEqual([a[3] for a in player.asked[1:]], [1, 2, 3])

    def test_agreeing_referee_changes_nothing(self):
        ref = Agreeing()
        player = team.FakeBackend(WORLD, player_valid=0.3, seed=5)
        trace = team.Trace()
        records = []
        for b in BOARDS:
            ref.board = {g: m for g, m in b["history"]}
            trace.start(b["id"])
            r = team.play_move(b["history"], {"player": player, "referee": ref}, 8, "player+referee", trace=trace)
            r["id"], r["calls"] = b["id"], trace.move
            records.append(r)
            self.assertEqual(r["move"], r["raw"][0])
        s = team.judge(BOARDS, records, "player+referee", "split", WORLD.valid, GRADER)
        self.assertEqual(s["loop_changed_move"], 0)
        self.assertEqual(s["share"], s["first_candidate_valid"]["share"])

    def test_fallback_recorded(self):
        player = Scripted(["whole", "probe", "whole", "probe"])
        r = team.play_move(EX, {"player": player, "referee": perfect()}, k=2, team="player+referee")
        self.assertEqual((r["move"], r["chosen"], r["fallback"]), ("whole", None, True))
        boards = [{"id": "x1", "history": EX, "move": "globe", "source": "t", "depth": 2, "fit_valid": 8}]
        r["id"], r["calls"] = "x1", []
        s = team.judge(boards, [r], "player+referee", "split", WORLD.valid, GRADER)
        self.assertEqual((s["fell_back"], s["failures"]["no_valid_candidate"]), (1, 1))

        r = team.play_move(EX, {"player": Scripted(["close", "slope"]), "referee": Contrary()}, k=2,
                           team="player+referee")
        self.assertEqual((r["move"], r["fallback"]), ("close", True))  # fell back to the first, which is valid
        r = team.play_move(EX, {"player": Scripted(["whole", "close"]), "referee": Contrary()}, k=2,
                           team="player+referee")
        r["id"], r["calls"] = "x1", []
        s = team.judge(boards, [r], "player+referee", "split", WORLD.valid, GRADER)
        self.assertEqual(s["failures"]["rejected_every_valid"], 1)

    def test_trace_one_line_per_call(self):
        backend = team.FakeBackend(WORLD, player_valid=0.3, referee_acc=0.9, wordcheck_acc=0.9, seed=1)
        calls = []
        real = backend.calls

        def counting(task, fmt, text, temperature, seeds):
            calls.extend([task] * len(seeds))
            return real(task, fmt, text, temperature, seeds)

        backend.calls = counting
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "trace.jsonl")
            trace = team.Trace(path)
            records = team.play_boards(BOARDS, backend, 8, team.TEAMS[-1], trace=trace)
            trace.close()
            with open(path, encoding="utf-8") as f:
                lines = [json.loads(x) for x in f]
        self.assertEqual(len(lines), len(calls))
        self.assertEqual([x["task"] for x in lines], calls)
        self.assertEqual([x["call"] for x in lines], list(range(1, len(lines) + 1)))
        self.assertEqual(sum(len(r["calls"]) for r in records), len(lines))
        for x in lines:
            self.assertEqual(set(x) >= {"board", "candidate", "task", "format", "input", "output", "seconds",
                                        "tokens_in", "tokens_out", "cached"}, True)
            self.assertFalse(x["cached"])
            self.assertEqual(x["candidate"] is None, x["task"] == "player")

    def test_cache_keeps_checker_answers(self):
        backend = perfect()
        trace = team.Trace()
        cache = {}
        records = team.play_boards(BOARDS[:10] * 2, backend, 4, team.TEAMS[-1], trace=trace, cache=cache)
        lines = [x for r in records for x in r["calls"] if x["task"] != "player"]
        self.assertTrue(cache)
        self.assertTrue(all(task != "player" for task, _, _ in cache))
        self.assertEqual(sum(1 for x in lines if not x["cached"]), len(cache))  # each question sent once
        self.assertGreater(sum(1 for x in lines if x["cached"]), 0)

    def test_team_options(self):
        def tasks(team_name, cands):
            trace = team.Trace()
            trace.start("b")
            backends = {"player": Scripted(cands), "referee": perfect(), "wordcheck": perfect()}
            r = team.play_move(EX, backends, k=len(cands), team=team_name, trace=trace)
            return r, [x["task"] for x in trace.move]

        r, t = tasks("player", ["clobe", "close"])
        self.assertEqual((r["move"], t), ("clobe", ["player"]))  # alone: one greedy answer, no checks
        r, t = tasks("player+referee", ["clobe", "close"])
        self.assertEqual(r["move"], "clobe")  # not a word, but it fits: the referee passes it
        self.assertEqual(sorted(set(t)), ["player", "referee"])
        r, t = tasks("player+referee+wordcheck", ["clobe", "close"])
        self.assertEqual(r["move"], "close")
        self.assertEqual(sorted(set(t)), ["player", "referee", "wordcheck"])
        self.assertEqual(r["checks"][0]["wordcheck"], "no")
        self.assertEqual(r["checks"][0]["referee"], [])

    def test_bad_shapes_are_dropped(self):
        player = Scripted(["Crane", "glob", "close", "close"])
        r = team.play_move(EX, {"player": player, "referee": perfect()}, k=4, team="player+referee")
        self.assertEqual(r["candidates"], ["close"])
        self.assertEqual(r["move"], "close")

    def test_simulation(self):
        a = team.simulate(BOARDS, WORLD, team.TEAMS[-1], 8, 0.3, 0.98, 0.95, grader=GRADER)
        b = team.simulate(BOARDS, WORLD, team.TEAMS[-1], 8, 0.3, 0.98, 0.95, grader=GRADER)
        self.assertEqual(a, b)  # seeded
        alone = team.simulate(BOARDS, WORLD, "player", 8, 0.3, 1.0, 1.0, grader=GRADER)
        self.assertGreater(a["share"], alone["share"])
        self.assertEqual(alone["calls_per_move"], {"player": 1.0, "all": 1.0})

    def test_fake_player_never_proposes_held_words(self):
        fake = team.FakeBackend(WORLD, player_valid=0.3, seed=9)
        near_held = WORLD.near_held - WORLD.valid
        for b in BOARDS:
            for a in fake.ask("player", "split", game.render(b["history"], "split"), 8):
                self.assertNotIn(a, WORLD.held)
                self.assertNotIn(a, near_held)

    def test_done_sees_each_board_before_a_failure(self):
        class Failing(team.FakeBackend):
            def calls(self, task, fmt, text, temperature, seeds):
                if self.left <= 0:
                    raise RuntimeError("no answer")
                self.left -= 1
                return super().calls(task, fmt, text, temperature, seeds)

        b = Failing(WORLD, player_valid=1.0, referee_acc=1.0, wordcheck_acc=1.0, seed=3)
        b.left = 10 ** 9
        played = team.play_boards(BOARDS[:3], b, 1, "player")
        b.left = sum(len(r["calls"]) for r in played)  # enough for the first 3 boards only
        seen = []
        with self.assertRaises(RuntimeError):
            team.play_boards(BOARDS[:5], b, 1, "player", done=seen.append)
        self.assertEqual([r["id"] for r in seen], [x["id"] for x in BOARDS[:3]])

    def test_cli_fake_backend_writes_files(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            team.main(["--backend", "fake", "--limit", "15", "--out", d])
            with open(os.path.join(d, "summary.json"), encoding="utf-8") as f:
                summary = json.load(f)
            with open(os.path.join(d, "predictions.jsonl"), encoding="utf-8") as f:
                preds = f.read().splitlines()
            with open(os.path.join(d, "moves.jsonl"), encoding="utf-8") as f:
                moves = f.read().splitlines()
            with open(os.path.join(d, "trace.jsonl"), "rb") as f:
                raw = f.read()
        self.assertEqual(summary["boards"], 15)
        self.assertEqual((len(preds), len(moves)), (15, 15))
        self.assertNotIn(b"\r", raw)
        self.assertEqual(summary["score"]["rows"], 15)


class TestEndpoint(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.replies = {}  # model name -> list of contents, used in turn
        self.busy_once = {"five-referee"}
        self.drop_once = set()
        test = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                test.requests.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
                if body["model"] in test.drop_once:
                    test.drop_once.discard(body["model"])
                    self.close_connection = True  # hang up with no answer
                    return
                if body["model"] in test.busy_once:
                    test.busy_once.discard(body["model"])
                    self.send_response(429)
                    self.send_header("Retry-After", "0")
                    self.end_headers()
                    return
                content = test.replies[body["model"]].pop(0)
                data = json.dumps({"choices": [{"message": {"role": "assistant", "content": content}}],
                                   "usage": {"prompt_tokens": 7, "completion_tokens": 3}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        os.environ["FIVELETTER_TEST_KEY"] = "test-key"
        self.waits = []
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1/"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        os.environ.pop("FIVELETTER_TEST_KEY", None)

    def backend(self, **kw):
        names = {"player": "five-player", "referee": "five-referee", "wordcheck": "five-wordcheck"}
        return team.EndpointBackend(self.url, names, api_key_env="FIVELETTER_TEST_KEY", concurrency=1,
                                    sleep=self.waits.append, **kw)

    def test_requests(self):
        self.replies = {"five-player": ["crane", "crane", "slate", "crane", "close", "probe"],
                        "five-referee": ["10000"], "five-wordcheck": ["yes"]}
        b = self.backend()
        trace = team.Trace()
        b.trace = trace
        self.assertEqual(b.ask("player", "split", "lunar 10000", 3), ["crane", "slate", "close"])
        bodies = [r["body"] for r in self.requests]
        self.assertEqual(len(bodies), 5)
        self.assertEqual(bodies[0], {"model": "five-player", "max_tokens": 8, "temperature": 0.0,
                                     "messages": [{"role": "user", "content": "lunar 10000"}]})
        self.assertEqual([x.get("seed") for x in bodies], [None, 1, 2, 3, 4])  # seed 3 gave a repeat
        self.assertTrue(all(x["temperature"] == 1.0 for x in bodies[1:]))
        for r in self.requests:
            self.assertEqual(r["path"], "/v1/chat/completions")
            self.assertEqual(r["auth"], "Bearer test-key")
            self.assertNotIn("n", r["body"])
        self.assertEqual([x["tokens_in"] for x in trace.move], [7] * 5)

        self.requests.clear()
        self.assertEqual(b.ask("referee", "spaced", "guess c r a n e word g l o b e"), ["10000"])
        self.assertEqual(len(self.requests), 2)  # 429 first, then tried again
        self.assertEqual(self.waits, [0.0])
        self.assertEqual(self.requests[1]["body"]["max_tokens"], 8)
        self.assertEqual(b.ask("wordcheck", "spaced", "w o r d s"), ["yes"])
        self.assertEqual(self.requests[-1]["body"]["max_tokens"], 4)

    def test_tries_cap_and_rules(self):
        self.replies = {"five-player": ["crane"] * 10}
        b = self.backend(tries=2, send_rules=True)
        self.assertEqual(b.ask("player", "split", "lunar 10000", 3), ["crane"])
        self.assertEqual(len(self.requests), 6)  # 3 wanted x 2 tries
        messages = self.requests[0]["body"]["messages"]
        self.assertEqual(messages[0], {"role": "system", "content": game.INSTRUCTIONS["split"]})
        self.assertEqual(messages[1]["role"], "user")

    def test_no_answer_is_tried_again(self):
        self.replies = {"five-wordcheck": ["yes"]}
        self.drop_once = {"five-wordcheck"}
        b = self.backend()
        self.assertEqual(b.ask("wordcheck", "spaced", "w o r d s"), ["yes"])
        self.assertEqual(len(self.requests), 2)  # dropped first, then tried again
        self.assertEqual(self.waits, [1.0])

    def test_no_answer_gives_up_after_retries(self):
        self.drop_once = {"five-wordcheck"}
        b = self.backend(retries=0)
        with self.assertRaises(RuntimeError):
            b.ask("wordcheck", "spaced", "w o r d s")

    def test_missing_key(self):
        with self.assertRaises(SystemExit):
            team.EndpointBackend(self.url, {}, api_key_env="FIVELETTER_NO_SUCH_KEY")


if __name__ == "__main__":
    unittest.main()
