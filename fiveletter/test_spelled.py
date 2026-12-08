"""Tests for the spelled formats: the player or the Proposer writes each word
one letter per token, "g l o b e", a list as "g l o b e, s l o p e".

    python -I -m unittest discover -s fiveletter -p "test_spelled.py"

Everything runs on the CPU with the standard library; no model is loaded and
torch is never imported. The token tables are checked on a tiny made-up
vocabulary, and on the real vocabulary of the base's tokenizer, read as plain
JSON from the Hugging Face cache (skipped, with a message, when it is not
there).
"""

import contextlib
import io
import json
import os
import random
import re
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import export  # noqa: E402
import game  # noqa: E402
import score  # noqa: E402
import solver  # noqa: E402
import team  # noqa: E402
import test_split_team as split_team_tests  # noqa: E402  (the core-rule guard, reused)
import test_split_train as split_train_tests  # noqa: E402  (the real-vocabulary reader, reused)
import train_local  # noqa: E402

DATA = os.path.join(HERE, "data")
WORDS = os.path.join(HERE, "words")
EX = [list(p) for p in game.EXAMPLE]  # lunar 10000, olive 12002; secret globe
GOLD = game.notes(EX)
SOLO = "reader+proposer+referee"
FULL = "reader+proposer+referee+wordcheck"
ONE = re.compile(r"^[a-z]( [a-z]){4}$")
LIST = re.compile(r"^[a-z]( [a-z]){4}(, [a-z]( [a-z]){4}){0,7}$")
MALFORMED = ["g  l o b e", "G l o b e", "g l o b", "g l o b e,", "g l o b e, ", "g l o b e,s l o p e",
             "g l o b e , s l o p e", " g l o b e", "g l o b e ", "globe", "g-l-o-b-e", "", "g l o b e s"]


def setUpModule():
    global WORLD, BOARDS, GRADER, POOL
    WORLD = team.FakeWorld()
    BOARDS = team.read_boards("valid", 40)
    GRADER = score.load_grader()
    POOL = solver.read_words(os.path.join(WORDS, "pool.txt"))


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def drop(d, *keys):
    return {k: v for k, v in d.items() if k not in keys}


class Names(unittest.TestCase):
    def test_formats(self):
        self.assertEqual(game.SPELLED, "spelled")
        self.assertEqual(game.PLAYER_SPELLED_FORMATS, ("pairs-spelled", "split-spelled", "rows-spelled"))
        self.assertEqual(game.PROPOSER_SPELLED_FORMATS, tuple(f + "-spelled" for f in game.PROPOSER_FORMATS))
        for fmt in ("notes-one-random-spelled", "notes-list-random-spelled", "notes-bare-one-random-spelled",
                    "notes-bare-list-random-spelled"):
            self.assertIn(fmt, game.PROPOSER_SPELLED_FORMATS)
        # The old tables keep their names; the spelled ones sit beside them.
        self.assertEqual(len(game.PROPOSER_FORMATS), 16)
        self.assertEqual(game.FORMATS, ("pairs", "split", "rows"))

    def test_spelled_base(self):
        self.assertEqual(game.spelled_base("notes-list-random-spelled"), ("notes-list-random", True))
        self.assertEqual(game.spelled_base("pairs-spelled"), ("pairs", True))
        self.assertEqual(game.spelled_base("pairs"), ("pairs", False))
        self.assertEqual(game.spelled_base(None), (None, False))

    def test_proposer_parts(self):
        for fmt in game.PROPOSER_FORMATS:
            self.assertEqual(game.proposer_format_parts(fmt + "-spelled"), game.proposer_format_parts(fmt))
        for bad in ("notes-spelled", "pairs-notes-spelled", "notes-list-random-spelled-spelled", "spelled",
                    "-spelled", "notes-list-random-Spelled", "notes-list-randomspelled", "pairs-spelled"):
            with self.assertRaises(ValueError, msg=bad):
                game.proposer_format_parts(bad)


class SpelledText(unittest.TestCase):
    def test_round_trips_on_every_pool_word(self):
        rng = random.Random(11)
        words = list(POOL)
        rng.shuffle(words)
        at = 0
        while at < len(words):
            n = rng.randint(1, game.PROPOSER_LIST)
            group = words[at: at + n]
            at += n
            text = game.spell_words(group)
            self.assertRegex(text, LIST)
            if len(group) == 1:
                self.assertRegex(text, ONE)
            self.assertEqual(game.parse_spelled(text), group)
            self.assertEqual(game.unspell(text), " ".join(group))
            self.assertEqual(game.split_words(game.unspell(text)), list(dict.fromkeys(group)))

    def test_examples(self):
        self.assertEqual(game.spell_words(["globe"]), "g l o b e")
        self.assertEqual(game.spell_words(["globe", "slope", "close"]), "g l o b e, s l o p e, c l o s e")
        self.assertEqual(game.unspell("g l o b e, s l o p e"), "globe slope")
        for bad in ([], ["Globe"], ["glob"], ["globes"], ["glo e"]):
            with self.assertRaises(ValueError, msg=bad):
                game.spell_words(bad)

    def test_malformed_text_is_refused(self):
        for bad in MALFORMED + [None, 5, ", ".join(["g l o b e"] * 2) + ",, s l o p e"]:
            with self.assertRaises(ValueError, msg=bad):
                game.parse_spelled(bad)

    def test_unspell_keeps_only_whole_spelled_words(self):
        # Each piece between ", " that is one spelled word, without its spaces; the rest dropped.
        self.assertEqual(game.unspell("g l o b e, s l o p"), "globe")
        self.assertEqual(game.unspell("g  l o b e"), "")
        self.assertEqual(game.unspell("G l o b e, s l o p e"), "slope")
        self.assertEqual(game.unspell("g l o b e,"), "")
        self.assertEqual(game.unspell("g l o b e, "), "globe")
        self.assertEqual(game.unspell("globe"), "")
        self.assertEqual(game.unspell(""), "")
        self.assertIsNone(game.unspell(None))


class RulesText(unittest.TestCase):
    def test_keys(self):
        self.assertEqual(tuple(game.PLAYER_SPELLED_INSTRUCTIONS), game.PLAYER_SPELLED_FORMATS)
        self.assertEqual(tuple(game.PROPOSER_SPELLED_INSTRUCTIONS), game.PROPOSER_SPELLED_FORMATS)

    def test_player_text(self):
        for fmt, text in game.PLAYER_SPELLED_INSTRUCTIONS.items():
            plain = game.INSTRUCTIONS[game.spelled_base(fmt)[0]]
            old_tail = "fits every mark. Write the word only."
            self.assertTrue(plain.endswith(old_tail))
            self.assertEqual(text, plain[: -len(old_tail)] + "fits every mark, written with one space between "
                             "its letters: close is written c l o s e. Write the word only.", fmt)
        self.assertIn(game.spell_words(["close"]), game.PLAYER_SPELLED_INSTRUCTIONS["pairs-spelled"])
        self.assertTrue(game.fits("close", game.EXAMPLE))

    def test_proposer_text_differs_only_in_the_reply_and_the_examples(self):
        for fmt, text in game.PROPOSER_SPELLED_INSTRUCTIONS.items():
            base = game.spelled_base(fmt)[0]
            plain = game.PROPOSER_INSTRUCTIONS[base].split("\n")
            lines = text.split("\n")
            self.assertEqual(len(lines), len(plain), fmt)
            answer = game._EXAMPLE_ANSWER[game.proposer_format_parts(fmt)[2]]
            for a, b in zip(lines, plain):
                if b.startswith("Reply with"):
                    self.assertIn("with one space between its letters", a)
                    self.assertNotEqual(a, b)
                elif b.endswith(" gives " + answer):
                    self.assertEqual(a, b[: -len(answer)] + game.spell_words(answer.split(" ")))
                else:
                    self.assertEqual(a, b, fmt)
            self.assertLess(len(text), 1400, fmt)
            self.assertLessEqual(len(lines), 20, fmt)

    def test_notes_list_random_spelled_text(self):
        self.assertEqual(game.PROPOSER_SPELLED_INSTRUCTIONS["notes-list-random-spelled"], "\n".join([
            "Five-letter word game word finder. The input is notes about the secret word, then the words already "
            "tried.",
            "The notes are parts joined by \" | \": the guesses so far; the five spots, a known letter or _; has: "
            "letters the word also needs, once per copy; spot N not: letters that cannot be in spot N; only N x: "
            "the word has exactly N copies of x; out: letters not in the word. - means none.",
            "On a repair, fix comes next, with a rejected word written whole and spelled out: keep its letters "
            "that the notes still need, in the spots where it has them, and find words that fit with them there.",
            "Last comes tried and every word already rejected, or tried -. Never write a tried word.",
            "Reply with up to 8 different common English words of five lowercase letters that fit the notes and "
            "were not tried, each written with one space between its letters, a comma and a space between words.",
            "Examples:",
            "lunar olive | _ l _ _ e | has o | spot 1 not l o | out u n a r i v | tried - gives g l o b e, "
            "s l o p e, c l o s e, e l o p e",
            "lunar olive | _ l _ _ e | has o | spot 1 not l o | out u n a r i v | fix whole w h o l e | tried alone "
            "whole gives g l o b e, s l o p e, c l o s e, e l o p e",
            "Write the words only.",
        ]))
        self.assertEqual(game.PROPOSER_SPELLED_INSTRUCTIONS["notes-one-random-spelled"].split("\n")[4],
                         "Reply with one common English word of five lowercase letters that fits the notes and was "
                         "not tried, written with one space between its letters.")


# Upload rows.

class Export(unittest.TestCase):
    def test_board_rows(self):
        boards = score.read_boards(os.path.join(DATA, "valid.boards.jsonl"))
        for fmt in game.PLAYER_SPELLED_FORMATS:
            plain = export.export_rows(boards, game.spelled_base(fmt)[0])
            got = export.export_rows(boards, fmt)
            self.assertEqual(got, [dict(r, output=game.spell_words([r["output"]])) for r in plain])
            for r in got:
                self.assertRegex(r["output"], ONE)
        self.assertEqual(export.export_rows(boards, "pairs-spelled", limit=1)[0]["input"],
                         game.render(boards[0]["history"], "pairs"))

    def test_proposer_rows(self):
        prop = {s: read_jsonl(os.path.join(DATA, f"proposer.{s}.jsonl")) for s in ("valid", "hidden")}
        train = read_jsonl(os.path.join(DATA, "proposer.train.jsonl"))
        prop["kinds"] = [next(r for r in train if r["kind"] == k) for k in ("first", "tried", "repair")]
        for name, rows in prop.items():
            for fmt in game.PROPOSER_SPELLED_FORMATS:
                base = game.spelled_base(fmt)[0]
                plain = export.export_split_rows(rows, "proposer", base)
                got = export.export_split_rows(rows, "proposer", fmt)
                self.assertEqual([r["input"] for r in got], [r["input"] for r in plain], (name, fmt))
                for a, b in zip(got, plain):
                    self.assertEqual(list(a), ["id", "input", "output"])
                    self.assertEqual(game.parse_spelled(a["output"]), b["output"].split(" "))
                    self.assertRegex(a["output"], LIST if "-list-" in fmt else ONE)

    def test_instructions(self):
        for fmt in game.PLAYER_SPELLED_FORMATS:
            self.assertEqual(export.instructions("board", fmt), game.PLAYER_SPELLED_INSTRUCTIONS[fmt])
        for fmt in game.PROPOSER_SPELLED_FORMATS:
            self.assertEqual(export.instructions("proposer", fmt), game.PROPOSER_SPELLED_INSTRUCTIONS[fmt])
        self.assertEqual(export.task_formats("board"), game.FORMATS + game.PLAYER_SPELLED_FORMATS)
        self.assertEqual(export.task_formats("proposer"), game.PROPOSER_FORMATS + game.PROPOSER_SPELLED_FORMATS)
        self.assertEqual(export.task_formats("reader"), game.READER_FORMATS)

    def test_refusals(self):
        boards = score.read_boards(os.path.join(DATA, "valid.boards.jsonl"))[:2]
        rows = read_jsonl(os.path.join(DATA, "proposer.valid.jsonl"))[:2]
        reader = read_jsonl(os.path.join(DATA, "reader.valid.jsonl"))[:2]
        for fmt in ("notes-list-random-spelled", "spaced-spelled", "pairs-spelled-spelled", "pairs-notes-spelled"):
            with self.assertRaises(ValueError, msg=fmt):
                export.export_rows(boards, fmt)
        for task, fmt, data in (("reader", "pairs-notes-spelled", reader), ("proposer", "pairs-spelled", rows),
                                ("proposer", "notes-spelled", rows), ("referee", "notes-list-random-spelled", rows)):
            with self.assertRaises(ValueError, msg=(task, fmt)):
                export.export_split_rows(data, task, fmt)
        for task, fmt in (("referee", "spaced-spelled"), ("reader", "pairs-notes-spelled"),
                          ("board", "notes-list-random-spelled"), ("proposer", "pairs-spelled"),
                          ("wordcheck", "spaced-spelled")):
            with self.assertRaises(ValueError, msg=(task, fmt)):
                export.instructions(task, fmt)

    def test_main(self):
        quiet = contextlib.redirect_stdout(io.StringIO())
        loud = contextlib.redirect_stderr(io.StringIO())
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "rows.jsonl")
            src = os.path.join(DATA, "proposer.train.jsonl")
            fmt = "notes-list-random-spelled"
            self.assertEqual(export.main([src, "--task", "proposer", "--format", fmt, "--limit", "5", "--out", out]),
                             0)
            with open(out, "rb") as f:
                data = f.read()
            self.assertNotIn(b"\r", data)
            rows = [json.loads(x) for x in data.decode("utf-8").splitlines()]
            self.assertEqual(rows, export.export_split_rows(read_jsonl(src), "proposer", fmt, limit=5))
            src = os.path.join(DATA, "valid.boards.jsonl")
            self.assertEqual(export.main([src, "--format", "pairs-spelled", "--limit", "3", "--out", out]), 0)
            with open(out, "rb") as f:
                rows = [json.loads(x) for x in f.read().decode("utf-8").splitlines()]
            self.assertEqual(rows, export.export_rows(read_jsonl(src), "pairs-spelled", limit=3))
            for task, fmt in (("board", "rows-spelled"), ("proposer", "regex-bare-one-solver-spelled")):
                self.assertEqual(export.main(["--instructions", "--task", task, "--format", fmt, "--out", out]), 0)
                with open(out, "rb") as f:
                    self.assertEqual(f.read().decode("utf-8"), export.instructions(task, fmt) + "\n")
            for bad in (["--instructions", "--task", "referee", "--format", "pairs-spelled"],
                        ["--instructions", "--task", "reader", "--format", "notes-list-random-spelled"],
                        ["--instructions", "--task", "proposer", "--format", "pairs-spelled"],
                        ["--instructions", "--task", "board", "--format", "notes-one-random-spelled"],
                        ["--instructions", "--task", "proposer", "--format", "notes-spelled"]):
                with quiet, loud, self.assertRaises(SystemExit):
                    export.main(bad + ["--out", out])


# Shapes and token tables.

# Decoded token texts of a made-up vocabulary. Its ids are its positions.
V = ["g", " l", " o", " b", " e", ",", " s", "l", "o", "b", "e", "s", " ", ", ", "globe", " globe", "G", " G", "gl",
     " g", ",,", " ,", "<|im_end|>", "�", "  ", " lo", "l "]
BARE = {"g", "l", "o", "b", "e", "s"}
SPACED = {" l", " o", " b", " e", " s", " g"}


def by_text(row):
    return {V[t]: n for t, n in row.items()}


class Shapes(unittest.TestCase):
    def test_keys_and_sizes(self):
        self.assertEqual(set(train_local.SPELLED_SHAPES),
                         {"player-spelled", "proposer-list-spelled", "proposer-one-spelled"})
        self.assertEqual(train_local.ALL_SHAPES, {**train_local.SHAPES, **train_local.SPELLED_SHAPES})
        one = train_local.SPELLED_SHAPES["proposer-one-spelled"]
        many = train_local.SPELLED_SHAPES["proposer-list-spelled"]
        self.assertEqual(train_local.SPELLED_SHAPES["player-spelled"].states, one.states)
        self.assertEqual((one.max_chars, one.max_tokens, sorted(one.accept)), (9, 6, [9]))
        self.assertEqual((many.max_chars, many.max_tokens), (86, 48))  # 8 words of 9, 7 ", "; 40 letters, 7 commas
        self.assertEqual(many.max_tokens, game.PROPOSER_MAX_TOKENS)
        self.assertEqual(sorted(many.accept), [9 + 11 * k for k in range(8)])
        for shape in (one, many):
            self.assertTrue(shape.decoded)
            self.assertIsInstance(shape, train_local.SpelledShape)

    def test_matches(self):
        one = train_local.SPELLED_SHAPES["player-spelled"]
        many = train_local.SPELLED_SHAPES["proposer-list-spelled"]
        rng = random.Random(3)
        for _ in range(300):
            ws = rng.sample(POOL, rng.randint(1, 9))
            text = game.spell_words(ws)
            self.assertEqual(many.matches(text), bool(LIST.match(text)) and len(ws) <= 8, text)
            self.assertEqual(one.matches(text), bool(ONE.match(text)), text)
        for bad in MALFORMED + [None, ", ".join(["g l o b e"] * 9)]:
            self.assertFalse(many.matches(bad), bad)
            self.assertFalse(one.matches(bad), bad)
        self.assertTrue(many.matches(", ".join(["g l o b e"] * 8)))
        self.assertFalse(one.matches("g l o b e, s l o p e"))

    def test_table_on_a_tiny_vocabulary(self):
        many = train_local.SPELLED_SHAPES["proposer-list-spelled"]
        table = many.table(V)
        bare = {t: 1 for t in BARE}
        # The first letter is a bare letter token; every other letter carries a leading space.
        self.assertEqual(by_text(table[0]), bare)
        for s, n in ((1, 3), (3, 5), (5, 7), (7, 9)):
            self.assertEqual(by_text(table[s]), {t: n for t in SPACED}, s)
        self.assertEqual(by_text(table[9]), {",": 10})  # after a word: a comma, or the end
        self.assertEqual(by_text(table[10]), {t: 12 for t in SPACED})  # the next word's first letter, spaced
        self.assertEqual(table[86], {})
        self.assertEqual(many.allowed(table, 9, 99), {V.index(","), 99})
        self.assertEqual(many.allowed(table, 86, 99), {99})
        self.assertNotIn(99, many.allowed(table, 10, 99))
        never = {" ", ", ", "globe", " globe", "G", " G", "gl", ",,", " ,", "<|im_end|>", "�", "  ", " lo", "l "}
        for s, row in enumerate(table):
            self.assertFalse(set(by_text(row)) & never, s)
        ids = [V.index(t) for t in ("g", " l", " o", " b", " e", ",", " s", " l", " o", " b", " e")]
        self.assertEqual(many.state_after(table, ids), 20)
        self.assertIsNone(many.state_after(table, [V.index("g"), V.index("l")]))
        self.assertIsNone(many.state_after(table, [V.index("globe")]))
        one = train_local.SPELLED_SHAPES["proposer-one-spelled"]
        t1 = one.table(V)
        self.assertEqual(by_text(t1[0]), bare)
        self.assertEqual(t1[9], {})
        self.assertEqual(one.state_after(t1, ids[:5]), 9)

    def test_shape_keys(self):
        for fmt in game.PLAYER_SPELLED_FORMATS:
            self.assertEqual(train_local.shape_key("player", fmt), "player-spelled")
        for fmt in game.PROPOSER_SPELLED_FORMATS:
            want = "proposer-list-spelled" if "-list-" in fmt else "proposer-one-spelled"
            self.assertEqual(train_local.shape_key("proposer", fmt), want)
        for task, fmt in (("referee", "spaced-spelled"), ("reader", "pairs-notes-spelled"),
                          ("player", "notes-list-random-spelled"), ("proposer", "pairs-spelled"),
                          ("wordcheck", "spaced-spelled"), ("proposer", "notes-spelled")):
            with self.assertRaises(ValueError, msg=(task, fmt)):
                train_local.shape_key(task, fmt)


class RealVocabulary(unittest.TestCase):
    """The tables on the base's own vocabulary. The token ids below are what its tokenizer gives
    for "g l o b e, s l o p e" (checked with the tokenizer itself): one token per letter and comma."""

    WANT = [("g", 70), (" l", 324), (" o", 296), (" b", 292), (" e", 378), (",", 11),
            (" s", 274), (" l", 324), (" o", 296), (" p", 280), (" e", 378)]

    @classmethod
    def setUpClass(cls):
        path = split_train_tests.tokenizer_json()
        if path is None:
            raise unittest.SkipTest(f"the tokenizer of {train_local.REPO} is not in the Hugging Face cache; "
                                    "load it once (train_local.py does) to run these checks")
        cls.pieces, cls.texts = split_train_tests.real_vocabulary(path)
        cls.ids = {}
        for i, t in enumerate(cls.texts):
            if t is not None:
                cls.ids.setdefault(t, []).append(i)
        cls.tables = {k: train_local.SPELLED_SHAPES[k].table(cls.texts) for k in train_local.SPELLED_SHAPES}

    def test_every_unit_is_one_token(self):
        for c in game.LETTERS:
            self.assertEqual(len(self.ids[c]), 1, c)
            self.assertEqual(len(self.ids[" " + c]), 1, c)
        self.assertEqual(len(self.ids[","]), 1)
        self.assertEqual([(t, self.ids[t][0]) for t, _ in self.WANT], self.WANT)

    def test_only_the_spelled_shape_can_be_written(self):
        letters = set(game.LETTERS)
        spaced = {" " + c for c in game.LETTERS}
        for key, table in self.tables.items():
            shape = train_local.SPELLED_SHAPES[key]
            seen, todo = {0}, [0]
            while todo:  # the states a token-by-token walk can reach
                s = todo.pop()
                for n in table[s].values():
                    if n not in seen:
                        seen.add(n)
                        todo.append(n)
            for s in seen:
                texts = [self.texts[t] for t in table[s]]
                self.assertEqual(len(texts), len(set(texts)), (key, s))
                if s == 0:
                    self.assertEqual(set(texts), letters, (key, s))
                elif s in shape.accept:
                    self.assertEqual(set(texts), set() if s == shape.max_chars or key != "proposer-list-spelled"
                                     else {","}, (key, s))
                else:
                    self.assertEqual(set(texts), spaced, (key, s))
            # Reachable: the start, the state after each letter, and after each comma.
            words = len(shape.accept)
            self.assertEqual(len(seen), 1 + game.SIZE * words + words - 1, key)

    def test_the_tokenizer_split_walks_the_table(self):
        table = self.tables["proposer-list-spelled"]
        shape = train_local.SPELLED_SHAPES["proposer-list-spelled"]
        self.assertEqual(shape.state_after(table, [i for _, i in self.WANT]), 20)
        rng = random.Random(8)
        for n in range(1, 9):
            text = game.spell_words(rng.sample(POOL, n))
            units = re.findall(r" ?[a-z]|,", text)
            self.assertEqual("".join(units), text)
            ids = [self.ids[u][0] for u in units]
            self.assertEqual(len(ids), 5 * n + n - 1)
            self.assertIn(shape.state_after(table, ids), shape.accept, text)
            one = self.tables["proposer-one-spelled"]
            self.assertEqual(train_local.SPELLED_SHAPES["proposer-one-spelled"].state_after(one, ids[:5]), 9)


# Training rows, rules and scoring in train_local.

class TrainLocal(unittest.TestCase):
    def test_formats(self):
        self.assertEqual(train_local.task_formats("player"), game.FORMATS + game.PLAYER_SPELLED_FORMATS)
        self.assertEqual(train_local.task_formats("proposer"), game.PROPOSER_FORMATS + game.PROPOSER_SPELLED_FORMATS)
        for task in ("referee", "wordcheck", "reader"):
            self.assertEqual(train_local.task_formats(task), train_local.TASK_FORMATS[task])
        for task, fmt in (("player", "pairs-spelled"), ("proposer", "notes-one-random-spelled")):
            train_local.check_task_format(task, fmt)
        for task, fmt in (("referee", "spaced-spelled"), ("reader", "pairs-notes-spelled"),
                          ("player", "notes-list-random-spelled"), ("proposer", "pairs-spelled")):
            with self.assertRaises(ValueError):
                train_local.check_task_format(task, fmt)

    def test_rules_and_rows(self):
        self.assertEqual(train_local.rules("player", "pairs-spelled"), game.PLAYER_SPELLED_INSTRUCTIONS["pairs-spelled"])
        for fmt in game.PROPOSER_SPELLED_FORMATS:
            self.assertEqual(train_local.rules("proposer", fmt), game.PROPOSER_SPELLED_INSTRUCTIONS[fmt])
        row = split_train_tests.FIRST_ROW
        got = train_local.upload_rows("proposer", "notes-list-random-spelled", [row])
        self.assertEqual(got, [{"id": "pv0001", "input": split_train_tests.E1_NOTES + " | tried -",
                                "output": "g l o b e, s l o p e, c l o s e, e l o p e"}])
        got = train_local.upload_rows("proposer", "notes-bare-one-random-spelled", [row])
        self.assertEqual(got[0]["output"], "g l o b e")
        board = {"id": "x", "history": EX, "move": "slope"}
        self.assertEqual(train_local.upload_rows("player", "pairs-spelled", [board]),
                         [{"id": "x", "input": "l1u0n0a0r0 o1l2i0v0e2", "output": "s l o p e"}])

    def test_gold_outputs_match_their_shapes(self):
        rows = train_local.read_rows("proposer", "valid")
        for fmt in game.PROPOSER_SPELLED_FORMATS:
            shape = train_local.ALL_SHAPES[train_local.shape_key("proposer", fmt)]
            for r in train_local.upload_rows("proposer", fmt, rows):
                self.assertTrue(shape.matches(r["output"]), (fmt, r))
        for fmt in ("notes-list-random-spelled", "notes-one-random-spelled"):
            shape = train_local.ALL_SHAPES[train_local.shape_key("proposer", fmt)]
            for r in train_local.upload_rows("proposer", fmt, train_local.pick_train_rows("proposer", 2000)):
                self.assertTrue(shape.matches(r["output"]), (fmt, r))
        shape = train_local.ALL_SHAPES["player-spelled"]
        for r in train_local.upload_rows("player", "pairs-spelled", train_local.pick_train_rows("player", 2000)):
            self.assertTrue(shape.matches(r["output"]), r)

    def test_cli_refuses_before_loading(self):
        for argv in (["--task", "referee", "--format", "pairs-spelled"],
                     ["--task", "reader", "--format", "notes-list-random-spelled"],
                     ["--task", "player", "--format", "notes-one-random-spelled"],
                     ["--task", "proposer", "--format", "pairs-spelled"],
                     ["--task", "proposer", "--format", "notes-spelled"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                train_local.main(argv)
        self.assertNotIn("torch", sys.modules)


class Scoring(unittest.TestCase):
    """A spelled answer and the same words unspelled get the same scores."""

    def outputs(self, rows, target, seed):
        """Plain answers of every kind: right, wrong, made up, too many, empty and missing."""
        rng = random.Random(seed)
        plain = []
        for r in rows:
            x = rng.random()
            if x < 0.3:
                words = r["random"] if target.startswith("list") else [r["random"][0]]
            elif x < 0.85:
                words = rng.sample(POOL, rng.randint(1, 8))
                if rng.random() < 0.3:
                    words[0] = words[0][:4] + rng.choice("qxz")
            else:
                words = None if x < 0.9 else []
            plain.append(None if words is None else " ".join(words))
        spelled = [None if p is None else (game.spell_words(p.split(" ")) if p else "") for p in plain]
        return plain, spelled

    def test_proposer_scores_are_the_same(self):
        rows = train_local.read_rows("proposer", "valid")
        for base in ("notes-list-random", "notes-one-random", "notes-bare-list-random", "notes-bare-one-random",
                     "regex-list-az"):
            target = game.proposer_format_parts(base)[2]
            plain, spelled = self.outputs(rows, target, len(base))
            a = train_local.score_outputs("proposer", base, rows, plain)
            b = train_local.score_outputs("proposer", base + "-spelled", rows, spelled)
            self.assertEqual(b["format"], base + "-spelled")
            self.assertEqual(b["spelled"], {"format": base + "-spelled", "scored_as": base,
                                            "off_shape": a["off_shape"]})
            self.assertEqual(drop(a, "format"), drop(b, "format", "spelled"), base)
            self.assertGreater(a["off_shape"], 0)  # the lists that are too long for one word, the empty ones
            self.assertGreater(a["recall"]["boards_with_valid"], 0)
            # And the gold answers score perfect, spelled.
            gold = [r["output"] for r in train_local.upload_rows("proposer", base + "-spelled", rows)]
            s = train_local.score_outputs("proposer", base + "-spelled", rows, gold)
            self.assertEqual((s["off_shape"], s["recall"]["share"], s["first_word_valid"]["share"]), (0, 1.0, 1.0))

    def test_off_shape_spelled_answers(self):
        rows = split_train_tests.ScoreProposer.ROWS
        # The words of a malformed answer still count, as for a plain answer; the answer is off shape.
        s = train_local.score_outputs("proposer", "notes-list-random-spelled", rows,
                                      ["g l o b e, s l o p", "l e v e r,"])
        self.assertEqual(s["off_shape"], 2)
        self.assertEqual(s["all_words"]["words"], 1)  # globe; "l e v e r," is no spelled word
        self.assertEqual(s["recall"]["boards_with_valid"], 1)
        s = train_local.score_outputs("proposer", "notes-list-random-spelled", rows, ["globe slope", "lever"])
        self.assertEqual((s["off_shape"], s["all_words"]["words"]), (2, 0))  # plain words are not spelled ones

    def test_player_scores_are_the_same(self):
        boards = train_local.read_rows("player", "valid")
        rng = random.Random(4)
        plain = []
        for b in boards:
            x = rng.random()
            plain.append(b["move"] if x < 0.4 else rng.choice(POOL) if x < 0.8 else "clobe" if x < 0.9
                         else None if x < 0.95 else "Crane")
        spelled = [None if p is None else game.spell_words([p.lower()]).replace("c", "C", 1) if p == "Crane"
                   else game.spell_words([p]) for p in plain]
        a = train_local.score_outputs("player", "pairs", boards, plain)
        b = train_local.score_outputs("player", "pairs-spelled", boards, spelled)
        self.assertEqual(b.pop("spelled")["off_shape"], sum(1 for p in plain if p is None or p == "Crane"))
        self.assertEqual(a, b)
        self.assertGreater(sum(a["failures"].values()), 0)
        self.assertGreater(a["valid"], 0)
        self.assertEqual(train_local.headline("player", a), train_local.headline("player", b))

    def test_score_py_reads_spelled_moves(self):
        # score.py with --format pairs-spelled gives the plain scores and train_local's own score.json.
        boards = train_local.read_rows("player", "valid")
        rng = random.Random(5)
        plain = [b["move"] if rng.random() < 0.5 else rng.choice(POOL) for b in boards]
        plain[0], plain[1] = None, "Crane"
        spelled = [None if p is None else "C r a n e" if p == "Crane" else game.spell_words([p]) for p in plain]
        grader = score.load_grader()

        def lines(outputs):
            return [json.dumps({"id": b["id"], "output": o}) + "\n" for b, o in zip(boards, outputs)]
        for base in game.FORMATS:
            a = score.score(boards, lines(plain), base, grader, wrong=5)
            b = score.score(boards, lines(spelled), base + "-spelled", grader, wrong=5)
            self.assertEqual(b.pop("spelled"), {"format": base + "-spelled", "scored_as": base, "off_shape": 2})
            # The failing rows show what the model wrote; everything else is the plain score.
            self.assertEqual([w["output"] for w in b["wrong"]],
                             [spelled[plain.index(w["output"])] if w["output"] is not None else None
                              for w in a["wrong"]])
            for w in a["wrong"] + b["wrong"]:
                w.pop("output")
            self.assertEqual(a, b, base)
            self.assertGreater(a["valid"], 0)
            self.assertGreater(a["matches_solver"], 0)
        self.assertEqual(score.score(boards, lines(spelled), "pairs-spelled", grader),
                         train_local.score_outputs("player", "pairs-spelled", boards, spelled))
        with self.assertRaises(ValueError):
            score.score(boards, lines(spelled), "notes-one-random-spelled", grader)
        # The command line takes the spelled names and refuses the Proposer's.
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "predictions.jsonl")
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.writelines(lines(spelled))
            out = io.BytesIO()
            fake = io.TextIOWrapper(out, encoding="utf-8")
            with contextlib.redirect_stdout(fake):
                self.assertEqual(score.main([os.path.join(DATA, "valid.boards.jsonl"), path,
                                             "--format", "pairs-spelled"]), 0)
            fake.flush()
            printed = json.loads(out.getvalue().decode("utf-8"))
            self.assertEqual(printed, train_local.score_outputs("player", "pairs-spelled", boards, spelled))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                score.main([os.path.join(DATA, "valid.boards.jsonl"), path,
                            "--format", "notes-one-random-spelled"])

    def test_predictions_file(self):
        # A predictions file of spelled answers, read back, scores like the same words unspelled.
        rows = train_local.read_rows("proposer", "valid")
        plain, spelled = self.outputs(rows, "list-random", 9)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "predictions.jsonl")
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.writelines(json.dumps({"id": r["id"], "output": o}) + "\n" for r, o in zip(rows, spelled))
            back = [x["output"] for x in read_jsonl(path)]
        a = train_local.score_outputs("proposer", "notes-list-random", rows, plain)
        b = train_local.score_outputs("proposer", "notes-list-random-spelled", rows, back)
        self.assertEqual(drop(a, "format"), drop(b, "format", "spelled"))


# The loop.

class Scripted(team.Backend):
    def __init__(self, answers):
        super().__init__()
        self.answers = list(answers)
        self.asked = []

    def calls(self, task, fmt, text, temperature, seeds):
        out = []
        for seed in seeds:
            a = self.answers.pop(0) if self.answers else ""
            self.asked.append((task, fmt, text, temperature, seed))
            self.record(task, fmt, text, a, seconds=0.0, tokens_in=10, tokens_out=2)
            out.append(a)
        return out


class Fixed(team.Backend):
    def __init__(self, answer):
        super().__init__()
        self.answer = answer

    def calls(self, task, fmt, text, temperature, seeds):
        for _ in seeds:
            self.record(task, fmt, text, self.answer, seconds=0.0)
        return [self.answer] * len(seeds)


def perfect(**kw):
    return team.FakeBackend(WORLD, referee_acc=1.0, wordcheck_acc=1.0, seed=3, **kw)


class PlayerLoop(unittest.TestCase):
    def test_scripted(self):
        player = Scripted(["w h o l e", "p r o b e", "c l o s e", "s l o p e"])
        r = team.play_move(EX, {"player": player, "referee": perfect()}, k=4, team="player+referee",
                           formats={"player": "pairs-spelled"})
        self.assertEqual(r["candidates"], ["whole", "probe", "close", "slope"])
        self.assertEqual((r["move"], r["chosen"], r["fallback"]), ("close", 2, False))
        self.assertEqual(r["raw"], ["whole", "probe", "close", "slope"])
        self.assertEqual(r["spelled"], ["w h o l e", "p r o b e", "c l o s e", "s l o p e"])
        self.assertEqual(player.asked[0][1:3], ("pairs-spelled", "l1u0n0a0r0 o1l2i0v0e2"))
        r = team.play_move(EX, {"player": Scripted(["C r a n e", "g l o b", "c l o s e", "close"]),
                                "referee": perfect()}, k=4, team="player+referee", formats={"player": "pairs-spelled"})
        self.assertEqual((r["candidates"], r["move"]), (["close"], "close"))
        r = team.play_move(EX, {"player": Scripted(["C r a n e"])}, k=4, team="player",
                           formats={"player": "rows-spelled"})
        self.assertEqual((r["move"], r["spelled"]), ("", ["C r a n e"]))

    def test_fake_moves_match_plain(self):
        for name in team.TEAMS:
            got = {}
            for fmt in ("split", "split-spelled"):
                fake = team.FakeBackend(WORLD, player_valid=0.3, referee_acc=0.95, wordcheck_acc=0.9, seed=5)
                got[fmt] = team.play_boards(BOARDS, fake, 8, name, {"player": fmt}, cache={})
            for a, b in zip(got["split"], got["split-spelled"]):
                self.assertEqual((a["move"], a["candidates"], a["checks"], a["raw"]),
                                 (b["move"], b["candidates"], b["checks"], b["raw"]), name)
                self.assertEqual(b["spelled"], [game.spell_words([w]) for w in a["raw"]])
                self.assertNotIn("spelled", a)
                for line in b["calls"]:
                    if line["task"] == "player":
                        self.assertRegex(line["output"], ONE)
            sa = team.judge(BOARDS, got["split"], name, "split", WORLD.valid, GRADER)
            sb = team.judge(BOARDS, got["split-spelled"], name, "split", WORLD.valid, GRADER)
            self.assertEqual(sa, sb)

    def test_simulation(self):
        a = team.simulate(BOARDS, WORLD, team.TEAMS[-1], 8, 0.3, 0.98, 0.95, grader=GRADER)
        b = team.simulate(BOARDS, WORLD, team.TEAMS[-1], 8, 0.3, 0.98, 0.95, grader=GRADER,
                          player_format="pairs-spelled")
        self.assertEqual(a, b)


class SplitLoop(unittest.TestCase):
    def play(self, answers, fmt="notes-list-random-spelled", team_name=SOLO, **kw):
        proposer = Scripted(answers)
        backends = {"reader": Fixed(GOLD), "proposer": proposer, "referee": perfect(), "wordcheck": perfect()}
        trace = team.Trace()
        trace.start("x1")
        r = team.play_split_move(EX, backends, team_name, {"proposer": fmt}, trace=trace, **kw)
        return r, proposer

    def test_retry_example(self):
        r, p = self.play(["w h o l e, p r o b e, a l o n e", "s l o p e, g l o b e"])
        self.assertEqual((r["move"], r["chosen"], r["fallback"], r["proposer_calls_used"]), ("slope", 3, False, 2))
        self.assertEqual([c["word"] for c in r["checks"]], ["whole", "probe", "alone", "slope"])
        self.assertEqual([c["words"] for c in r["proposer_calls"]], [["whole", "probe", "alone"], ["slope", "globe"]])
        self.assertEqual(r["proposer_calls"][1]["raw"], "s l o p e, g l o b e")
        # The Proposer reads the same input as in the plain format: its tried words are plain.
        self.assertEqual([a[2] for a in p.asked], [GOLD + " | tried -", GOLD + " | tried whole probe alone"])
        plain, _ = self.play(["whole probe alone", "slope globe"], fmt="notes-list-random")
        self.assertEqual(drop(plain, "proposer_calls"), drop(r, "proposer_calls"))

    def test_repair_and_one_word(self):
        r, p = self.play(["w h o l e", "p r o b e", "g l o b e"], fmt="notes-one-random-spelled")
        self.assertEqual((r["move"], r["proposer_calls_used"]), ("globe", 3))
        self.assertEqual(p.asked[2][2], GOLD + " | fix whole w h o l e | tried whole probe")

    def test_malformed_answers(self):
        r, _ = self.play(["g l o b, s l o p e"])
        self.assertEqual((r["move"], r["proposer_calls"][0]["words"]), ("slope", ["slope"]))
        r, _ = self.play(["G L O B E"] + [""] * 5)
        self.assertEqual((r["move"], r["fallback"]), ("G L O B E", True))  # no word: the first raw answer

    def test_fake_moves_match_plain(self):
        for name in team.SPLIT_TEAMS:
            for base in ("notes-list-random", "notes-one-random", "notes-bare-list-random"):
                reader = "pairs-notes-bare" if "-bare-" in base else "pairs-notes"
                got = {}
                for fmt in (base, base + "-spelled"):
                    fake = team.FakeBackend(WORLD, seed=6, reader_acc=0.9, referee_acc=0.95, wordcheck_acc=0.9,
                                            proposer_q_wide=0.4, proposer_q_tight=0.3)
                    got[fmt] = team.play_split_boards(BOARDS, fake, name, {"reader": reader, "proposer": fmt},
                                                      cache={})
                for a, b in zip(got[base], got[base + "-spelled"]):
                    self.assertEqual((a["move"], a["checks"], a["notes"]), (b["move"], b["checks"], b["notes"]))
                    for ca, cb in zip(a["proposer_calls"], b["proposer_calls"]):
                        self.assertEqual(drop(ca, "raw"), drop(cb, "raw"))
                        self.assertEqual(cb["raw"], game.spell_words(ca["raw"].split(" ")) if ca["raw"] else "")
                        if cb["raw"]:
                            self.assertRegex(cb["raw"], LIST if "-list-" in base else ONE)

    def test_simulation(self):
        for name in team.SPLIT_TEAMS:
            for gold in (False, True):
                a = team.simulate_split(BOARDS, WORLD, name, {"proposer": "notes-list-az"}, grader=GRADER,
                                        gold_notes=gold)
                b = team.simulate_split(BOARDS, WORLD, name, {"proposer": "notes-list-az-spelled"}, grader=GRADER,
                                        gold_notes=gold)
                self.assertEqual(a, b)


class CoreRule(unittest.TestCase):
    """The core-rule replay of test_split_team.py, with the Proposer writing spelled answers."""

    FORBIDDEN = split_team_tests.TestCoreRule.FORBIDDEN
    WORD_FILES = split_team_tests.TestCoreRule.WORD_FILES
    forbidden = split_team_tests.TestCoreRule.forbidden

    def test_replay_with_rules_forbidden(self):
        formats = {"proposer": "notes-list-random-spelled"}
        for name in team.SPLIT_TEAMS:
            fake = team.FakeBackend(WORLD, seed=7, reader_acc=0.8, referee_acc=0.97, wordcheck_acc=0.9,
                                    proposer_q_wide=0.3, proposer_q_tight=0.2, proposer_nonword_wide=0.2,
                                    proposer_nonword_tight=0.2)
            book = {}
            real = fake.calls

            def calls(task, fmt, text, temperature, seeds, real=real, book=book):
                out = real(task, fmt, text, temperature, seeds)
                for s, a in zip(seeds, out):
                    book[(task, fmt, text, temperature, s)] = a
                return out

            fake.calls = calls
            records = team.play_split_boards(BOARDS, fake, name, formats, cache={})

            class Replay(team.Backend):
                def calls(self, task, fmt, text, temperature, seeds):
                    out = [book[(task, fmt, text, temperature, s)] for s in seeds]
                    for a in out:
                        self.record(task, fmt, text, a, seconds=0.0)
                    return out

            with self.forbidden():
                again = team.play_split_boards(BOARDS, Replay(), name, formats, cache={})
            self.assertEqual([r["move"] for r in again], [r["move"] for r in records])
            self.assertEqual([r["checks"] for r in again], [r["checks"] for r in records])
            self.assertEqual({c["kind"] for r in records for c in r["proposer_calls"]}, {"first", "retry", "repair"})
            spelled = [c["raw"] for r in records for c in r["proposer_calls"]]
            self.assertTrue(spelled and all(LIST.match(x) for x in spelled if x))

    def test_unspell_needs_no_rule(self):
        # unspell is a fixed text step: it runs with every rule and word list made to fail.
        with self.forbidden():
            self.assertEqual(game.unspell("g l o b e, s l o p e"), "globe slope")
            self.assertEqual(game.spelled_base("notes-list-random-spelled"), ("notes-list-random", True))


class Cli(unittest.TestCase):
    def run_main(self, args):
        out = io.TextIOWrapper(io.BytesIO(), encoding="utf-8", newline="\n")
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = team.main(args)
        out.flush()
        return code, out.buffer.getvalue().decode("utf-8")

    def test_simulate_split(self):
        args = ["--simulate", "--team", SOLO, "--limit", "10", "--proposer-format"]
        self.assertEqual(self.run_main(args + ["notes-one-random-spelled"]), self.run_main(args + ["notes-one-random"]))

    def test_simulate_player(self):
        args = ["--simulate", "--team", "player+referee", "--limit", "10", "--player-format"]
        self.assertEqual(self.run_main(args + ["pairs-spelled"]), self.run_main(args + ["pairs"]))

    def test_fake_backend_writes_files(self):
        got = {}
        for fmt in ("pairs", "pairs-spelled"):
            with tempfile.TemporaryDirectory() as d:
                code, _ = self.run_main(["--backend", "fake", "--limit", "15", "--player-format", fmt, "--out", d])
                self.assertEqual(code, 0)
                with open(os.path.join(d, "summary.json"), encoding="utf-8") as f:
                    got[fmt] = json.load(f)
                with open(os.path.join(d, "predictions.jsonl"), encoding="utf-8") as f:
                    got[fmt + " predictions"] = f.read()
        self.assertEqual(drop(got["pairs"], "run"), drop(got["pairs-spelled"], "run"))
        self.assertEqual(got["pairs predictions"], got["pairs-spelled predictions"])
        self.assertEqual(got["pairs-spelled"]["run"]["formats"]["player"], "pairs-spelled")
        self.assertEqual(got["pairs-spelled"]["score"]["format"], "pairs")
        with tempfile.TemporaryDirectory() as d:
            code, _ = self.run_main(["--backend", "fake", "--team", SOLO, "--limit", "5", "--proposer-format",
                                     "notes-list-random-spelled", "--out", d])
            self.assertEqual(code, 0)
            with open(os.path.join(d, "trace.jsonl"), encoding="utf-8") as f:
                lines = [json.loads(x) for x in f]
        self.assertTrue(all(LIST.match(x["output"]) for x in lines if x["task"] == "proposer" and x["output"]))

    def test_refusals(self):
        for args in (["--simulate", "--team", SOLO, "--proposer-format", "notes-spelled"],
                     ["--simulate", "--team", SOLO, "--proposer-format", "pairs-spelled"],
                     ["--simulate", "--team", "player", "--player-format", "notes-list-random-spelled"],
                     ["--simulate", "--team", SOLO, "--reader-format", "pairs-notes-spelled"],
                     ["--simulate", "--team", "player", "--referee-format", "spaced-spelled"]):
            with self.assertRaises(SystemExit, msg=args):
                self.run_main(args)
        self.assertNotIn("torch", sys.modules)

    def test_endpoint_bodies(self):
        os.environ["FIVELETTER_TEST_KEY"] = "test-key"
        try:
            names = {"player": "five-player", "proposer": "five-proposer"}
            b = team.EndpointBackend("http://127.0.0.1:9/v1", names, api_key_env="FIVELETTER_TEST_KEY",
                                     send_rules=True)
            self.assertEqual(b.body("proposer", "notes-list-random", "x", 0.0, None)["max_tokens"], 48)
            self.assertEqual(b.body("player", "pairs", "x", 0.0, None)["max_tokens"], 8)
            body = b.body("proposer", "notes-list-random-spelled", "x", 0.0, None)
            self.assertEqual(body["max_tokens"], 96)
            self.assertEqual(body["messages"][0]["content"],
                             game.PROPOSER_SPELLED_INSTRUCTIONS["notes-list-random-spelled"])
            body = b.body("player", "pairs-spelled", "x", 0.0, None)
            self.assertEqual(body["max_tokens"], 12)
            self.assertEqual(body["messages"][0]["content"], game.PLAYER_SPELLED_INSTRUCTIONS["pairs-spelled"])
        finally:
            os.environ.pop("FIVELETTER_TEST_KEY", None)


class Files(unittest.TestCase):
    def test_no_banned_names_and_lf(self):
        texts = {}
        for name in ("game.py", "export.py", "train_local.py", "team.py", "test_spelled.py", "README.md"):
            with open(os.path.join(HERE, name), "rb") as f:
                texts[name] = f.read()
        texts.update({k: v.encode("utf-8") for k, v in game.PLAYER_SPELLED_INSTRUCTIONS.items()})
        texts.update({k: v.encode("utf-8") for k, v in game.PROPOSER_SPELLED_INSTRUCTIONS.items()})
        for name, data in texts.items():
            self.assertNotIn(b"\r", data, name)
            text = data.decode("utf-8").lower()
            for bad in (w[::-1] for w in ("eldrow", "semit kroy wen", "edom drah")):
                self.assertNotIn(bad, text, name)
            self.assertIsNone(re.search(r"\bn" + "yt\\b", text), name)
            self.assertNotIn("c:" + "\\users", text, name)

    def test_no_torch(self):
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main()
