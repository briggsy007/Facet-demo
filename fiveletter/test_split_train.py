"""Tests for the split tasks in train_local.py: the reader and proposer shapes,
their token tables, the rows and rules they train on, and their scoring.

    python -I -m unittest discover -s fiveletter -p "test_split_train.py"

Everything runs on the CPU with the standard library; no model is loaded and
torch is never imported. The token tables are checked twice: on a tiny
made-up vocabulary, and on the real vocabulary of the base's tokenizer, read
as plain JSON from the Hugging Face cache (no tokenizer library). The second
check is skipped, with a message, when the tokenizer is not in the cache.
"""

import contextlib
import glob
import io
import json
import os
import re
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import game  # noqa: E402
import score  # noqa: E402
import solver  # noqa: E402
import train_local  # noqa: E402

DATA = os.path.join(HERE, "data")
WORDS = os.path.join(HERE, "words")

E1 = [["lunar", "10000"], ["olive", "12002"]]  # game.EXAMPLE, secret globe
E1_NOTES = "lunar olive | _ l _ _ e | has o | spot 1 not l o | out u n a r i v"
E1_REGEX = "lunar olive | ^[^ailnoruv]l[^ainruv][^ainruv]e$ has o"
E4 = [["eerie", "12000"], ["lever", "22220"]]  # secret level; only level fits

# Decoded token texts of a made-up vocabulary. Its ids are its positions.
V = ["glo", "be", " globe", " ", "globe", "Globe", "slope", " slope", "|", " |", "_", " _", "l", " l", "1",
     "<|im_end|>", "�", "abcdef"]


def by_text(table_row):
    return {V[t]: n for t, n in table_row.items()}


def setUpModule():
    global LEXICON, VALID, POOL
    LEXICON, VALID, POOL = train_local.word_lists()


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# Shapes on a made-up vocabulary.

class ProposerShapes(unittest.TestCase):
    def test_list_shape(self):
        shape = train_local.SHAPES["proposer-list"]
        self.assertTrue(shape.decoded)
        self.assertEqual(shape.max_chars, 47)  # 8 words and 7 spaces
        self.assertEqual(shape.max_tokens, 48)
        self.assertEqual(shape.max_tokens, game.PROPOSER_MAX_TOKENS)
        self.assertEqual(sorted(shape.accept), [5, 11, 17, 23, 29, 35, 41, 47])
        table = shape.table(V)
        self.assertEqual(by_text(table[0]), {"glo": 3, "be": 2, "globe": 5, "slope": 5, "l": 1})
        self.assertEqual(by_text(table[3]), {"be": 5, "l": 4})
        # After the fifth letter: a space, alone or leading a word, and nothing else.
        self.assertEqual(by_text(table[5]), {" globe": 11, " ": 6, " slope": 11, " l": 7})
        self.assertEqual(by_text(table[6]), {"glo": 9, "be": 8, "globe": 11, "slope": 11, "l": 7})
        self.assertEqual(by_text(table[46]), {"l": 47})
        self.assertEqual(table[47], {})
        self.assertEqual(shape.allowed(table, 47, 99), {99})
        self.assertEqual(shape.allowed(table, 11, 99), set(table[11]) | {99})
        self.assertNotIn(99, shape.allowed(table, 6, 99))
        ids = [V.index("glo"), V.index("be"), V.index(" slope"), V.index(" "), V.index("globe")]
        self.assertEqual(shape.state_after(table, ids), 17)
        self.assertIsNone(shape.state_after(table, [V.index("globe"), V.index("globe")]))

    def test_list_matches(self):
        shape = train_local.SHAPES["proposer-list"]
        self.assertTrue(shape.matches("globe"))
        self.assertTrue(shape.matches("globe slope"))
        self.assertTrue(shape.matches(" ".join(["globe"] * 8)))
        for bad in ("globe  slope", "globe slope ", " globe", " ".join(["globe"] * 9), "glob", "Globe",
                    "globe,slope", "", None):
            self.assertFalse(shape.matches(bad), bad)

    def test_one_word_shape(self):
        shape = train_local.SHAPES["proposer-one"]
        self.assertTrue(shape.decoded)
        self.assertEqual((shape.max_chars, shape.max_tokens), (5, 6))
        table = shape.table(V)
        self.assertEqual(by_text(table[0]), {"glo": 3, "be": 2, "globe": 5, "slope": 5, "l": 1})
        self.assertEqual(table[5], {})
        self.assertTrue(shape.matches("globe"))
        self.assertFalse(shape.matches("globe slope"))

    def test_word_list_builder(self):
        two = train_local.Shape.word_list("two", 2)
        self.assertEqual((len(two.states), two.max_chars, sorted(two.accept)), (12, 11, [5, 11]))
        self.assertTrue(two.matches("abcde fghij"))
        self.assertFalse(two.matches("abcde fghij klmno"))
        one = train_local.Shape.word_list("one", 1)
        self.assertEqual(one.states, train_local.SHAPES["player"].states)


class ReaderShape(unittest.TestCase):
    ALONE = ["1", "_", "abcdef", "be", "glo", "globe", "l", "slope", "|"]
    SPACED = [" ", " _", " globe", " l", " slope", " |"]

    def test_table(self):
        shape = train_local.SHAPES["reader"]
        self.assertIsInstance(shape, train_local.CharsetShape)
        self.assertTrue(shape.decoded)
        self.assertEqual(shape.max_tokens, 128)
        self.assertEqual(shape.max_chars, 256)
        table = shape.table(V)
        self.assertEqual(sorted(by_text(table[0])), sorted(self.ALONE))
        self.assertEqual(sorted(by_text(table[1])), sorted(self.ALONE + self.SPACED))
        # After a space, never another one: the notes never hold two in a row.
        self.assertEqual(sorted(by_text(table[2])), sorted(self.ALONE))
        self.assertEqual(table[1][V.index(" ")], 2)
        self.assertEqual(table[1][V.index(" globe")], 1)
        for s in range(3):
            for bad in ("Globe", "<|im_end|>", "�"):
                self.assertNotIn(V.index(bad), table[s])
        self.assertEqual(shape.accept, frozenset({1}))

    def test_matches(self):
        shape = train_local.SHAPES["reader"]
        self.assertTrue(shape.matches(E1_NOTES))
        self.assertTrue(shape.matches(E1_REGEX))
        self.assertTrue(shape.matches("x" * 256))
        for bad in ("x" * 257, " " + E1_NOTES, E1_NOTES + " ", "", None, "lunar  olive", "Lunar", "a,b", "a\nb"):
            self.assertFalse(shape.matches(bad), bad)

    def test_every_gold_note_matches(self):
        shape = train_local.SHAPES["reader"]
        for split in ("valid", "hidden"):
            for b in read_jsonl(os.path.join(DATA, f"{split}.boards.jsonl")):
                for wording in game.NOTE_WORDINGS:
                    for words in (True, False):
                        text = game.notes(b["history"], wording, words)
                        self.assertTrue(shape.matches(text), text)
        self.assertTrue(shape.matches(game.notes([])))


class OldShapes(unittest.TestCase):
    def test_unchanged(self):
        # max_tokens is what generate used before: max_chars + 1.
        for task, chars in (("player", 5), ("referee", 5), ("wordcheck", 3)):
            shape = train_local.SHAPES[task]
            self.assertFalse(shape.decoded, task)
            self.assertEqual(shape.max_chars, chars, task)
            self.assertEqual(shape.max_tokens, chars + 1, task)

    def test_shape_keys(self):
        for task in train_local.TASKS:
            for fmt in train_local.TASK_FORMATS[task]:
                self.assertEqual(train_local.shape_key(task, fmt), task)
        for fmt in game.READER_FORMATS:
            self.assertEqual(train_local.shape_key("reader", fmt), "reader")
        for fmt in game.PROPOSER_FORMATS:
            want = "proposer-list" if "-list-" in fmt else "proposer-one"
            self.assertEqual(train_local.shape_key("proposer", fmt), want, fmt)
        self.assertEqual(len([f for f in game.PROPOSER_FORMATS if "-list-" in f]), 8)
        for task, fmt in (("reader", "pairs"), ("reader", "notes-list-random"), ("proposer", "notes"),
                          ("proposer", "pairs-notes"), ("board", "pairs")):
            with self.assertRaises(ValueError):
                train_local.shape_key(task, fmt)
        self.assertEqual(set(train_local.SHAPES),
                         {"player", "referee", "wordcheck", "reader", "proposer-list", "proposer-one"})


class TokenTexts(unittest.TestCase):
    def test_built_once_from_the_tokenizer(self):
        class Tok:
            calls = 0

            def convert_tokens_to_string(self, pieces):
                Tok.calls += 1
                return pieces[0].replace("Ġ", " ")

        lm = train_local.LocalModel.__new__(train_local.LocalModel)  # no model: only the fields token_texts reads
        lm.tok, lm.pieces, lm._texts = Tok(), ["glo", "Ġglobe", "Ġ|", None], None
        self.assertEqual(lm.token_texts(), ["glo", " globe", " |", None])
        self.assertEqual(lm.token_texts(), ["glo", " globe", " |", None])
        self.assertEqual(Tok.calls, 3)


# The real vocabulary, read with the standard library.

def _bytes_to_unicode():
    """The byte-level vocabulary's map from a byte to the character that stands for it in a piece."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def tokenizer_json():
    """The base tokenizer's tokenizer.json in the Hugging Face cache, or None."""
    homes = [os.environ.get("HF_HUB_CACHE")]
    if os.environ.get("HF_HOME"):
        homes.append(os.path.join(os.environ["HF_HOME"], "hub"))
    homes.append(os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub"))
    folder = "models--" + train_local.REPO.replace("/", "--")
    for home in filter(None, homes):
        found = sorted(glob.glob(os.path.join(home, folder, "snapshots", "*", "tokenizer.json")))
        if found:
            return found[-1]
    return None


def real_vocabulary(path):
    """(pieces, decoded texts) by token id, as the tokenizer's convert_ids_to_tokens and
    convert_tokens_to_string give them for a byte-level BPE vocabulary."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    byte_of = {c: b for b, c in _bytes_to_unicode().items()}
    size = max(max(data["model"]["vocab"].values()), max(t["id"] for t in data["added_tokens"])) + 1
    pieces, texts = [None] * size, [None] * size
    for piece, i in data["model"]["vocab"].items():
        pieces[i] = piece
        texts[i] = bytes(byte_of[c] for c in piece).decode("utf-8", errors="replace")
    for t in data["added_tokens"]:
        pieces[t["id"]] = texts[t["id"]] = t["content"]
    return pieces, texts


class RealVocabulary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = tokenizer_json()
        if path is None:
            raise unittest.SkipTest(f"the tokenizer of {train_local.REPO} is not in the Hugging Face cache; "
                                    "load it once (train_local.py does) to run these checks")
        cls.pieces, cls.texts = real_vocabulary(path)
        cls.id_of = {}
        for i, t in enumerate(cls.texts):
            if t and t not in cls.id_of:
                cls.id_of[t] = i
        cls.tables = {k: train_local.SHAPES[k].table(cls.texts) for k in ("reader", "proposer-list")}

    def segment(self, key, text):
        """Walk text through the shape's table, longest allowed token first; the state reached or None."""
        table, state, at = self.tables[key], 0, 0
        while at < len(text):
            for end in range(min(len(text), at + 32), at, -1):
                t = self.id_of.get(text[at:end])
                if t is not None and t in table[state]:
                    state, at = table[state][t], end
                    break
            else:
                return None
        return state

    def test_decoded_texts(self):
        self.assertEqual(self.texts[self.pieces.index("Ġglobe")], " globe")
        self.assertEqual(self.texts[self.pieces.index("Ġ|")], " |")
        self.assertEqual(self.texts[self.id_of["<|im_end|>"]], "<|im_end|>")

    def test_the_list_needs_decoded_texts(self):
        shape = train_local.SHAPES["proposer-list"]
        raw = shape.table(self.pieces)
        self.assertEqual(raw[5], {})  # with raw pieces a space can never be written: one word at most
        table = self.tables["proposer-list"]
        globe = self.pieces.index("Ġglobe")
        self.assertEqual(table[5][globe], 11)
        self.assertGreater(len(table[5]), 1000)
        for s, nexts in enumerate(table):
            for t in nexts:
                text = self.texts[t]
                self.assertEqual(text.startswith(" "), s in shape.accept, (s, text))
                self.assertTrue(set(text) <= set(game.LETTERS + " "), text)
        for word in ("globe", "slope close elope", " ".join(["globe"] * 8)):
            self.assertIn(self.segment("proposer-list", word), shape.accept, word)

    def test_reader_table(self):
        table = self.tables["reader"]
        allowed = set(game.READER_CHARS)
        for s, nexts in enumerate(table):
            for t in nexts:
                text = self.texts[t]
                self.assertTrue(set(text) <= allowed, text)
                self.assertNotIn("  ", text)
                if s != 1:
                    self.assertFalse(text.startswith(" "), text)
        self.assertNotIn(self.id_of["  "], table[1])
        self.assertNotIn(self.id_of["<|im_end|>"], table[1])
        for b in read_jsonl(os.path.join(DATA, "valid.boards.jsonl"))[:300]:
            for wording in game.NOTE_WORDINGS:
                text = game.notes(b["history"], wording)
                self.assertEqual(self.segment("reader", text), 1, text)


# Rows and rules.

READER_ROW = {"id": "nv0001", "board": "v0001", "history": E1, "depth": 2, "fit_valid": 8, "fit_pool": 4,
              "source": "solver"}
FIRST_ROW = {"id": "pv0001", "board": "v0001", "kind": "first", "history": E1, "tried": [], "tried_kinds": [],
             "fix": None, "fix_kind": None, "fix_adds": 0, "random": ["globe", "slope", "close", "elope"],
             "az": ["close", "elope", "globe", "slope"], "solver": "slope", "targets": 4, "depth": 2,
             "fit_valid": 8, "fit_pool": 4}
REPAIR_ROW = dict(FIRST_ROW, id="pt00001", kind="repair", tried=["alone", "whole"], tried_kinds=["near", "near"],
                  fix="whole", fix_kind="near", fix_adds=1, random=["slope", "globe", "elope", "close"])


class RowsAndRules(unittest.TestCase):
    def test_rules(self):
        for fmt in game.READER_FORMATS:
            self.assertEqual(train_local.rules("reader", fmt), game.READER_INSTRUCTIONS[fmt])
        for fmt in game.PROPOSER_FORMATS:
            self.assertEqual(train_local.rules("proposer", fmt), game.PROPOSER_INSTRUCTIONS[fmt])

    def test_task_tables(self):
        self.assertEqual(train_local.TASKS, ("player", "referee", "wordcheck"))
        self.assertEqual(train_local.ALL_TASKS, ("player", "referee", "wordcheck", "reader", "proposer"))
        self.assertEqual(train_local.TASK_FORMATS["reader"], game.READER_FORMATS)
        self.assertEqual(train_local.TASK_FORMATS["proposer"], game.PROPOSER_FORMATS)
        self.assertEqual((train_local.DEFAULT_ROWS["reader"], train_local.DEFAULT_ROWS["proposer"]), (10000, 11000))
        self.assertEqual(train_local.FILES["reader"]["hidden"], "reader.hidden.jsonl")
        self.assertEqual(train_local.FILES["proposer"]["train"], "proposer.train.jsonl")
        # The old Models keep 8 rows a pass; the Reader's longer rows take 4 on a 4 GB card.
        self.assertEqual(train_local.DEFAULT_BATCH, {"player": 8, "referee": 8, "wordcheck": 8, "reader": 4,
                                                     "proposer": 8})
        for task in train_local.TASKS:
            for fmt in game.READER_FORMATS + game.PROPOSER_FORMATS:
                with self.assertRaises(ValueError):
                    train_local.check_task_format(task, fmt)

    def test_reader_rows(self):
        got = train_local.upload_rows("reader", "pairs-notes", [READER_ROW])
        self.assertEqual(got, [{"id": "nv0001", "input": "l1u0n0a0r0 o1l2i0v0e2", "output": E1_NOTES}])
        got = train_local.upload_rows("reader", "split-regex-bare", [READER_ROW])
        self.assertEqual(got, [{"id": "nv0001", "input": "lunar 10000 olive 12002",
                                "output": "^[^ailnoruv]l[^ainruv][^ainruv]e$ has o"}])
        with self.assertRaises(ValueError):
            train_local.upload_rows("reader", "notes-list-random", [READER_ROW])

    def test_proposer_rows(self):
        want = {"list-random": "globe slope close elope", "list-az": "close elope globe slope",
                "one-random": "globe", "one-solver": "slope"}
        for target, output in want.items():
            got = train_local.upload_rows("proposer", f"notes-{target}", [FIRST_ROW])
            self.assertEqual(got, [{"id": "pv0001", "input": E1_NOTES + " | tried -", "output": output}])
            self.assertTrue(train_local.SHAPES[train_local.shape_key("proposer", f"notes-{target}")].matches(output))
        got = train_local.upload_rows("proposer", "regex-list-random", [REPAIR_ROW])
        self.assertEqual(got, [{"id": "pt00001",
                                "input": E1_REGEX + " | fix whole w h o l e | tried alone whole",
                                "output": "slope globe elope close"}])
        got = train_local.upload_rows("proposer", "notes-bare-one-solver", [FIRST_ROW])
        self.assertEqual(got[0]["input"], "_ l _ _ e | has o | spot 1 not l o | out u n a r i v | tried -")
        with self.assertRaises(ValueError):
            train_local.upload_rows("proposer", "pairs-notes", [FIRST_ROW])

    def test_train_rows_fixed(self):
        with tempfile.TemporaryDirectory() as d:
            rows = [dict(FIRST_ROW, id=f"pt{i:05d}") for i in range(1, 61)]
            with open(os.path.join(d, "proposer.train.jsonl"), "w", encoding="utf-8", newline="\n") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
            a = train_local.pick_train_rows("proposer", 50, data_dir=d)
            b = train_local.pick_train_rows("proposer", 50, data_dir=d)
            self.assertEqual(a, b)
            self.assertEqual(len({r["id"] for r in a}), 50)
            self.assertNotEqual([r["id"] for r in a], [r["id"] for r in rows[:50]])
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                train_local.pick_train_rows("proposer", 61, data_dir=d)

    def test_cli_refuses_before_loading(self):
        for argv in (["--task", "reader", "--format", "pairs"],
                     ["--task", "proposer", "--format", "notes-list-randon"],
                     ["--task", "proposer", "--format", "pairs-notes"],
                     ["--task", "reader", "--format", "notes-list-random"],
                     ["--task", "player", "--format", "pairs-notes"],
                     ["--task", "reader", "--format", "pairs-notes", "--batch", "3"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                train_local.main(argv)
        self.assertNotIn("torch", sys.modules)


# Scoring, against cases counted by hand.

class ScoreReader(unittest.TestCase):
    # Board E1. The valid.txt words that fit it (8): bloke close cloze elope globe gloze slope zlote.
    OUTPUTS = [
        E1_NOTES,  # exact
        "lunar olive | _ l _ _ e | has - | spot 1 not l o | out u n a r i v",  # o dropped from has: too loose
        "lunar olive | _ l _ _ e | has o | spot 1 not l o | out u n a r i v g",  # g out: too strict
        "lunar olive | _ l _ _ e | has o | spot 1 not l | out u n a r i v",  # o can't be in spot 1 anyway
        "lunar olive | _ l _ _ e | has o | spot 1 not o l | out u n a r i v",  # letters out of board order
        E1_REGEX,  # the other wording
        "lunar olive",  # not notes
    ]

    def rows(self, n, history=E1, fit_valid=8):
        return [{"id": f"r{i}", "history": history, "depth": len(history), "fit_valid": fit_valid}
                for i in range(n)]

    def test_worked_example(self):
        s = train_local.score_reader(self.rows(7), self.OUTPUTS, "pairs-notes", LEXICON, POOL)
        self.assertEqual((s["task"], s["format"], s["rows"], s["right"], s["wrong"]),
                         ("reader", "pairs-notes", 7, 1, 6))
        self.assertEqual(s["share"], round(1 / 7, 4))
        self.assertEqual(s["wilson95"], score.wilson(1, 7))
        self.assertEqual(s["unreadable"], 1)
        self.assertEqual(s["same_words_not_exact"], 3)
        self.assertEqual(s["words_wrong"], 0)
        self.assertEqual(s["too_strict"], {"rows": 1, "share": round(1 / 7, 4), "wilson95": score.wilson(1, 7)})
        self.assertEqual(s["too_loose"], {"rows": 1, "share": round(1 / 7, 4), "wilson95": score.wilson(1, 7)})
        self.assertEqual(s["strict_pool"], {"rows": 1, "share": round(1 / 7, 4)})
        self.assertEqual(s["by_depth"], {"2": {"rows": 7, "right": 1, "share": round(1 / 7, 4), "too_strict": 1}})
        self.assertEqual(s["by_fit_valid"],
                         {"6-20": {"rows": 7, "right": 1, "share": round(1 / 7, 4), "too_strict": 1}})
        lengths = [len(o) for o in self.OUTPUTS]
        self.assertEqual(s["chars"], {"mean": round(sum(lengths) / 7, 1), "max": max(lengths)})

    def test_the_sets_behind_it(self):
        fit = set(LEXICON.fitting([("lunar", (1, 0, 0, 0, 0)), ("olive", (1, 2, 0, 0, 2))]))
        self.assertEqual(fit, set("bloke close cloze elope globe gloze slope zlote".split()))
        loose = set(game.fitting_by_notes(game.parse_notes(self.OUTPUTS[1]), LEXICON))
        self.assertEqual(sorted(loose - fit), ["blype", "clepe", "flyte", "glebe", "glede", "plebe", "slype"])
        self.assertEqual(fit - loose, set())
        strict = set(game.fitting_by_notes(game.parse_notes(self.OUTPUTS[2]), LEXICON))
        self.assertEqual(sorted(fit - strict), ["globe", "gloze"])
        self.assertEqual(sorted((fit - strict) & POOL), ["globe"])

    def test_one_row_both_strict_and_loose(self):
        # Spot 5 not e instead of fixed e: lets in words without e there, rules out every word with it.
        out = "lunar olive | _ l _ _ _ | has o e | spot 1 not l o | spot 5 not e | out u n a r i v"
        s = train_local.score_reader(self.rows(1), [out], "pairs-notes", LEXICON, POOL)
        self.assertEqual((s["too_strict"]["rows"], s["too_loose"]["rows"], s["unreadable"]), (1, 1, 0))

    def test_words(self):
        bare = "_ l _ _ e | has o | spot 1 not l o | out u n a r i v"
        # With words: missing words or other words are wrong; the bare text is not exact but lets the same words in.
        one_word = "lunar | _ l _ _ e | has o | spot 1 not l o | out u n a r i v"
        s = train_local.score_reader(self.rows(3), [bare, one_word, E1_NOTES], "pairs-notes", LEXICON, POOL)
        self.assertEqual((s["right"], s["words_wrong"], s["same_words_not_exact"]), (1, 2, 2))
        # Bare: words present at all are wrong.
        s = train_local.score_reader(self.rows(2), [bare, E1_NOTES], "split-notes-bare", LEXICON, POOL)
        self.assertEqual((s["right"], s["words_wrong"], s["same_words_not_exact"]), (1, 1, 1))
        # The empty board has no words in any form.
        s = train_local.score_reader(self.rows(2, [], 2309), ["_ _ _ _ _ | has - | out -", "^.....$"],
                                     "pairs-regex", LEXICON, POOL)
        self.assertEqual((s["right"], s["words_wrong"], s["same_words_not_exact"]), (1, 0, 1))
        self.assertEqual(s["by_depth"]["0"]["rows"], 2)
        self.assertEqual(list(s["by_fit_valid"]), ["over 100"])

    def test_missing_output_and_bad_lengths(self):
        s = train_local.score_reader(self.rows(2), [None, E1_NOTES], "pairs-notes", LEXICON, POOL)
        self.assertEqual((s["right"], s["unreadable"], s["chars"]["max"]), (1, 1, len(E1_NOTES)))
        with self.assertRaises(ValueError):
            train_local.score_reader(self.rows(2), [E1_NOTES], "pairs-notes", LEXICON, POOL)
        with self.assertRaises(ValueError):
            train_local.score_reader(self.rows(1), [E1_NOTES], "notes", LEXICON, POOL)


class ScoreProposer(unittest.TestCase):
    ROWS = [{"id": "p1", "history": E1, "tried": [], "fix": None, "depth": 2, "fit_valid": 8},
            {"id": "p2", "history": E4, "tried": [], "fix": None, "depth": 2, "fit_valid": 1}]

    def test_word_lists(self):
        # The hand count below leans on these.
        for w in ("whole", "globe", "lever"):
            self.assertIn(w, POOL)
        self.assertIn("cloze", VALID)
        self.assertNotIn("cloze", POOL)
        self.assertNotIn("clobe", VALID)
        self.assertEqual(len(LEXICON.fitting([("eerie", (1, 2, 0, 0, 0)), ("lever", (2, 2, 2, 2, 0))])), 1)

    def test_worked_example(self):
        # E1: whole (pool, real, breaks fixed l), globe (pool, real, fits), cloze (real, not pool, fits),
        # clobe (made up, obeys and fits). E4: lever (pool, real, obeys the three rules, r is out).
        s = train_local.score_proposer(self.ROWS, ["whole globe cloze clobe", "lever"], "notes-list-random",
                                       VALID, POOL)
        self.assertEqual((s["task"], s["format"], s["rows"], s["off_shape"]), ("proposer", "notes-list-random", 2, 0))

        def counts(block):
            return {k: (block[k]["count"], block[k]["share"]) for k in train_local.PROPOSER_WORD_FACTS}

        fw = s["first_word"]
        self.assertEqual((fw["rows"], fw["none"]), (2, 0))
        self.assertEqual(counts(fw), {"pool": (2, 1.0), "real": (2, 1.0), "nonword": (0, 0.0), "obeys": (1, 0.5),
                                         "fixed": (1, 0.5), "has": (2, 1.0), "bans": (2, 1.0), "fits": (0, 0.0),
                                         "valid": (0, 0.0)})
        aw = s["all_words"]
        self.assertEqual(aw["words"], 5)
        self.assertEqual(counts(aw), {"pool": (3, 0.6), "real": (4, 0.8), "nonword": (1, 0.2), "obeys": (4, 0.8),
                                         "fixed": (4, 0.8), "has": (5, 1.0), "bans": (5, 1.0), "fits": (3, 0.6),
                                         "valid": (2, 0.4)})
        self.assertEqual(aw["tried_hit"], {"count": 0, "share": 0.0})
        self.assertEqual(aw["keeps_fix"], {"count": 0, "words": 0, "share": None})
        self.assertEqual(s["obeys_by_tightness"], {"tight": {"words": 1, "share": 1.0},
                                                   "wide": {"words": 4, "share": 0.75}})
        self.assertEqual(s["recall"], {"rows": 2, "boards_with_valid": 1, "share": 0.5, "wilson95": score.wilson(1, 2)})
        self.assertEqual(s["recall_tight"], {"rows": 1, "boards_with_valid": 0, "share": 0.0,
                                             "wilson95": score.wilson(0, 1)})
        self.assertEqual(s["recall_by_depth"], {"2": {"rows": 2, "share": 0.5}})
        self.assertEqual(s["recall_by_fit_valid"], {"1": {"rows": 1, "share": 0.0}, "6-20": {"rows": 1, "share": 1.0}})
        self.assertEqual(s["first_word_valid"], {"rows": 2, "valid": 0, "share": 0.0, "wilson95": score.wilson(0, 2)})
        self.assertEqual(s["distinct_per_list"], 2.5)
        self.assertEqual(s["lists_with_repeats"], 0)

    def test_repair_tried_and_repeats(self):
        # Fix whole on E1: the repair pattern is _ l o _ e. globe and slope keep it; whole does not.
        rows = [dict(self.ROWS[0], tried=["alone", "whole"], fix="whole"), self.ROWS[0], self.ROWS[1]]
        outputs = ["globe whole slope", "globe Globe globe glob", ""]
        s = train_local.score_proposer(rows, outputs, "notes-list-az", VALID, POOL)
        self.assertEqual(s["off_shape"], 2)
        self.assertEqual(s["all_words"]["tried_hit"], {"count": 1, "share": 0.25})
        self.assertEqual(s["all_words"]["keeps_fix"], {"count": 2, "words": 3, "share": round(2 / 3, 4)})
        self.assertEqual(s["lists_with_repeats"], 1)
        self.assertEqual(s["first_word"]["none"], 1)
        self.assertEqual(s["first_word"]["valid"], {"count": 2, "share": round(2 / 3, 4)})
        self.assertEqual(s["first_word_valid"]["valid"], 2)
        self.assertEqual(s["distinct_per_list"], round(4 / 3, 4))
        self.assertEqual((s["recall"]["boards_with_valid"], s["recall_tight"]["rows"]), (2, 1))

    def test_one_word_shape_and_missing(self):
        s = train_local.score_proposer(self.ROWS, ["globe slope", None], "notes-one-random", VALID, POOL)
        self.assertEqual(s["off_shape"], 2)
        self.assertEqual(s["recall"]["boards_with_valid"], 1)  # the listed words count, the shape aside
        self.assertEqual(s["first_word"]["none"], 1)
        with self.assertRaises(ValueError):
            train_local.score_proposer(self.ROWS, ["globe"], "notes-one-random", VALID, POOL)
        with self.assertRaises(ValueError):
            train_local.score_proposer(self.ROWS, ["globe", "lever"], "notes", VALID, POOL)


class ScoreDispatch(unittest.TestCase):
    def test_score_outputs_and_headline(self):
        rows = [{"id": "r1", "history": E1, "depth": 2, "fit_valid": 8}]
        s = train_local.score_outputs("reader", "pairs-notes", rows, [E1_NOTES])
        self.assertEqual(s, train_local.score_reader(rows, [E1_NOTES], "pairs-notes", LEXICON, POOL))
        self.assertEqual(train_local.headline("reader", s),
                         f"exact: 1/1 = 1.0 (95% {score.wilson(1, 1)}); too strict 0, too loose 0")
        rows = ScoreProposer.ROWS
        s = train_local.score_outputs("proposer", "notes-list-random", rows, ["whole globe", "lever"])
        self.assertEqual(s, train_local.score_proposer(rows, ["whole globe", "lever"], "notes-list-random",
                                                       VALID, POOL))
        self.assertEqual(train_local.headline("proposer", s),
                         f"recall: 1/2 = 0.5 (95% {score.wilson(1, 2)}); first word valid 0/2 = 0.0")

    def test_word_lists_are_the_files(self):
        self.assertEqual(VALID, frozenset(solver.read_words(os.path.join(WORDS, "valid.txt"))))
        self.assertEqual(POOL, frozenset(solver.read_words(os.path.join(WORDS, "pool.txt"))))
        self.assertIs(train_local.word_lists()[0], LEXICON)


class CommittedRows(unittest.TestCase):
    """The row files split_rows.py writes: what a Model that wrote the gold output every time would score."""

    def test_train_rows_fixed(self):
        for task in train_local.SPLIT_TASKS:
            a = train_local.pick_train_rows(task, 50)
            self.assertEqual(a, train_local.pick_train_rows(task, 50))
            self.assertEqual(len({r["id"] for r in a}), 50)

    def test_gold_outputs_match_their_shapes(self):
        for task in train_local.SPLIT_TASKS:
            for which in ("valid", "hidden"):
                rows = train_local.read_rows(task, which)
                for fmt in train_local.TASK_FORMATS[task]:
                    shape = train_local.SHAPES[train_local.shape_key(task, fmt)]
                    for r in train_local.upload_rows(task, fmt, rows):
                        self.assertTrue(shape.matches(r["output"]), (fmt, r))
            rows = train_local.pick_train_rows(task, 2000)
            fmt = "pairs-notes" if task == "reader" else "notes-list-random"
            shape = train_local.SHAPES[train_local.shape_key(task, fmt)]
            for r in train_local.upload_rows(task, fmt, rows):
                self.assertTrue(shape.matches(r["output"]), (fmt, r))

    def test_gold_reader_scores_perfect(self):
        rows = train_local.read_rows("reader", "valid")
        for fmt in ("pairs-notes", "split-regex-bare"):
            gold = [r["output"] for r in train_local.upload_rows("reader", fmt, rows)]
            s = train_local.score_outputs("reader", fmt, rows, gold)
            self.assertEqual((s["right"], s["share"]), (len(rows), 1.0), fmt)
            self.assertEqual((s["unreadable"], s["words_wrong"], s["same_words_not_exact"]), (0, 0, 0))
            self.assertEqual((s["too_strict"]["rows"], s["too_loose"]["rows"]), (0, 0))

    def test_gold_proposer_scores_perfect(self):
        rows = train_local.read_rows("proposer", "valid")
        for fmt in ("notes-list-random", "notes-list-az", "notes-one-random", "notes-one-solver"):
            gold = [r["output"] for r in train_local.upload_rows("proposer", fmt, rows)]
            s = train_local.score_outputs("proposer", fmt, rows, gold)
            self.assertEqual((s["off_shape"], s["recall"]["share"], s["first_word_valid"]["share"]), (0, 1.0, 1.0), fmt)
            for k in ("pool", "real", "obeys", "fits", "valid"):
                self.assertEqual(s["all_words"][k]["share"], 1.0, (fmt, k))
            self.assertEqual(s["all_words"]["nonword"]["count"], 0)
            self.assertEqual(s["lists_with_repeats"], 0)


class Files(unittest.TestCase):
    def test_no_banned_names_and_lf(self):
        for name in ("train_local.py", "test_split_train.py"):
            with open(os.path.join(HERE, name), "rb") as f:
                data = f.read()
            self.assertNotIn(b"\r", data, name)
            text = data.decode("utf-8").lower()
            for bad in (w[::-1] for w in ("eldrow", "semit kroy wen", "edom drah")):
                self.assertNotIn(bad, text, name)
            self.assertIsNone(re.search(r"\bn" + "yt\\b", text), name)

    def test_no_torch(self):
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main()
