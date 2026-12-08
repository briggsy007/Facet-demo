"""Tests for the team's inputs in game.py, the referee and word-check files in
data/ (built by team_rows.py), and their export.

    python -I -m unittest discover -s fiveletter -p "test_team_rows.py"

These read the files as committed. They do not rebuild them; for that, run
python -I fiveletter/team_rows.py --check.
"""

import contextlib
import hashlib
import io
import json
import os
import random
import re
import sys
import tempfile
import unittest
import unittest.mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import export  # noqa: E402
import game  # noqa: E402
import solver  # noqa: E402
import team_rows  # noqa: E402

DATA = os.path.join(HERE, "data")
WORDS = os.path.join(HERE, "words")
SPLITS = ("hidden", "valid", "train")
REFEREE = {"hidden": (500, r"rh\d{3}"), "valid": (1000, r"rv\d{4}"), "train": (20000, r"rt\d{5}")}
WORDCHECK = {"hidden": (500, r"wh\d{3}"), "valid": (1000, r"wv\d{4}"), "train": (12000, r"wt\d{5}")}
REFEREE_FIELDS = ["id", "guess", "word", "marks", "kind"]
WORDCHECK_FIELDS = ["id", "letters", "answer", "kind"]
NO_KINDS = {"one_change", "two_changes", "shuffle"}


def split_of(s):
    """The split rule, written again here: 0 or 1 hidden, 2 valid, 3 to 9 train."""
    n = int(hashlib.sha256(("fiveletter-split-v1:" + s).encode()).hexdigest(), 16) % 10
    return {0: "hidden", 1: "hidden", 2: "valid"}.get(n, "train")


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def setUpModule():
    global VALID, POOL, HOLD, HELD, RAW, REF, WC, MANIFEST
    VALID = set(solver.read_words(os.path.join(WORDS, "valid.txt")))
    POOL = set(solver.read_words(os.path.join(WORDS, "pool.txt")))
    HOLD = solver.read_hold(os.path.join(WORDS, "hold.sha256"))
    HELD = {w for w in VALID if solver.digest(w) in HOLD}
    RAW, REF, WC = {}, {}, {}
    for split in SPLITS:
        for task, rows in (("referee", REF), ("wordcheck", WC)):
            name = f"{task}.{split}.jsonl"
            RAW[name] = read_bytes(os.path.join(DATA, name))
            rows[split] = [json.loads(line) for line in RAW[name].decode("utf-8").split("\n") if line]
    with open(os.path.join(DATA, "team_manifest.json"), encoding="utf-8") as f:
        MANIFEST = json.load(f)


def held(s):
    return solver.digest(s) in HOLD


class Inputs(unittest.TestCase):
    """The team's input text in game.py."""

    def test_render(self):
        self.assertEqual(game.render_referee("crane", "globe", "spaced"), "guess c r a n e word g l o b e")
        self.assertEqual(game.render_referee("crane", "globe", "hyphen"), "guess c-r-a-n-e word g-l-o-b-e")
        self.assertEqual(game.render_wordcheck("words", "spaced"), "w o r d s")
        self.assertEqual(game.render_wordcheck("words", "hyphen"), "w-o-r-d-s")

    def test_round_trip_on_random_strings(self):
        rng = random.Random(7)
        for _ in range(500):
            g = "".join(rng.choice(game.LETTERS) for _ in range(5))
            w = "".join(rng.choice(game.LETTERS) for _ in range(5))
            for fmt in game.TEAM_FORMATS:
                self.assertEqual(game.parse_referee(game.render_referee(g, w, fmt)), (g, w))
                self.assertEqual(game.parse_wordcheck(game.render_wordcheck(w, fmt)), w)

    def test_parse_refuses_anything_else(self):
        for text in ["guess c r a n e word g-l-o-b-e", "guess c r a n word g l o b e", "crane globe",
                     "guess C r a n e word g l o b e", "guess c r a n e  word g l o b e",
                     "word c r a n e guess g l o b e", "guess c r a n e word g l o b e x", ""]:
            with self.subTest(text):
                with self.assertRaises(ValueError):
                    game.parse_referee(text)
        for text in ["wordss", "w o r d", "w o-r d s", "W o r d s", "w  o r d s", "w o r d s s", "1 2 3 4 5"]:
            with self.subTest(text):
                with self.assertRaises(ValueError):
                    game.parse_wordcheck(text)

    def test_bad_words_and_formats_are_refused(self):
        for bad in [("crane", "glob"), ("Crane", "globe"), ("crane", "glo e")]:
            with self.assertRaises(ValueError):
                game.render_referee(*bad, "spaced")
        with self.assertRaises(ValueError):
            game.render_wordcheck("words", "pairs")
        with self.assertRaises(ValueError):
            game.spell("words", "comma")

    def test_referee_answer_is_the_clue_as_digits(self):
        self.assertEqual(game.referee_answer("crane", "globe"), "00002")
        self.assertEqual(game.referee_answer("llama", "label"), "21100")
        self.assertEqual(game.referee_answer("speed", "erase"), "10110")
        rng = random.Random(8)
        words = sorted(VALID)
        for _ in range(500):
            g, w = rng.choice(words), rng.choice(words)
            want = "".join(map(str, game.clue(g, w)))
            self.assertEqual(game.referee_answer(g, w), want)
            self.assertEqual(game.parse_referee_answer(want), game.clue(g, w))
        for bad in ["0000", "000003", "0000a", " 00000", 12002, None]:
            with self.assertRaises(ValueError):
                game.parse_referee_answer(bad)

    def test_rules_texts(self):
        self.assertEqual(set(game.TEAM_INSTRUCTIONS), set(game.TEAM_TASKS))
        for task, texts in game.TEAM_INSTRUCTIONS.items():
            self.assertEqual(set(texts), set(game.TEAM_FORMATS))
            for fmt, text in texts.items():
                with self.subTest((task, fmt)):
                    prose = [line for line in text.split("\n") if " gives " not in line]
                    self.assertLessEqual(len(" ".join(prose).split()), 110)
                    text.encode("ascii")
                    # Every example in the text is right.
                    for line in text.split("\n"):
                        if " gives " not in line:
                            continue
                        shown, answer = line.split(" gives ")
                        if task == "referee":
                            self.assertEqual(game.referee_answer(*game.parse_referee(shown)), answer)
                        else:
                            want = "yes" if game.parse_wordcheck(shown) in VALID else "no"
                            self.assertEqual(answer, want)


class Split(unittest.TestCase):
    def test_rule_matches_the_answer_lists(self):
        lists = {"hidden": "answers_b.txt", "valid": "answers_v.txt", "train": "answers_a.txt"}
        for split, name in lists.items():
            for w in solver.read_words(os.path.join(WORDS, name)):
                self.assertEqual(split_of(w), split, w)
                self.assertEqual(team_rows.split_of(w), split, w)

    def test_rule_agrees_on_any_string(self):
        rng = random.Random(9)
        for _ in range(2000):
            s = "".join(rng.choice(game.LETTERS) for _ in range(5))
            self.assertEqual(team_rows.split_of(s), split_of(s), s)

    def test_counts_for(self):
        for total in (500, 1000, 12000, 20000, 7):
            for mix in (team_rows.REFEREE_MIX, team_rows.WORDCHECK_MIX):
                got = team_rows.counts_for(total, mix)
                self.assertEqual(sum(got.values()), total)
                for k, share in mix.items():
                    self.assertLessEqual(abs(got[k] - total * share), len(mix), (total, k))

    def test_changes_keep_the_letter_class(self):
        rng = random.Random(10)
        for _ in range(500):
            base = "".join(rng.choice(game.LETTERS) for _ in range(5))
            for spots in (1, 2):
                s = team_rows.change(rng, base, spots)
                diff = [i for i in range(5) if s[i] != base[i]]
                self.assertEqual(len(diff), spots)
                for i in diff:
                    self.assertEqual(s[i] in team_rows.VOWELS, base[i] in team_rows.VOWELS)
            self.assertEqual(sorted(team_rows.shuffle(rng, base)), sorted(base))


class Shape(unittest.TestCase):
    def test_counts(self):
        for split in SPLITS:
            self.assertEqual(len(REF[split]), REFEREE[split][0], split)
            self.assertEqual(len(WC[split]), WORDCHECK[split][0], split)

    def test_bytes_are_lf_jsonl(self):
        for name, data in RAW.items():
            self.assertNotIn(b"\r", data, name)
            self.assertTrue(data.endswith(b"\n"), name)
            self.assertNotIn(b"\n\n", data, name)

    def test_fields_and_types(self):
        for split in SPLITS:
            for r in REF[split]:
                self.assertEqual(list(r), REFEREE_FIELDS, r["id"])
                self.assertRegex(r["guess"], r"^[a-z]{5}$")
                self.assertRegex(r["word"], r"^[a-z]{5}$")
                self.assertRegex(r["marks"], r"^[012]{5}$")
                self.assertIn(r["kind"], team_rows.REFEREE_MIX, r["id"])
            for r in WC[split]:
                self.assertEqual(list(r), WORDCHECK_FIELDS, r["id"])
                self.assertRegex(r["letters"], r"^[a-z]{5}$")
                self.assertIn(r["answer"], game.WORDCHECK_ANSWERS, r["id"])
                self.assertIn(r["kind"], team_rows.WORDCHECK_MIX, r["id"])

    def test_ids_unique_and_in_order(self):
        seen = set()
        for files, plan in ((REF, REFEREE), (WC, WORDCHECK)):
            for split in SPLITS:
                for n, r in enumerate(files[split], 1):
                    self.assertRegex(r["id"], f"^{plan[split][1]}$")
                    self.assertEqual(int(r["id"][2:]), n, r["id"])
                    self.assertNotIn(r["id"], seen)
                    seen.add(r["id"])

    def test_kind_counts_follow_the_plan(self):
        for split in SPLITS:
            for files, plan, mix in ((REF, REFEREE, team_rows.REFEREE_MIX), (WC, WORDCHECK, team_rows.WORDCHECK_MIX)):
                got = {}
                for r in files[split]:
                    got[r["kind"]] = got.get(r["kind"], 0) + 1
                want = team_rows.counts_for(plan[split][0], mix)
                if files is WC and split == "valid":
                    # 185 pool words are in the valid split; the rest of the yes rows are other words.
                    want = dict(want, common=185, other=want["common"] + want["other"] - 185)
                self.assertEqual(got, want, split)
                if files is REF:
                    for k, share in mix.items():
                        self.assertAlmostEqual(got[k] / plan[split][0], share, delta=0.005)


class Referee(unittest.TestCase):
    def test_marks_are_the_clue(self):
        for split in SPLITS:
            for r in REF[split]:
                self.assertEqual(r["marks"], "".join(map(str, game.clue(r["guess"], r["word"]))), r["id"])

    def test_every_word_is_in_its_split(self):
        for split in SPLITS:
            for r in REF[split]:
                self.assertEqual(split_of(r["word"]), split, r["id"])

    def test_no_pair_repeats_within_or_across_files(self):
        seen = {}
        for split in SPLITS:
            for r in REF[split]:
                key = (r["guess"], r["word"])
                self.assertNotIn(key, seen, f"{r['id']} repeats {seen.get(key)}")
                seen[key] = r["id"]

    def test_no_held_word(self):
        for split in SPLITS:
            for r in REF[split]:
                self.assertFalse(held(r["guess"]), r["id"])
                self.assertFalse(held(r["word"]), r["id"])

    def test_words_are_real_except_nonword_rows(self):
        for split in SPLITS:
            for r in REF[split]:
                self.assertIn(r["guess"], VALID, r["id"])
                self.assertEqual(r["word"] in VALID, r["kind"] != "nonword", r["id"])

    def test_repeat_rows_share_a_repeated_letter(self):
        for split in SPLITS:
            for r in REF[split]:
                if r["kind"] != "repeat":
                    continue
                g, w = r["guess"], r["word"]
                shared = [c for c in set(g) | set(w)
                          if (g.count(c) > 1 and c in w) or (w.count(c) > 1 and c in g)]
                self.assertTrue(shared, r["id"])

    def test_all_zero_rows_stay_a_small_share(self):
        for split in SPLITS:
            zero = sum(1 for r in REF[split] if r["marks"] == "00000")
            self.assertLessEqual(zero / len(REF[split]), 0.25, split)

    def test_game_words_fit_a_board_or_nearly(self):
        # A game row's word fits a board of its split family, or breaks one guess
        # of it (the guess asked) in at most two spots.
        for split in ("hidden", "valid"):
            boards = [team_rows.history_of(b) for b in team_rows.read_jsonl(os.path.join(DATA, f"{split}.boards.jsonl"))]
            by_guess = {}
            for h in boards:
                for g, _ in h:
                    by_guess.setdefault(g, []).append(h)
            for r in REF[split]:
                if r["kind"] != "game":
                    continue
                ok = False
                for h in by_guess[r["guess"]]:
                    broken = [(g, m) for g, m in h if game.clue(g, r["word"]) != m]
                    if not broken:
                        ok = True
                    elif len(broken) == 1 and broken[0][0] == r["guess"]:
                        spots = sum(1 for a, b in zip(game.clue(r["guess"], r["word"]), broken[0][1]) if a != b)
                        ok = ok or spots <= team_rows.NEAR_SPOTS
                    if ok:
                        break
                self.assertTrue(ok, r["id"])


class WordCheck(unittest.TestCase):
    def test_answers_agree_with_the_list(self):
        for split in SPLITS:
            for r in WC[split]:
                self.assertEqual(r["answer"], "yes" if r["letters"] in VALID else "no", r["id"])
                self.assertEqual(r["answer"] == "no", r["kind"] in NO_KINDS, r["id"])

    def test_every_string_is_in_its_split(self):
        for split in SPLITS:
            for r in WC[split]:
                self.assertEqual(split_of(r["letters"]), split, r["id"])

    def test_half_yes_and_common_words(self):
        for split in SPLITS:
            rows = WC[split]
            yes = [r for r in rows if r["answer"] == "yes"]
            self.assertEqual(len(yes) * 2, len(rows), split)
            for r in yes:
                self.assertEqual(r["letters"] in POOL, r["kind"] == "common", r["id"])
        for split in ("hidden", "train"):
            yes = [r for r in WC[split] if r["answer"] == "yes"]
            self.assertAlmostEqual(sum(r["kind"] == "common" for r in yes) / len(yes), 0.5, delta=0.01)

    def test_strings_repeat_only_as_common_training_words(self):
        for split in SPLITS:
            seen = {}
            for r in WC[split]:
                seen.setdefault(r["letters"], []).append(r["kind"])
            for s, kinds in seen.items():
                if len(kinds) > 1:
                    self.assertEqual(split, "train", s)
                    self.assertEqual(set(kinds), {"common"}, s)
                    self.assertLessEqual(len(kinds), 3, s)

    def test_no_held_word_and_no_near_held_no_string(self):
        for split in SPLITS:
            for r in WC[split]:
                s = r["letters"]
                self.assertFalse(held(s), r["id"])
                if r["answer"] == "no":
                    for h in HELD:
                        self.assertGreater(sum(a != b for a, b in zip(s, h)), 1, r["id"])

    def test_no_strings_look_like_words(self):
        w = team_rows.Words()
        for split in SPLITS:
            for r in WC[split]:
                if r["answer"] == "no":
                    self.assertTrue(w.good_nonword(r["letters"], split), r["id"])
            for r in REF[split]:
                if r["kind"] == "nonword":
                    self.assertTrue(w.good_nonword(r["word"], split), r["id"])
                    for h in HELD:
                        self.assertGreater(sum(a != b for a, b in zip(r["word"], h)), 1, r["id"])

    def test_made_up_strings_hold_no_blocked_run(self):
        self.assertTrue(all(re.fullmatch(r"[0-9a-f]{64}", d) for d in team_rows.BLOCKED_RUNS))
        made_up = [r["letters"] for s in SPLITS for r in WC[s] if r["answer"] == "no"]
        made_up += [r["word"] for s in SPLITS for r in REF[s] if r["kind"] == "nonword"]
        for s in made_up:
            runs = {s[i:i + n] for n in (3, 4, 5) for i in range(6 - n)}
            self.assertFalse({solver.digest(x) for x in runs} & team_rows.BLOCKED_RUNS)
        # The filter finds a run of any size at any spot, shown with harmless runs.
        stand_in = frozenset(solver.digest(x) for x in ("qzx", "vwkj", "bdfgh"))
        with unittest.mock.patch.object(team_rows, "BLOCKED_RUNS", stand_in):
            for s in ("qzxab", "aqzxb", "abqzx", "vwkja", "avwkj", "bdfgh"):
                self.assertTrue(team_rows.has_blocked_run(s), s)
            for s in ("qzaxb", "vwkaj", "bdfga", "crane"):
                self.assertFalse(team_rows.has_blocked_run(s), s)

    def test_no_strings_are_near_words(self):
        anagrams = {"".join(sorted(v)) for v in VALID}

        def one_away(s):
            return {s[:i] + c + s[i + 1:] for i in range(5) for c in game.LETTERS if c != s[i]}

        for split in SPLITS:
            for r in WC[split]:
                s = r["letters"]
                if r["kind"] == "shuffle":
                    self.assertIn("".join(sorted(s)), anagrams, r["id"])
                elif r["kind"] == "one_change":
                    self.assertTrue(one_away(s) & VALID, r["id"])
                elif r["kind"] == "two_changes":
                    self.assertTrue(any(one_away(t) & VALID for t in one_away(s)), r["id"])
        for split in SPLITS:
            for r in REF[split]:
                if r["kind"] == "nonword":
                    self.assertTrue(one_away(r["word"]) & VALID, r["id"])


class Manifest(unittest.TestCase):
    def test_hashes_and_counts_match(self):
        for task, files in (("referee", REF), ("wordcheck", WC)):
            for split in SPLITS:
                name = f"{task}.{split}.jsonl"
                info = MANIFEST[task]["files"][name]
                self.assertEqual(info["sha256"], hashlib.sha256(RAW[name]).hexdigest(), name)
                self.assertEqual(info["rows"], len(files[split]), name)
                self.assertEqual(sum(info["by_kind"].values()), len(files[split]), name)
                if task == "referee":
                    self.assertEqual(sum(info["by_pattern"].values()), len(files[split]), name)
                    self.assertEqual(sum(info["by_nonzero_marks"].values()), len(files[split]), name)
                    self.assertEqual(sum(info["game_by_word"].values()), info["by_kind"]["game"], name)
                    self.assertEqual(info["all_zero"], info["by_pattern"].get("00000", 0), name)
        self.assertEqual(MANIFEST["seeds"], team_rows.SEEDS)
        for name, digest in MANIFEST["inputs"].items():
            self.assertEqual(digest, hashlib.sha256(read_bytes(os.path.join(HERE, name))).hexdigest(), name)


class Export(unittest.TestCase):
    def test_rows_round_trip_in_both_formats(self):
        for fmt in game.TEAM_FORMATS:
            for split in SPLITS:
                rows = export.export_team_rows(REF[split], "referee", fmt)
                for src, out in zip(REF[split], rows):
                    self.assertEqual(list(out), ["id", "input", "output"])
                    self.assertEqual(out["id"], src["id"])
                    self.assertEqual(game.parse_referee(out["input"]), (src["guess"], src["word"]))
                    self.assertEqual(game.parse_referee_answer(out["output"]),
                                     game.clue(src["guess"], src["word"]))
                rows = export.export_team_rows(WC[split], "wordcheck", fmt)
                for src, out in zip(WC[split], rows):
                    self.assertEqual(out["id"], src["id"])
                    self.assertEqual(game.parse_wordcheck(out["input"]), src["letters"])
                    self.assertEqual(out["output"], src["answer"])

    def test_inputs_spell_one_letter_at_a_time(self):
        out = export.export_team_rows(REF["hidden"][:1], "referee", "spaced")[0]
        self.assertRegex(out["input"], r"^guess [a-z]( [a-z]){4} word [a-z]( [a-z]){4}$")
        out = export.export_team_rows(WC["hidden"][:1], "wordcheck", "hyphen")[0]
        self.assertRegex(out["input"], r"^[a-z](-[a-z]){4}$")

    def test_bad_rows_and_formats_are_refused(self):
        row = dict(REF["hidden"][0])
        with self.assertRaises(ValueError):
            export.export_team_rows([row, row], "referee", "spaced")
        with self.assertRaises(ValueError):
            export.export_team_rows([dict(row, marks="22222" if row["marks"] != "22222" else "00000")],
                                    "referee", "spaced")
        with self.assertRaises(ValueError):
            export.export_team_rows([row], "referee", "pairs")
        with self.assertRaises(ValueError):
            export.export_team_rows([dict(WC["hidden"][0], answer="maybe")], "wordcheck", "spaced")
        with self.assertRaises(ValueError):
            export.export_team_rows([row], "board", "spaced")
        with self.assertRaises(ValueError):
            export.instructions("referee", "rows")
        with self.assertRaises(ValueError):
            export.instructions("board", "spaced")

    def test_main(self):
        quiet = contextlib.redirect_stdout(io.StringIO())
        loud = contextlib.redirect_stderr(io.StringIO())
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "rows.jsonl")
            src = os.path.join(DATA, "referee.hidden.jsonl")
            self.assertEqual(export.main([src, "--task", "referee", "--format", "hyphen",
                                          "--limit", "3", "--out", out]), 0)
            data = read_bytes(out)
            self.assertNotIn(b"\r", data)
            rows = [json.loads(line) for line in data.decode("utf-8").splitlines()]
            self.assertEqual(rows, export.export_team_rows(REF["hidden"], "referee", "hyphen", limit=3))
            for task in game.TEAM_TASKS:
                for fmt in game.TEAM_FORMATS:
                    self.assertEqual(export.main(["--instructions", "--task", task, "--format", fmt, "--out", out]), 0)
                    self.assertEqual(read_bytes(out).decode("utf-8"), game.TEAM_INSTRUCTIONS[task][fmt] + "\n")
            # The board stays the default task.
            self.assertEqual(export.main(["--instructions", "--format", "pairs", "--out", out]), 0)
            self.assertEqual(read_bytes(out).decode("utf-8"), game.INSTRUCTIONS["pairs"] + "\n")
            for bad in (["--instructions", "--task", "referee", "--format", "pairs"],
                        ["--instructions", "--format", "spaced"],
                        ["--instructions", "--task", "grid", "--format", "spaced"]):
                with quiet, loud, self.assertRaises(SystemExit):
                    export.main(bad + ["--out", out])


class Words(unittest.TestCase):
    def test_no_banned_names_in_the_new_files(self):
        for name in ("team_rows.py", "test_team_rows.py", "game.py", "export.py"):
            text = read_bytes(os.path.join(HERE, name)).decode("utf-8").lower()
            for bad in (w[::-1] for w in ("eldrow", "semit kroy wen", "edom drah")):
                self.assertNotIn(bad, text, name)
            self.assertIsNone(re.search(r"\bn" + "yt\\b", text), name)


if __name__ == "__main__":
    unittest.main()
