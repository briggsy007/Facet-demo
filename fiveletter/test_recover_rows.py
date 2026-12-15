"""Tests for the Proposer's recovery rows (built by recover_rows.py) and the mix games+recover.

    python -I -m unittest discover -s fiveletter -p "test_recover_rows.py"

These read the files as committed, check every row against the real rules,
and rebuild the rows from the committed harvest file (about a minute). The
harvest itself needs the trained Proposer and a GPU; here it runs with a
fake Proposer. No GPU and no torch.
"""

import json
import os
import re
import sys
import unittest
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import export  # noqa: E402
import game  # noqa: E402
import play_rows  # noqa: E402
import recover_rows  # noqa: E402
import solver  # noqa: E402
import split_rows  # noqa: E402
import team_rows  # noqa: E402
import train_local  # noqa: E402
from team_rows import history_of  # noqa: E402

DATA = os.path.join(HERE, "data")
WORDS = os.path.join(HERE, "words")
FIELDS = ["id", "board", "kind", "history", "tried", "tried_kinds", "fix", "fix_kind", "fix_adds",
          "random", "az", "solver", "targets", "depth", "fit_valid", "fit_pool", "source", "secret", "unfit",
          "target_set", "game"]
GAMES_IN_MIX = 11000


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def setUpModule():
    global C, RAW, ROWS, HARVEST, MANIFEST, SMALL
    C = play_rows.Context()
    RAW = read_bytes(os.path.join(DATA, recover_rows.ROWS_FILE))
    ROWS = [json.loads(line) for line in RAW.decode("utf-8").split("\n") if line]
    HARVEST = team_rows.read_jsonl(os.path.join(DATA, recover_rows.HARVEST_FILE))
    with open(os.path.join(DATA, recover_rows.MANIFEST), encoding="utf-8") as f:
        MANIFEST = json.load(f)
    SMALL = recover_rows.tight_boards(C, 40)[0]


def spelled(words):
    return game.spell_words(words)


class Files(unittest.TestCase):
    def test_lf_utf8_one_object_per_line(self):
        self.assertNotIn(b"\r", RAW)
        self.assertTrue(RAW.endswith(b"\n"))
        self.assertEqual(RAW.decode("utf-8").split("\n")[:-1], [json.dumps(r) for r in ROWS])
        self.assertEqual(len(ROWS), recover_rows.RECOVER_ROWS)
        self.assertEqual([r["id"] for r in ROWS], [f"pr{k:05d}" for k in range(1, len(ROWS) + 1)])
        for r in ROWS:
            self.assertEqual(list(r), FIELDS, r["id"])
        for name in (recover_rows.HARVEST_FILE, recover_rows.MANIFEST):
            self.assertNotIn(b"\r", read_bytes(os.path.join(DATA, name)), name)

    def test_ids_do_not_collide_with_the_other_rows(self):
        ours = {r["id"] for r in ROWS}
        names = ["proposer.train.jsonl", "proposer.valid.jsonl", "proposer.hidden.jsonl"]
        names += [f for k, f in play_rows.FILES.items() if k != "reader"]
        for name in names:
            theirs = {r["id"] for r in team_rows.read_jsonl(os.path.join(DATA, name))}
            self.assertFalse(ours & theirs, name)

    def test_manifest_matches_the_files(self):
        files = MANIFEST["files"]
        self.assertEqual(files[recover_rows.ROWS_FILE]["sha256"], team_rows.sha256(RAW))
        self.assertEqual(files[recover_rows.ROWS_FILE]["rows"], len(ROWS))
        harvest = read_bytes(os.path.join(DATA, recover_rows.HARVEST_FILE))
        self.assertEqual(files[recover_rows.HARVEST_FILE]["sha256"], team_rows.sha256(harvest))
        self.assertEqual(files[recover_rows.HARVEST_FILE]["boards"], len(HARVEST))
        self.assertEqual(len(HARVEST), recover_rows.HARVEST_BOARDS)
        self.assertEqual(MANIFEST["seeds"], recover_rows.SEEDS)
        self.assertEqual(Counter(k for r in ROWS for k in r["tried_kinds"]),
                         Counter(files[recover_rows.ROWS_FILE]["by_tried_kind"]))
        self.assertEqual(sum(files[recover_rows.ROWS_FILE]["by_tried_words"].values()), len(ROWS))

    def test_the_rows_rebuild_from_the_harvest_file(self):
        files = recover_rows.build()
        self.assertEqual(set(files), {recover_rows.ROWS_FILE, recover_rows.MANIFEST})
        self.assertEqual(files[recover_rows.ROWS_FILE], RAW)
        self.assertEqual(files[recover_rows.MANIFEST], read_bytes(os.path.join(DATA, recover_rows.MANIFEST)))


class Rules(unittest.TestCase):
    def test_every_row_passes_the_checks(self):
        recover_rows.check_rows(C, ROWS, HARVEST)

    def test_rows_by_hand(self):
        valid = set(solver.read_words(os.path.join(WORDS, "valid.txt")))
        pool = set(solver.read_words(os.path.join(WORDS, "pool.txt")))
        train_secrets = set(solver.read_words(os.path.join(WORDS, "answers_a.txt")))
        wrote = {rec["id"]: {x for call in rec["calls"] for x in call["words"]} for rec in HARVEST}
        fitting_tried = 0
        for r in ROWS:
            h = history_of(r)
            self.assertIn(r["secret"], train_secrets, r["id"])
            self.assertNotIn(play_rows.board_key(h), C.taken, r["id"])
            self.assertTrue(1 <= len(r["tried"]) <= recover_rows.TRIED_MAX, r["id"])
            self.assertLessEqual(r["fit_pool"], recover_rows.FIT_MAX, r["id"])
            for kind, x in zip(r["tried_kinds"], r["tried"]):
                self.assertIn(x, wrote[r["board"]], r["id"])
                self.assertNotIn(x, C.w.held, r["id"])
                self.assertNotIn(x, [g for g, _ in h], r["id"])
                # A tried word is never a real word that fits: only a string the game refuses may fit.
                self.assertFalse(x in valid and game.fits(x, h), (r["id"], x))
                self.assertEqual(kind == recover_rows.OWN_FIT, x not in valid and game.fits(x, h), (r["id"], x))
                self.assertEqual(kind == recover_rows.OWN_UNFIT, x in valid, (r["id"], x))
                fitting_tried += kind == recover_rows.OWN_FIT
            for x in r["random"] + r["az"] + [r["solver"]]:
                self.assertTrue(x in pool and game.fits(x, h) and x not in r["tried"], (r["id"], x))
                self.assertNotIn(x, C.w.held, r["id"])
        self.assertGreater(fitting_tried, 0)

    def test_the_checks_refuse_broken_rows(self):
        base = next(r for r in ROWS if recover_rows.OWN_FIT in r["tried_kinds"] and r["fit_pool"] >= 2)
        recover_rows.check_rows(C, [base], HARVEST)
        target = base["random"][0]

        def broken(**changes):
            return dict(json.loads(json.dumps(base)), **changes)

        i = base["tried_kinds"].index(recover_rows.OWN_FIT)
        kinds = list(base["tried_kinds"])
        kinds[i] = recover_rows.OWN_NONWORD
        cases = {
            "a fitting real word is tried": broken(tried=base["tried"][:-1] + [target],
                                                   tried_kinds=base["tried_kinds"][:-1] + [recover_rows.OWN_FIT]),
            "the kind is wrong": broken(tried_kinds=kinds),
            "a word the Proposer did not write": broken(tried=["qqqqq"], tried_kinds=[recover_rows.OWN_NONWORD]),
            "nothing tried": broken(tried=[], tried_kinds=[]),
            "a tried word twice": broken(tried=base["tried"][:1] * 2, tried_kinds=base["tried_kinds"][:1] * 2),
            "a short list": broken(random=base["random"][:-1]),
            "a fix word": broken(fix=base["tried"][0]),
            "another secret": broken(secret=next(x for x in C.answers["a"] if x != base["secret"]
                                                 and any(game.clue(g, x) != ms for g, ms in history_of(base)))),
        }
        for name, row in cases.items():
            with self.subTest(name), self.assertRaises(SystemExit):
                recover_rows.check_rows(C, [row], HARVEST)
        with self.assertRaises(SystemExit):
            recover_rows.check_rows(C, [base, base], HARVEST)


class Walk(unittest.TestCase):
    def test_the_walk_is_the_harvest_files_boards(self):
        for b, rec in zip(SMALL, HARVEST):
            self.assertEqual(b, {k: rec[k] for k in recover_rows.BOARD_FIELDS})
        for b in SMALL:
            h = history_of(b)
            self.assertEqual(len(C.pool_lexicon.fitting(h)), b["fit_pool"])
            self.assertTrue(1 <= b["fit_pool"] <= recover_rows.FIT_MAX)
            self.assertNotIn(play_rows.board_key(h), C.taken)
            self.assertTrue(all(game.clue(g, b["secret"]) == ms for g, ms in h))
        self.assertEqual(len({json.dumps(b["history"]) for b in SMALL}), len(SMALL))
        self.assertEqual(recover_rows.tight_boards(C, 40)[0], SMALL)

    def test_check_harvest_refuses_other_boards(self):
        good = [dict(b, calls=[{"tried": [], "words": ["crane"], "left_out": 0}]) for b in SMALL]
        recover_rows.check_harvest(C, good, SMALL)
        held = sorted(C.w.held)[0]
        near_held = next(x for x in sorted(C.w.near_held) if x not in C.w.valid)
        for bad in (good[:-1], good[1:] + good[:1], [dict(good[0], secret="zzzzz")] + good[1:],
                    [dict(good[0], calls=[])] + good[1:],
                    [dict(good[0], calls=[{"tried": [], "words": ["Crane"], "left_out": 0}])] + good[1:],
                    [dict(good[0], calls=[{"tried": [], "words": ["crane"]}])] + good[1:],
                    [dict(good[0], calls=[{"tried": [], "words": [held], "left_out": 0}])] + good[1:],
                    [dict(good[0], calls=[{"tried": [near_held], "words": ["crane"], "left_out": 0}])] + good[1:]):
            with self.assertRaises(SystemExit):
                recover_rows.check_harvest(C, bad, SMALL)

    def test_the_harvest_file_spells_out_no_held_or_blocked_string(self):
        left_out = 0
        for rec in HARVEST:
            for call in rec["calls"]:
                left_out += call["left_out"]
                for x in call["tried"] + call["words"]:
                    self.assertTrue(recover_rows.keepable(C, x), rec["id"])
                    self.assertNotIn(x, C.w.held, rec["id"])
                    if x not in C.w.valid:
                        self.assertFalse(x in C.w.near_held or split_rows.blocked(x), rec["id"])
        self.assertEqual(left_out, MANIFEST["harvest"]["words_left_out_of_the_file"])
        self.assertGreater(left_out, 0)

    def test_scrub_takes_the_strings_out_and_counts_them(self):
        b = SMALL[0]
        fit = C.pool_lexicon.fitting(history_of(b))[0]
        held = sorted(C.w.held)[0]
        near_held = next(x for x in sorted(C.w.near_held) if x not in C.w.valid)
        rec = dict(b, calls=[{"tried": [], "words": [held, "qqqqq", near_held, fit]},
                             {"tried": [held, "qqqqq", near_held], "words": ["qqqqq"]}])
        clean = recover_rows.scrub(C, rec)
        self.assertEqual(clean["calls"], [{"tried": [], "words": ["qqqqq", fit], "left_out": 2},
                                          {"tried": ["qqqqq"], "words": ["qqqqq"], "left_out": 0}])
        self.assertEqual(recover_rows.scrub(C, clean), clean)
        self.assertEqual(recover_rows.own_wrong(C, clean)[0], recover_rows.own_wrong(C, rec)[0])
        self.assertEqual({k: clean[k] for k in recover_rows.BOARD_FIELDS}, b)


class Harvest(unittest.TestCase):
    def test_input_and_answer_text(self):
        b = SMALL[0]
        text = recover_rows.proposer_input(b["history"], ["abcde"])
        notes, fix, tried = game.parse_proposer(text)
        self.assertEqual((notes, fix, tried), (game.notes(b["history"]), None, ["abcde"]))
        self.assertTrue(recover_rows.proposer_input(b["history"], []).endswith(" | tried -"))
        self.assertEqual(recover_rows.answer_words("g l o b e, s l o p e, g l o b e"), ["globe", "slope"])
        self.assertEqual(recover_rows.answer_words("globe slope"), [])
        self.assertEqual(recover_rows.answer_words("globe slope", "notes-list-random"), ["globe", "slope"])

    def test_a_proposer_that_repeats_its_wrong_word(self):
        fit = {b["id"]: C.pool_lexicon.fitting(history_of(b)) for b in SMALL}
        seen = []

        def generate(texts):
            seen.append(texts)
            return [spelled(["qqqqq", fit[b["id"]][0]]) for b in SMALL][:len(texts)]

        out = recover_rows.harvest(C, SMALL, generate)
        # Round 1 gives the wrong word; round 2 has it as tried and repeats it, so no board goes on.
        self.assertEqual(len(seen), 2)
        self.assertTrue(all(t.endswith(" | tried -") for t in seen[0]))
        self.assertTrue(all(t.endswith(" | tried qqqqq") for t in seen[1]))
        for b, rec in zip(SMALL, out):
            self.assertEqual({k: rec[k] for k in recover_rows.BOARD_FIELDS}, b)
            self.assertEqual(rec["calls"], [{"tried": [], "words": ["qqqqq", fit[b["id"]][0]], "left_out": 0},
                                            {"tried": ["qqqqq"], "words": ["qqqqq", fit[b["id"]][0]], "left_out": 0}])
            self.assertEqual(recover_rows.own_wrong(C, rec), ([(recover_rows.OWN_NONWORD, "qqqqq")], 0))
        recover_rows.check_harvest(C, out, SMALL)

    def test_a_proposer_that_is_right_is_asked_once(self):
        calls = []

        def generate(texts):
            calls.append(len(texts))
            return [spelled([C.pool_lexicon.fitting(history_of(b))[0]]) for b in SMALL]

        out = recover_rows.harvest(C, SMALL, generate)
        self.assertEqual(calls, [len(SMALL)])
        self.assertTrue(all(len(rec["calls"]) == 1 and recover_rows.own_wrong(C, rec) == ([], 0) for rec in out))
        with self.assertRaises(SystemExit):
            recover_rows.rows_from(C, out, 1)

    def test_new_wrong_words_go_on_for_every_round(self):
        made = iter(f"q{a}{b}qq" for a in "bcdfg" for b in "bcdfghjklm")

        def generate(texts):
            return [spelled([next(made)]) for _ in texts]

        out = recover_rows.harvest(C, SMALL[:3], generate, rounds=3)
        for rec in out:
            self.assertEqual([len(call["tried"]) for call in rec["calls"]], [0, 1, 2])
            self.assertEqual(rec["calls"][2]["tried"], rec["calls"][0]["words"] + rec["calls"][1]["words"])
        with self.assertRaises(ValueError):
            recover_rows.harvest(C, SMALL, lambda texts: [])

    def test_own_wrong_sorts_the_words(self):
        b = next(x for x in SMALL if x["fit_pool"] >= 2)
        h = history_of(b)
        on_board = h[0][0]
        fit = C.pool_lexicon.fitting(h)
        unfit = next(x for x in C.w.pool_list if x not in C.w.held and not game.fits(x, h)
                     and x not in {g for g, _ in h})
        held = sorted(C.w.held)[0]
        near_held = next(x for x in sorted(C.w.near_held) if x not in C.w.valid)
        rec = dict(b, calls=[{"tried": [], "words": [fit[0], "qqqqq", unfit, on_board]},
                             {"tried": ["qqqqq", unfit], "words": ["qqqqq", held, near_held, fit[1]]}])
        self.assertEqual(recover_rows.own_wrong(C, rec),
                         ([(recover_rows.OWN_NONWORD, "qqqqq"), (recover_rows.OWN_UNFIT, unfit)], 1))
        row = recover_rows.recover_row(C, rec, recover_rows.own_wrong(C, rec)[0])
        self.assertIn(row["tried"], (["qqqqq"], ["qqqqq", unfit]))
        self.assertEqual(row["az"], fit[:game.PROPOSER_LIST])
        self.assertEqual(row, recover_rows.recover_row(C, rec, recover_rows.own_wrong(C, rec)[0]))


class Export(unittest.TestCase):
    def test_every_row_exports(self):
        for fmt in ("notes-list-random", "notes-list-random-spelled"):
            out = export.export_split_rows(ROWS, "proposer", fmt)
            self.assertEqual(len(out), len(ROWS))
            for src, row in zip(ROWS[:300], out):
                notes, fix, tried = game.parse_proposer(row["input"])
                self.assertEqual((notes, fix, tried), (game.notes(src["history"]), None, src["tried"]))
                words = game.split_words(game.unspell(row["output"]) if fmt.endswith("spelled") else row["output"])
                self.assertEqual(words, src["random"])

    def test_a_fitting_tried_word_needs_its_kind(self):
        r = next(r for r in ROWS if recover_rows.OWN_FIT in r["tried_kinds"])
        export.export_split_rows([r], "proposer", "notes-list-random")
        kinds = ["near" if k == recover_rows.OWN_FIT else k for k in r["tried_kinds"]]
        for bad in (dict(r, tried_kinds=kinds), dict(r, tried_kinds=[]), dict(r, tried_kinds=r["tried_kinds"] + ["near"])):
            with self.assertRaises(ValueError):
                export.export_split_rows([bad], "proposer", "notes-list-random")
        # The older rows are held to the old rule: none of their tried words fits.
        old = team_rows.read_jsonl(os.path.join(DATA, play_rows.FILES["games"]))[:500]
        self.assertFalse(any(game.fits(x, r["history"]) for r in old for x in r["tried"]))


class Mix(unittest.TestCase):
    def test_games_and_recover(self):
        size = GAMES_IN_MIX + len(ROWS)
        rows = play_rows.mix_rows("games+recover", size)
        self.assertEqual(Counter(r["id"][:2] for r in rows), {"pg": GAMES_IN_MIX, "pr": len(ROWS)})
        self.assertEqual(len({r["id"] for r in rows}), size)
        self.assertEqual(rows, play_rows.mix_rows("games+recover", size))
        self.assertEqual({r["id"] for r in rows if r["id"].startswith("pg")},
                         {r["id"] for r in play_rows.mix_rows("games", GAMES_IN_MIX)})
        self.assertEqual(sorted((r for r in rows if r["id"].startswith("pr")), key=lambda r: r["id"]), ROWS)
        self.assertEqual(train_local.train_rows_for("proposer", size, "games+recover"), rows)
        self.assertEqual(len(export.export_split_rows(rows, "proposer", recover_rows.FORMAT)), size)
        self.assertEqual(play_rows.MIXES["games+recover"], "proposer")
        self.assertEqual(train_local.MIX_TASKS, play_rows.MIXES)

    def test_refusals(self):
        for size in (len(ROWS), 12000 + len(ROWS) + 1, 0):
            with self.subTest(size), self.assertRaises(ValueError):
                play_rows.mix_rows("games+recover", size)
        self.assertEqual(len(play_rows.mix_rows("games+recover", len(ROWS) + 1)), len(ROWS) + 1)
        with self.assertRaises(SystemExit):
            train_local.train_rows_for("reader", 13500, "games+recover")


class TestRepoRules(unittest.TestCase):
    def test_no_banned_names_in_the_new_files(self):
        names = ["recover_rows.py", "test_recover_rows.py"]
        names += [os.path.join("data", f) for f in (recover_rows.ROWS_FILE, recover_rows.HARVEST_FILE,
                                                    recover_rows.MANIFEST)]
        for name in names:
            data = read_bytes(os.path.join(HERE, name))
            self.assertNotIn(b"\r", data, name)
            text = data.decode("utf-8").lower()
            for bad in (w[::-1] for w in ("eldrow", "semit kroy wen", "edom drah")):
                self.assertNotIn(bad, text, name)
            self.assertIsNone(re.search(r"\bn" + "yt\\b", text), name)
            self.assertNotIn("c:" + "\\users", text, name)

    def test_made_up_strings_keep_the_two_rules_that_matter(self):
        for r in ROWS:
            for x in r["tried"]:
                if x not in C.w.valid:
                    self.assertFalse(x in C.w.near_held or split_rows.blocked(x), (r["id"], x))


if __name__ == "__main__":
    unittest.main()
