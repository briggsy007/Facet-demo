"""Tests for build_play.py and the playable page, play/index.html.

    python -I -m unittest fiveletter/test_play.py

The page follows the standard rules: six guesses; a word not in the list is
refused and does not use a guess; any word in the list is played, fitting the
marks or not. The Node tests check the page's JavaScript against game.py and
play whole games through the page's own handlers. They skip, and say so, when
Node is not installed.
"""

import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import build_play  # noqa: E402
import game  # noqa: E402
from make_rows import Lexicon  # noqa: E402

PAGE = os.path.join(HERE, "play", "index.html")
MAX_GUESSES = 6
IDS = ("log", "empty", "form", "guess", "msg", "tally", "new", "reveal", "warnfit", "showfit",
       "fitline", "outline", "pairs")
SHAPE_ERRORS = ("abc", "ABCDE", "ab1de")
NON_WORDS = ("zzzzz", "qwert", "olxve")


def read_words(name):
    with open(os.path.join(HERE, "words", name), encoding="utf-8") as f:
        return f.read().split()


VALID = read_words("valid.txt")
POOL = read_words("pool.txt")
VALID_SET = frozenset(VALID)


def page_text():
    with open(PAGE, "rb") as f:
        return f.read().decode("utf-8")


def without_lists(text):
    """The page with the VALID and POOL strings cut out: the lists hold words such as green."""
    text = re.sub(r'const VALID = new Set\("[^"]*"', "const VALID = new Set(\"\"", text)
    return re.sub(r'const POOL = "[^"]*"', 'const POOL = ""', text)


def ref_step(history, secret, word):
    """One submitted word under the standard rules, in Python: kind, marks, broke."""
    if not re.fullmatch(r"[a-z]{5}", word):
        return {"kind": "shape", "marks": None, "broke": None}
    if word not in VALID_SET:
        return {"kind": "refused", "marks": None, "broke": None}
    fb = game.first_break(word, history)
    marks = list(game.clue(word, secret))
    n = len(history) + 1
    kind = "won" if word == secret else ("lost" if n >= MAX_GUESSES else "played")
    return {"kind": kind, "marks": marks, "broke": None if fb is None else [fb[0], fb[1]]}


def plural(n, word, many):
    return word if n == 1 else many


def ref_message(r, word, secret, history, warnfit):
    """The (#msg text, class) the page should show for one submission; history is after it."""
    if r["kind"] == "shape":
        return "Type five letters, a to z.", "bad"
    if r["kind"] == "refused":
        return f'"{word}" is not in the word list. It does not use a guess.', "bad"
    warn = f"It does not fit the marks: {r['broke'][1]}. " if warnfit and r["broke"] else ""
    n = len(history)
    if r["kind"] == "won":
        return f"Found it: {secret}, in {n} {plural(n, 'guess', 'guesses')}.", "good"
    if r["kind"] == "lost":
        return warn + f"Out of guesses. The word was {secret}.", ("bad" if warn else "")
    left = MAX_GUESSES - n
    return warn + f"{left} {plural(left, 'guess', 'guesses')} left.", ("bad" if warn else "")


def ref_tally(n, refused):
    if not n and not refused:
        return ""
    text = f"{n} of {MAX_GUESSES} guesses used"
    if refused:
        text += f", {refused} {plural(refused, 'word', 'words')} refused"
    return text


# The logic checker: runs the code between LOGIC-START and LOGIC-END on the vectors.
LOGIC_JS = r"""
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");
const a = html.indexOf("// LOGIC-START"), b = html.indexOf("// LOGIC-END");
const api = new Function(html.slice(a, b) + "; return {clue, fits, firstBreak, renderPairs, lettersOut, step, MAX_GUESSES};")();
const vec = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const valid = new Set(vec.valid);
const same = (x, y) => JSON.stringify(x) === JSON.stringify(y);
const report = {clue: 0, fit: 0, pairs: 0, out: 0, step_sequences: 0, step_submissions: 0,
                max_guesses: api.MAX_GUESSES, bad: []};
const miss = (what) => { if (report.bad.length < 10) report.bad.push(what); else report.bad.push("..."); };
for (const [g, w, m] of vec.clue) { report.clue++; if (!same(api.clue(g, w), m)) miss(["clue", g, w, api.clue(g, w), m]); }
for (const [h, w, f, fb] of vec.fit) {
  report.fit++;
  const jf = api.fits(w, h), jb = api.firstBreak(w, h);
  if (jf !== f || !same(jb, fb)) miss(["fit", h, w, jf, f, jb, fb]);
}
for (const [h, p] of vec.pairs) { report.pairs++; if (api.renderPairs(h) !== p) miss(["pairs", h, api.renderPairs(h), p]); }
for (const [h, out] of vec.out) {
  report.out++;
  const got = [...new Set(api.lettersOut(h))].sort();
  if (!same(got, out)) miss(["out", h, got, out]);
}
for (const seq of vec.step) {
  report.step_sequences++;
  const history = [];
  let k = 0;
  for (const [word, want] of seq.submissions) {
    report.step_submissions++;
    const before = JSON.stringify(history);
    const r = api.step(history, seq.secret, word, valid);
    if (JSON.stringify(history) !== before) miss(["step changed history", seq.secret, word]);
    if (!same(r, want)) miss(["step", seq.secret, k, word, r, want]);
    if (r.marks) history.push([word, r.marks]);
    k++;
    if (r.kind === "won" || r.kind === "lost") break;
  }
  if (k !== seq.submissions.length) miss(["step sequence ended early", seq.secret, k, seq.submissions.length]);
}
process.stdout.write(JSON.stringify(report));
process.exit(report.bad.length ? 1 : 0);
"""


# The game checker: runs the page's whole script against a stand-in document and plays through its handlers.
GAMES_JS = r"""
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");
const games = Number(process.argv[3]);
const script = html.slice(html.indexOf("<script>") + 8, html.lastIndexOf("</script>"));
function el(id) {
  // Setting textContent drops the children, as in a browser.
  return { id, value: "", text: "", className: "", hidden: false, disabled: false, checked: false,
    get textContent() { return this.text; }, set textContent(v) { this.text = String(v); this.children = []; },
    children: [], handlers: {}, addEventListener(t, f) { this.handlers[t] = f; },
    appendChild(c) { this.children.push(c); }, append(...c) { this.children.push(...c); },
    setAttribute() {}, focus() {} };
}
const made = {};
const document = { getElementById: (id) => (made[id] = made[id] || el(id)), createElement: () => el("x") };
const els = new Proxy({}, { get: (_, id) => document.getElementById(id) });
let s = 12345;
const next = () => (s = (Math.imul(s, 1664525) + 1013904223) >>> 0);
const crypto = { getRandomValues(a) { for (let i = 0; i < a.length; i++) a[i] = next(); return a; } };
const api = new Function("document", "crypto", script +
  "; return {VALID, POOL, step, fits, state: () => ({secret, history, done, refused})};")(document, crypto);
// A second seeded generator picks the moves.
let t = 777;
const rand = () => (t = (Math.imul(t, 1664525) + 1013904223) >>> 0) / 4294967296;
const choice = (xs) => xs[Math.floor(rand() * xs.length)];
const valid = [...api.VALID];
const copy = (x) => JSON.parse(JSON.stringify(x));
const look = () => ({ msg: els.msg.textContent, cls: els.msg.className, tally: els.tally.textContent,
  disabled: els.guess.disabled, value: els.guess.value, rows: els.log.children.length, empty: els.empty.hidden,
  pairs: els.pairs.textContent });
const submit = (w) => { els.guess.value = w; els.form.handlers.submit({ preventDefault() {} });
  return Object.assign({ word: w }, look()); };
const logs = [];
for (let gi = 0; gi < games; gi++) {
  els.warnfit.checked = gi % 3 === 0;
  els.new.handlers.click();
  const start = Object.assign(copy(api.state()), look());
  const subs = [];
  let turn = 0;
  if (gi % 7 === 3) subs.push(submit(choice(["abc", "ABCDE", "ab1de"])));
  while (!api.state().done && turn < 20) {
    const st = api.state();
    if (turn === 0) subs.push(submit(choice(valid)));
    else {
      if (turn % 3 === 0) subs.push(submit("zzzzz"));
      if (rand() < 0.6) subs.push(submit(choice(valid.filter((w) => api.fits(w, st.history)))));
      else subs.push(submit(choice(valid)));
    }
    turn++;
  }
  const end = copy(api.state());
  const before = look();
  const after = submit(valid[0]);
  logs.push({ secret: end.secret, warnfit: els.warnfit.checked, start, subs,
    guesses: end.history.map(([g]) => g), marks: end.history.map(([, m]) => m.join("")),
    end: end.done ? (end.history.length && end.history[end.history.length - 1][0] === end.secret ? "won" : "lost") : "open",
    refused: end.refused, messages: subs.map((x) => x.msg), after_done: { before, after, state: copy(api.state()) } });
}
// Give up, then New word.
els.warnfit.checked = false;
els.showfit.checked = true;
els.new.handlers.click();
const g1 = submit(valid[1234]);
const fit = { fitline: els.fitline.textContent, outline: els.outline.textContent, hidden: els.fitline.hidden,
  history: copy(api.state().history) };
els.reveal.handlers.click();
const gaveUp = Object.assign(copy(api.state()), look());
const afterGiveUp = Object.assign(submit(valid[2000]), { state: copy(api.state()) });
els.reveal.handlers.click();
const revealAgain = look();
els.showfit.checked = false;
els.new.handlers.click();
const fresh = Object.assign(copy(api.state()), look());
process.stdout.write(JSON.stringify({ logs, give_up: { g1, fit, gaveUp, afterGiveUp, revealAgain, fresh },
  valid_size: api.VALID.size, pool_size: api.POOL.length }));
"""


def logic_vectors():
    """Seeded vectors with the answers game.py gives."""
    rng = random.Random(7)
    vec = {"valid": VALID, "clue": [], "fit": [], "pairs": [], "out": [], "step": []}
    alpha = "abcde"
    for _ in range(20000):
        if rng.random() < 0.5:
            g, a = rng.choice(VALID), rng.choice(VALID)
        else:
            g = "".join(rng.choice(alpha) for _ in range(5))
            a = "".join(rng.choice(alpha) for _ in range(5))
        vec["clue"].append([g, a, list(game.clue(g, a))])
    with open(os.path.join(HERE, "data", "valid.boards.jsonl"), encoding="utf-8") as f:
        boards = [json.loads(line) for line in f]
    for b in boards:
        h = [[g, [int(x) for x in m]] for g, m in b["history"]]
        vec["pairs"].append([h, game.render(b["history"], "pairs")])
        vec["out"].append([h, sorted(set(game.facts(b["history"])["out"]))])
        for w in [b["answer"], b["move"]] + rng.sample(VALID, 12):
            fb = game.first_break(w, b["history"])
            vec["fit"].append([h, w, game.fits(w, b["history"]), None if fb is None else [fb[0], fb[1]]])
    for _ in range(5000):
        h = [["".join(rng.choice(alpha) for _ in range(5)), [rng.randint(0, 2) for _ in range(5)]]
             for _ in range(rng.randint(1, 3))]
        w = "".join(rng.choice(alpha) for _ in range(5))
        hh = [(g, tuple(m)) for g, m in h]
        fb = game.first_break(w, hh)
        vec["fit"].append([h, w, game.fits(w, hh), None if fb is None else [fb[0], fb[1]]])
    lex = Lexicon(VALID)
    kinds = ("shape", "nonword", "valid", "fit", "secret")
    for _ in range(2000):
        secret = rng.choice(POOL)
        history, subs = [], []
        for _ in range(12):
            kind = rng.choices(kinds, weights=(1, 1, 4, 4, 1))[0]
            if kind == "shape":
                word = rng.choice(SHAPE_ERRORS)
            elif kind == "nonword":
                word = rng.choice(NON_WORDS)
            elif kind == "valid":
                word = rng.choice(VALID)
            elif kind == "fit":
                word = rng.choice(lex.fitting(history))
            else:
                word = secret
            r = ref_step(history, secret, word)
            subs.append([word, r])
            if r["marks"] is not None:
                history.append((word, tuple(r["marks"])))
            if r["kind"] in ("won", "lost"):
                break
        vec["step"].append({"secret": secret, "submissions": subs})
    return vec


def run_node(script, args, timeout=600):
    node = shutil.which("node")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "checker.js")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(script)
        files = []
        for a in args:
            if isinstance(a, dict):
                p = os.path.join(tmp, f"data{len(files)}.json")
                with open(p, "w", encoding="utf-8", newline="\n") as f:
                    json.dump(a, f)
                files.append(p)
            else:
                files.append(a)
        done = subprocess.run([node, path] + files, capture_output=True, timeout=timeout)
    return done.returncode, done.stdout.decode("utf-8"), done.stderr.decode("utf-8")


class TestBuild(unittest.TestCase):
    def test_committed_page_is_a_fresh_build(self):
        with open(PAGE, "rb") as f:
            self.assertEqual(f.read(), build_play.build().encode("utf-8"))

    def test_check_returns_zero(self):
        self.assertEqual(build_play.main(["--check"]), 0)


class TestPageContent(unittest.TestCase):
    def setUp(self):
        self.text = page_text()

    def test_utf8_and_lf(self):
        with open(PAGE, "rb") as f:
            data = f.read()
        self.assertNotIn(b"\r", data)
        data.decode("utf-8")

    def test_word_lists(self):
        valid = re.search(r'const VALID = new Set\("([^"]*)"', self.text).group(1).split(" ")
        pool = re.search(r'const POOL = "([^"]*)"', self.text).group(1).split(" ")
        self.assertEqual(valid, VALID)
        self.assertEqual(pool, POOL)
        self.assertIn(f"{len(VALID):,} valid words, {len(POOL):,} possible secret words", self.text)

    def test_logic_block_and_ids(self):
        a, b = self.text.index("// LOGIC-START"), self.text.index("// LOGIC-END")
        logic = self.text[a:b]
        self.assertIn("const MAX_GUESSES = 6;", logic)
        self.assertIn("function step(history, secret, word, valid) {", logic)
        for name in ("clue", "sameMarks", "fits", "count", "reason", "firstBreak", "renderPairs", "lettersOut"):
            self.assertIn(f"function {name}(", logic)
        for i in IDS:
            self.assertIn(f'id="{i}"', self.text, i)
        self.assertNotIn('id="strict"', self.text)
        self.assertIn('<input type="checkbox" id="warnfit">', self.text)
        self.assertIn('<input type="checkbox" id="showfit">', self.text)
        self.assertIn('<input type="text" id="guess"', self.text)

    def test_rules_text(self):
        for line in ("<title>Five-letter word game</title>", "<h1>Five-letter word game</h1>",
                     "Find the secret word in six guesses.",
                     "The secret is a common five-letter English word. You have six guesses.",
                     "A guess must be a word in the list. The game refuses any other word, "
                     "and a refused word does not use a guess.",
                     "A guess does not have to fit the marks so far. A word that fits could still be the "
                     "secret, so fitting them is good play, not a rule.",
                     "Tell me when a guess does not fit the marks so far"):
            self.assertIn(line, self.text)

    def test_no_grid_grey_or_keyboard(self):
        text = without_lists(self.text).lower()
        for bad in ("display: grid", "display:grid", "green", "yellow", "grey", "gray", "keyboard"):
            self.assertNotIn(bad, text, bad)
        self.assertIn(".mark0 { color: var(--ink); }", self.text)
        self.assertIn(".cell.m0 .ch, .cell.m0 .dg { color: var(--ink); }", self.text)


@unittest.skipUnless(shutil.which("node"), "Node is not installed, so the page's JavaScript was not checked against game.py")
class TestLogicWithNode(unittest.TestCase):
    def test_logic_matches_game_py(self):
        vec = logic_vectors()
        code, out, err = run_node(LOGIC_JS, [PAGE, vec])
        self.assertEqual(err, "")
        report = json.loads(out)
        self.assertEqual(report["bad"], [])
        self.assertEqual(code, 0)
        self.assertEqual(report["clue"], 20000)
        self.assertEqual(report["fit"], len(vec["fit"]))
        self.assertEqual(report["pairs"], len(vec["pairs"]))
        self.assertEqual(report["out"], len(vec["out"]))
        self.assertEqual(report["step_sequences"], 2000)
        self.assertEqual(report["step_submissions"], sum(len(s["submissions"]) for s in vec["step"]))
        self.assertEqual(report["max_guesses"], MAX_GUESSES)
        kinds = {r["kind"] for s in vec["step"] for _, r in s["submissions"]}
        self.assertEqual(kinds, {"shape", "refused", "played", "won", "lost"})
        broke = [r for s in vec["step"] for _, r in s["submissions"] if r["broke"]]
        self.assertTrue(broke, "no step vector played a word that does not fit")


@unittest.skipUnless(shutil.which("node"), "Node is not installed, so the page's JavaScript was not checked against game.py")
class TestGamesWithNode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        code, out, err = run_node(GAMES_JS, [PAGE, "300"])
        if code != 0 or err:
            raise AssertionError(f"node failed ({code}): {err[:2000]}")
        cls.report = json.loads(out)

    def test_whole_games(self):
        logs = self.report["logs"]
        self.assertEqual(len(logs), 300)
        self.assertEqual(self.report["valid_size"], len(VALID))
        self.assertEqual(self.report["pool_size"], len(POOL))
        ends = {"won": 0, "lost": 0}
        warned = refusals = 0
        for k, g in enumerate(logs):
            secret = g["secret"]
            self.assertIn(secret, POOL)
            self.assertEqual(g["warnfit"], k % 3 == 0)
            start = g["start"]
            self.assertEqual((start["history"], start["done"], start["refused"]), ([], False, 0))
            self.assertEqual((start["msg"], start["cls"], start["tally"], start["disabled"]), ("", "", "", False))
            history, refused = [], 0
            for sub in g["subs"]:
                word = sub["word"].strip().lower()
                r = ref_step(history, secret, word)
                if r["kind"] == "refused":
                    refused += 1
                if r["marks"] is not None:
                    history.append((word, tuple(r["marks"])))
                msg, cls = ref_message(r, word, secret, history, g["warnfit"])
                self.assertEqual((sub["msg"], sub["cls"]), (msg, cls), (k, sub["word"]))
                self.assertEqual(sub["tally"], ref_tally(len(history), refused), k)
                self.assertEqual(sub["rows"], len(history))
                self.assertEqual(sub["disabled"], r["kind"] in ("won", "lost"))
                self.assertEqual(sub["pairs"], game.render(history, "pairs") if history else "(no guesses yet)")
                if r["kind"] == "played":
                    self.assertEqual(sub["value"], "")
                warned += msg.startswith("It does not fit")
            self.assertEqual(g["guesses"], [w for w, _ in history])
            for w, m in zip(g["guesses"], g["marks"]):
                self.assertIn(w, VALID_SET)
                self.assertEqual(m, "".join(map(str, game.clue(w, secret))))
            self.assertLessEqual(len(g["guesses"]), MAX_GUESSES)
            self.assertEqual(g["refused"], refused)
            refusals += refused
            if g["guesses"][-1] == secret:
                self.assertEqual(g["end"], "won")
                self.assertNotIn(secret, g["guesses"][:-1])
            else:
                self.assertEqual(g["end"], "lost")
                self.assertEqual(len(g["guesses"]), MAX_GUESSES)
            ends[g["end"]] += 1
            # After the game is over, a submit changes nothing.
            ad = g["after_done"]
            drop = ("word", "value")
            self.assertEqual({key: v for key, v in ad["after"].items() if key not in drop},
                             {key: v for key, v in ad["before"].items() if key not in drop})
            self.assertTrue(ad["after"]["disabled"])
            self.assertEqual(ad["state"]["history"], [[w, list(m)] for w, m in history])
            self.assertEqual(ad["state"]["refused"], refused)
        self.assertGreater(ends["won"], 0)
        self.assertGreater(ends["lost"], 0)
        self.assertGreater(warned, 0)
        self.assertGreater(refusals, 0)

    def test_give_up_and_new_word(self):
        gu = self.report["give_up"]
        g1 = gu["g1"]
        self.assertEqual(g1["rows"], 1)
        fit = gu["fit"]
        history = [(w, tuple(m)) for w, m in fit["history"]]
        v, p = len(Lexicon(VALID).fitting(history)), len(Lexicon(POOL).fitting(history))
        self.assertFalse(fit["hidden"])
        self.assertEqual(fit["fitline"], f"{v} valid word{'' if v == 1 else 's'} still fit{'s' if v == 1 else ''}; "
                                         f"{p} of them could be the secret.")
        out = [c for c in game.facts(history)["out"]]
        self.assertEqual(fit["outline"], ("Not in the word: " + " ".join(out)) if out else "")
        gave = gu["gaveUp"]
        self.assertTrue(gave["done"])
        self.assertTrue(gave["disabled"])
        self.assertEqual(gave["msg"], f"The word was {gave['secret']}.")
        self.assertEqual(len(gave["history"]), 1)
        after = gu["afterGiveUp"]
        self.assertEqual(after["msg"], gave["msg"])
        self.assertEqual(after["state"]["history"], gave["history"])
        self.assertEqual(gu["revealAgain"]["msg"], gave["msg"])
        fresh = gu["fresh"]
        self.assertEqual((fresh["history"], fresh["done"], fresh["refused"]), ([], False, 0))
        self.assertEqual((fresh["msg"], fresh["tally"], fresh["disabled"], fresh["value"]), ("", "", False, ""))
        self.assertIn(fresh["secret"], POOL)


class TestRepoRules(unittest.TestCase):
    def test_no_banned_names_in_the_new_files(self):
        for name in ("build_play.py", "test_play.py", os.path.join("play", "index.html")):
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
