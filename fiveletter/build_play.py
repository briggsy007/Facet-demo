"""Build fiveletter/play/index.html: the game as one page a person can play.

    python -I fiveletter/build_play.py           # write play/index.html
    python -I fiveletter/build_play.py --check   # fail if the committed page differs

The page holds the word lists and the rules in JavaScript and needs no
server: open the file in a browser. The rules in it are a port of game.py's
clue, fits and first_break; test_play.py checks the port against game.py
with Node, and plays whole games through the page's own handlers.

The page follows the standard rules. The secret word is drawn from
words/pool.txt. A person has six guesses. A guess must be a word of
words/valid.txt: the page refuses any other word, and a refused word does
not use a guess. A guess does not have to fit the marks so far. An option
says when a guess does not fit them; fitting them is good play, not a rule.

Standard library only.
"""

import argparse
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "play", "index.html")

LOGIC = r"""
// LOGIC-START (a port of game.py: clue, fits, first_break and the pairs board text; then one step of the standard rules)
const SIZE = 5;

function clue(guess, answer) {
  const marks = [0, 0, 0, 0, 0];
  const unused = {};
  for (let i = 0; i < SIZE; i++) {
    if (guess[i] === answer[i]) marks[i] = 2;
    else unused[answer[i]] = (unused[answer[i]] || 0) + 1;
  }
  for (let i = 0; i < SIZE; i++) {
    if (marks[i] !== 2 && (unused[guess[i]] || 0) > 0) {
      marks[i] = 1;
      unused[guess[i]] -= 1;
    }
  }
  return marks;
}

function sameMarks(a, b) {
  for (let i = 0; i < SIZE; i++) if (a[i] !== b[i]) return false;
  return true;
}

function fits(word, history) {
  for (const [guess, marks] of history) if (!sameMarks(clue(guess, word), marks)) return false;
  return true;
}

function count(text, c) {
  let n = 0;
  for (const x of text) if (x === c) n++;
  return n;
}

function reason(word, guess, marks, n) {
  const letters = [...new Set(guess)];
  for (const c of letters) {
    let seenZero = null;
    for (let i = 0; i < SIZE; i++) {
      if (guess[i] === c && marks[i] === 0 && seenZero === null) seenZero = i;
      else if (guess[i] === c && marks[i] === 1 && seenZero !== null) {
        return `no word fits guess ${n}: its marks put the ${c} of spot ${i + 1} in the word but not the ${c} of spot ${seenZero + 1}, and the earlier copy always counts first`;
      }
    }
  }
  for (let i = 0; i < SIZE; i++) {
    if (marks[i] === 2 && word[i] !== guess[i]) return `${guess[i]} must be in spot ${i + 1} (guess ${n})`;
  }
  const found = (c) => { let f = 0; for (let i = 0; i < SIZE; i++) if (guess[i] === c && marks[i] > 0) f++; return f; };
  for (const c of letters) {
    if (found(c) === 0 && word.includes(c)) return `the word has no ${c} (guess ${n})`;
  }
  for (let i = 0; i < SIZE; i++) {
    if (marks[i] !== 2 && word[i] === guess[i]) return `${guess[i]} cannot be in spot ${i + 1} (guess ${n})`;
  }
  for (const c of letters) {
    const f = found(c);
    let zero = false;
    for (let i = 0; i < SIZE; i++) if (guess[i] === c && marks[i] === 0) zero = true;
    const have = count(word, c);
    if (have < f) {
      if (f === 1) return `the word must contain ${c} (guess ${n})`;
      return `the word needs at least ${f} copies of ${c} (guess ${n})`;
    }
    if (zero && have > f) return `the word has exactly ${f} ${f === 1 ? "copy" : "copies"} of ${c} (guess ${n})`;
  }
  return `guess ${n} would get the marks ${clue(guess, word).join("")}`;
}

function firstBreak(word, history) {
  for (let k = 0; k < history.length; k++) {
    const [guess, marks] = history[k];
    if (!sameMarks(clue(guess, word), marks)) return [k, reason(word, guess, marks, k + 1)];
  }
  return null;
}

function renderPairs(history) {
  if (!history.length) return "(no guesses yet)";
  return history.map(([g, ms]) => [...g].map((c, i) => c + ms[i]).join("")).join(" ");
}

function lettersOut(history) {
  // Letters a guess shows are not in the word at all: every copy in that guess is marked 0.
  const out = [];
  for (const [guess, marks] of history) {
    for (const c of new Set(guess)) {
      let f = 0;
      for (let i = 0; i < SIZE; i++) if (guess[i] === c && marks[i] > 0) f++;
      if (f === 0 && !out.includes(c)) out.push(c);
    }
  }
  return out;
}

const MAX_GUESSES = 6;

function step(history, secret, word, valid) {
  // One submitted word under the standard rules. Does not change history.
  if (!/^[a-z]{5}$/.test(word)) return { kind: "shape", marks: null, broke: null };
  if (!valid.has(word)) return { kind: "refused", marks: null, broke: null };
  const broke = firstBreak(word, history);
  const marks = clue(word, secret);
  const n = history.length + 1;
  const kind = word === secret ? "won" : (n >= MAX_GUESSES ? "lost" : "played");
  return { kind, marks, broke };
}
// LOGIC-END
"""

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Five-letter word game</title>
<style>
  :root { --bg: #0d0d0d; --panel: #171717; --ink: #ffffff; --quiet: #b9b9b9; --rule: #2f2f2f; --blue: #5b8cff; --orange: #ff8a52; }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--ink); font: 17px/1.45 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
  main { max-width: 560px; margin: 0 auto; padding: 20px 16px 48px; }
  h1 { font-size: 22px; margin: 4px 0 2px; }
  p { margin: 8px 0; }
  .quiet { color: var(--quiet); }
  .panel { background: var(--panel); border: 1px solid var(--rule); border-radius: 10px; padding: 12px 14px; margin: 14px 0; }
  .key span { white-space: nowrap; margin-right: 14px; }
  .mark2 { color: var(--blue); } .mark1 { color: var(--orange); } .mark0 { color: var(--ink); }
  ol.log { list-style: none; margin: 0; padding: 0; }
  ol.log li { display: flex; align-items: flex-end; gap: 14px; padding: 8px 0; border-bottom: 1px solid var(--rule); }
  ol.log li:last-child { border-bottom: 0; }
  .num { color: var(--quiet); width: 2.2em; text-align: right; padding-bottom: 18px; }
  .word { display: flex; gap: 12px; }
  .cell { display: flex; flex-direction: column; align-items: center; min-width: 1.4em; }
  .cell .ch { font-size: 28px; line-height: 1.1; font-weight: 600; }
  .cell .bar { height: 5px; width: 100%; margin-top: 3px; border-radius: 3px; background: transparent; }
  .cell.m2 .bar { background: var(--blue); }
  .cell.m1 .bar { background: repeating-linear-gradient(90deg, var(--orange) 0 6px, transparent 6px 10px); }
  .cell .dg { font-size: 13px; margin-top: 2px; }
  .cell.m2 .ch, .cell.m2 .dg { color: var(--blue); }
  .cell.m1 .ch, .cell.m1 .dg { color: var(--orange); }
  .cell.m0 .ch, .cell.m0 .dg { color: var(--ink); }
  form { display: flex; gap: 10px; margin: 14px 0 6px; }
  input[type=text] { flex: 1; min-width: 0; font: inherit; font-size: 24px; letter-spacing: 0.25em; text-transform: lowercase; padding: 10px 12px; color: var(--ink); background: #000; border: 1px solid #555; border-radius: 8px; }
  input[type=text]:focus { outline: 2px solid var(--blue); outline-offset: 1px; }
  button { font: inherit; padding: 10px 16px; min-height: 44px; color: #000; background: var(--ink); border: 0; border-radius: 8px; font-weight: 600; }
  button.plain { color: var(--ink); background: transparent; border: 1px solid #555; font-weight: 400; }
  #msg { min-height: 1.5em; }
  #msg.bad { color: var(--orange); } #msg.good { color: var(--blue); }
  label { display: block; padding: 6px 0; }
  code { background: #000; border: 1px solid var(--rule); border-radius: 6px; padding: 2px 6px; word-break: break-all; }
  .row { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 10px; }
  details summary { cursor: pointer; padding: 4px 0; }
</style>
</head>
<body>
<main>
  <h1>Five-letter word game</h1>
  <p class="quiet">Find the secret word in six guesses.</p>

  <div class="panel key">
    <span class="mark2">2 &#9644; in that spot</span>
    <span class="mark1">1 &#9476; in the word, another spot</span>
    <span class="mark0">0 not in the word</span>
  </div>

  <div class="panel">
    <ol class="log" id="log"></ol>
    <p class="quiet" id="empty">(no guesses yet)</p>
  </div>

  <form id="form" autocomplete="off">
    <input type="text" id="guess" maxlength="5" inputmode="text" autocapitalize="none" autocorrect="off" spellcheck="false" aria-label="Your five-letter word" placeholder="word">
    <button type="submit">Play</button>
  </form>
  <p id="msg" role="status" aria-live="polite"></p>
  <p class="quiet" id="tally"></p>

  <div class="row">
    <button type="button" class="plain" id="new">New word</button>
    <button type="button" class="plain" id="reveal">Give up</button>
  </div>

  <div class="panel">
    <label><input type="checkbox" id="warnfit"> Tell me when a guess does not fit the marks so far</label>
    <label><input type="checkbox" id="showfit"> Show how many words still fit</label>
    <p class="quiet" id="fitline" hidden></p>
    <p class="quiet" id="outline" hidden></p>
  </div>

  <details class="panel">
    <summary>The rules</summary>
    <p>The secret is a common five-letter English word. You have six guesses.</p>
    <p>A guess must be a word in the list. The game refuses any other word, and a refused word does not use a guess.</p>
    <p>Each letter of each guess gets a mark. <span class="mark2">2</span>: the letter is in that spot. <span class="mark1">1</span>: the letter is in the word, in another spot. <span class="mark0">0</span>: the letter is not in the word, or the word has no more copies of it than the copies marked 2 or 1.</p>
    <p>A guess does not have to fit the marks so far. A word that fits could still be the secret, so fitting them is good play, not a rule.</p>
    <p>Example: the secret is globe. lunar gets 1 0 0 0 0 and olive gets 1 2 0 0 2. After those, close, slope and globe fit. whole does not: l must be in spot 2.</p>
  </details>

  <details class="panel">
    <summary>What a Model reads</summary>
    <p class="quiet">The same board, written the way a Model gets it: each letter followed by its mark.</p>
    <p><code id="pairs">(no guesses yet)</code></p>
  </details>

  <p class="quiet">__VALID_COUNT__ valid words, __POOL_COUNT__ possible secret words. Word lists: ENABLE and 12dicts, both public domain.</p>
</main>
<script>
"use strict";
const VALID = new Set("__VALID__".split(" "));
const POOL = "__POOL__".split(" ");
__LOGIC__
let secret = "", history = [], done = false, refused = 0;
const $ = (id) => document.getElementById(id);

function pick() {
  const a = new Uint32Array(1);
  crypto.getRandomValues(a);
  return POOL[a[0] % POOL.length];
}

function say(text, kind) { $("msg").textContent = text; $("msg").className = kind || ""; }

function draw() {
  const log = $("log");
  log.textContent = "";
  history.forEach(([g, ms], k) => {
    const li = document.createElement("li");
    li.setAttribute("aria-label", `Guess ${k + 1}: ${g}, marks ${ms.join(" ")}`);
    const num = document.createElement("span"); num.className = "num"; num.textContent = (k + 1) + "."; li.appendChild(num);
    const word = document.createElement("span"); word.className = "word";
    [...g].forEach((c, i) => {
      const cell = document.createElement("span"); cell.className = "cell m" + ms[i];
      const ch = document.createElement("span"); ch.className = "ch"; ch.textContent = c;
      const bar = document.createElement("span"); bar.className = "bar";
      const dg = document.createElement("span"); dg.className = "dg"; dg.textContent = ms[i];
      cell.append(ch, bar, dg); word.appendChild(cell);
    });
    li.appendChild(word); log.appendChild(li);
  });
  $("empty").hidden = history.length > 0;
  $("pairs").textContent = renderPairs(history);
  $("tally").textContent = (history.length || refused) ? `${history.length} of ${MAX_GUESSES} guesses used` + (refused ? `, ${refused} word${refused === 1 ? "" : "s"} refused` : "") : "";
  const show = $("showfit").checked;
  $("fitline").hidden = !show; $("outline").hidden = !show;
  if (show) {
    let v = 0, p = 0;
    for (const w of VALID) if (fits(w, history)) v++;
    for (const w of POOL) if (fits(w, history)) p++;
    $("fitline").textContent = `${v} valid word${v === 1 ? "" : "s"} still fit${v === 1 ? "s" : ""}; ${p} of them could be the secret.`;
    const out = lettersOut(history);
    $("outline").textContent = out.length ? "Not in the word: " + out.join(" ") : "";
  }
}

function start() {
  secret = pick(); history = []; done = false; refused = 0;
  $("guess").value = ""; $("guess").disabled = false;
  say("", ""); draw(); $("guess").focus();
}

$("form").addEventListener("submit", (e) => {
  e.preventDefault();
  if (done) return;
  const g = $("guess").value.trim().toLowerCase();
  const r = step(history, secret, g, VALID);
  if (r.kind === "shape") { say("Type five letters, a to z.", "bad"); return; }
  if (r.kind === "refused") { refused++; say(`"${g}" is not in the word list. It does not use a guess.`, "bad"); draw(); return; }
  history.push([g, r.marks]);
  const warn = $("warnfit").checked && r.broke ? `It does not fit the marks: ${r.broke[1]}. ` : "";
  if (r.kind === "won") {
    done = true; $("guess").disabled = true;
    say(`Found it: ${secret}, in ${history.length} guess${history.length === 1 ? "" : "es"}.`, "good");
  } else if (r.kind === "lost") {
    done = true; $("guess").disabled = true;
    say(warn + `Out of guesses. The word was ${secret}.`, warn ? "bad" : "");
  } else {
    $("guess").value = "";
    const left = MAX_GUESSES - history.length;
    say(warn + `${left} guess${left === 1 ? "" : "es"} left.`, warn ? "bad" : "");
  }
  draw();
});
$("new").addEventListener("click", start);
$("reveal").addEventListener("click", () => { if (!done) { done = true; $("guess").disabled = true; say(`The word was ${secret}.`, ""); } });
$("showfit").addEventListener("change", draw);
start();
</script>
</body>
</html>
"""


def read_words(name):
    with open(os.path.join(HERE, "words", name), encoding="utf-8") as f:
        return f.read().split()


def build():
    valid, pool = read_words("valid.txt"), read_words("pool.txt")
    if not set(pool) <= set(valid):
        raise SystemExit("pool.txt holds a word that is not in valid.txt")
    page = (PAGE.replace("__LOGIC__", LOGIC.strip())
            .replace("__VALID__", " ".join(valid)).replace("__POOL__", " ".join(pool))
            .replace("__VALID_COUNT__", f"{len(valid):,}").replace("__POOL_COUNT__", f"{len(pool):,}"))
    return page


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the playable page.")
    ap.add_argument("--check", action="store_true", help="fail if play/index.html differs from a fresh build")
    args = ap.parse_args(argv)
    page = build().encode("utf-8")
    if args.check:
        old = b""
        if os.path.exists(OUT):
            with open(OUT, "rb") as f:
                old = f.read()
        same = old == page
        print(f"{OUT} {'matches' if same else 'DIFFERS from'} a fresh build")
        return 0 if same else 1
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "wb") as f:
        f.write(page)
    print(f"wrote {OUT}: {len(page):,} bytes, sha256 {hashlib.sha256(page).hexdigest()[:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
