"""Render Lab Notebook entry 1, "Three small models, one word game".

    python video/render_entry1.py
    python video/render_entry1.py --stills-only

One command rebuilds video/out/entry1.mp4, video/out/entry1.srt and one PNG
still per scene in video/out/stills/entry1-*.png. It needs Pillow, ffmpeg on
PATH (not for --stills-only), and the three font files render.py pins.

Every number on screen is computed here, from the run records under
entries/01-five-letter-team/data/ and from the public code in fiveletter/:
wins are counted from each run's games.jsonl, the paired counts come from
fiveletter/compare_runs.py, the code yardsticks from games.yardstick(), and
the 880 single boards are rescored with train_local.score_outputs(), after
the entry's masking.py reads their masked strings back. Before
anything is written, each total is checked against EXPECTED below (the
numbers the entry states); any difference stops the render.

The board is drawn as a vertical log of guesses, one guess a line, with a
shape and a digit under each letter: a blue circle for 2 (right letter, right
spot), an orange diamond for 1 (in the word, another spot), a grey dash for 0
(not in the word). Colour is never the only signal.

Rendering is deterministic: the same inputs give the same frames. Drawing
helpers come from render.py (entry 0), unchanged.
"""

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image

sys.dont_write_bytecode = True   # importing the repo's code must not leave files behind

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
FIVE = REPO / "fiveletter"
DATA = REPO / "entries" / "01-five-letter-team" / "data"
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(FIVE))
sys.path.insert(2, str(DATA.parent))

import render as base  # noqa: E402  entry 0's renderer: fonts, Frame, captions
import compare_runs  # noqa: E402
import games  # noqa: E402
import masking  # noqa: E402  entries/01-five-letter-team/masking.py: reads masked strings back
import play_rows  # noqa: E402
import score as five_score  # noqa: E402  fiveletter/score.py, for its z
import train_local  # noqa: E402

W, H, FPS = base.W, base.H, base.FPS
WHITE, GREY, BLUE, ORANGE = base.WHITE, base.GREY, base.BLUE, base.ORANGE
PANEL, RULE = base.PANEL, base.RULE
TRACK_BG = base.TRACK_BG
HOLLOW = "#1a2a52"      # the fill of a hollow bar, as in entry 0
font, fmt = base.font, base.fmt
OUT, STILLS = base.OUT, base.STILLS

N_GAMES = 185          # the validation secret words, games.secrets_for("valid")
N_BOARDS = 880         # single boards of the word finder's validation set
HOLD_MIN = 2 * FPS + base.FADE   # a number on screen stays at least 2 s after its fade-in

# ---------------------------------------------------------------- what the entry states
# Runs, by folder name under data/runs/. Each holds games.jsonl (one record a game).
LONE, LONE_REF = "games-player", "games-player-referee"
SPLIT, SPLIT_CODE = "games-team-split11k", "games-gold-split11k"
GAMES, STRICT, FALLBACK = "games-team-games", "games-team-games-drill-strict", "games-team-games-fallback"
BASE_S1, BASE_S2, FBREF_S1 = "loop-base-s1", "loop-base-s2", "loop-fbref-s1"
LOOP_S1, LOOP_S2 = "loop-fbref-stuck12-s1", "loop-fbref-stuck12-s2"
REC_S1, REC_S2 = "rec-fbref-stuck12-s1", "rec-fbref-stuck12-s2"
F_PLAIN = "notes-finder-all-fallback"
F_LOOP = ("notes-finder-all-fbref-stuck12", "notes-finder-all-fbref-stuck12-r2",
          "notes-finder-all-fbref-stuck12-r3")
FACET_RUNS = (F_PLAIN,) + F_LOOP
FACET_DATE = None      # the day the Facet runs were played: read from data/runs.json

EXPECTED = {
    "wins": {LONE: 62, LONE_REF: 79, SPLIT: 118, SPLIT_CODE: 118, GAMES: 140, STRICT: 126,
             FALLBACK: 151, BASE_S1: 148, BASE_S2: 150, FBREF_S1: 150, LOOP_S1: 164, LOOP_S2: 163,
             REC_S1: 174, REC_S2: 178, F_PLAIN: 153, F_LOOP[0]: 171, F_LOOP[1]: 170, F_LOOP[2]: 173},
    # (run A, run B): (games only A won, games only B won)
    "pairs": {(LONE, LONE_REF): (4, 21), (SPLIT, SPLIT_CODE): (3, 3), (SPLIT, GAMES): (17, 39),
              (GAMES, STRICT): (30, 16), (GAMES, FALLBACK): (0, 11), (BASE_S1, FBREF_S1): (0, 2),
              (FBREF_S1, LOOP_S1): (2, 16), (LOOP_S1, REC_S1): (6, 16), (LOOP_S2, REC_S2): (3, 18),
              (BASE_S1, BASE_S2): (13, 15), (F_PLAIN, F_LOOP[0]): (4, 22),
              (F_LOOP[0], F_LOOP[1]): (9, 8), (F_LOOP[0], F_LOOP[2]): (10, 12),
              (F_LOOP[1], F_LOOP[2]): (5, 8)},
    "yardstick": {"solver": 185, "random_fit_pool": 181, "random_fit_valid": 174},
    # the word finder alone, boards with at least one valid word, of 880
    "boards": {"facet-pass1": 611, "facet-pass2": 611, "facet-pass3": 615, "finder-weights-laptop-bf16": 616,
               "laptop-seed7": 643, "laptop-seed8": 622, "laptop-seed9": 638, "laptop-on-facet-rows": 641},
    # the three laptop training seeds, paired: how many pairs differ at p < 0.05, and that pair's p
    "seed_pairs": {"below_05": 1, "p": "0.038"},
    "replay": {"secret": "tepid", "guesses": 4, "calls": {"reader": 4, "proposer": 4, "referee": 7},
               "seconds": "10.3"},
    "calls_per_game_r1": "23.7",
    "extra_calls_r1": (42, 1100),       # extra finder calls (7 to 18) that gave a word the referee passed
    "lost_every_run": ("might", "gizmo"),   # in secret order
    "stop": {"secret": "gizmo", "turns": [4, 5, 6], "finder_calls": 18, "near": ["gidmo", "gimmo"],
             "words_r1": 38},
    # validation secrets that are answers in the rows fiveletter-finder trained on (of 9,408 rows),
    # and in the laptop recipe's rows that play_rows.py rebuilds (of 10,000)
    "answers_overlap": {"finder": (185, 185, 9408), "laptop": (185, 185, 10000)},
    "facet_date": "2026-12-15",
}
# rows of fiveletter-finder's training run, and of our laptop recipe (both checked in check_overlap)
FINDER_ROWS, LAPTOP_ROWS = EXPECTED["answers_overlap"]["finder"][2], EXPECTED["answers_overlap"]["laptop"][2]
ON_FACET = {"reader": "fiveletter-notes", "proposer": "fiveletter-finder", "referee": "fiveletter-referee"}


# ---------------------------------------------------------------- inputs

def run_path(name):
    return DATA / "runs" / name


def rel(p):
    p = Path(p).resolve()
    return p.relative_to(REPO).as_posix() if p.is_relative_to(REPO) else p.name


def load_runs():
    """Every run's game records, checked: 185 games on the validation secrets in their fixed order."""
    order = games.secrets_for("valid")
    if len(order) != N_GAMES:
        sys.exit(f"games.secrets_for('valid') gives {len(order)} secrets, expected {N_GAMES}")
    runs = {}
    for name, want in EXPECTED["wins"].items():
        p = run_path(name)
        if not (p / "games.jsonl").is_file():
            sys.exit(f"missing {rel(p / 'games.jsonl')}")
        recs = compare_runs.read_games(str(p))
        if [r["secret"] for r in recs] != order:
            sys.exit(f"{rel(p)}: its games are not the {N_GAMES} validation secrets in order")
        wins = sum(1 for r in recs if r["won"])
        if wins != want:
            sys.exit(f"{rel(p)}: {wins} games won, the entry states {want}")
        summ = p / "summary.json"
        if summ.is_file():
            s = json.loads(summ.read_text(encoding="utf-8"))
            if s.get("wins") != wins or s.get("games") != N_GAMES:
                sys.exit(f"{rel(summ)} says {s.get('wins')} of {s.get('games')}, games.jsonl {wins} of {N_GAMES}")
            # summary.json keeps the interval to 4 places; the video rounds the exact bounds once.
            if any(abs(a - b) > 0.00006 for a, b in zip(wilson(wins, N_GAMES), s.get("wilson95") or [9, 9])):
                sys.exit(f"{rel(summ)}: wilson95 {s.get('wilson95')} differs from {wilson(wins, N_GAMES)}")
        runs[name] = recs
    global FACET_DATE
    manifest = {m["run"]: m for m in json.loads((DATA / "runs.json").read_text(encoding="utf-8"))["runs"]}
    for name in FACET_RUNS:
        fj = run_path(name) / "facet.json"
        on = json.loads(fj.read_text(encoding="utf-8")).get("on_facet")
        if on != ON_FACET or manifest[name].get("served_by_facet") != ON_FACET:
            sys.exit(f"{rel(fj)} and data/runs.json name {on}, expected {ON_FACET}")
    dates = {manifest[name]["played"] for name in FACET_RUNS}
    if dates != {EXPECTED["facet_date"]}:
        sys.exit(f"data/runs.json dates the Facet runs {sorted(dates)}, the entry states {EXPECTED['facet_date']}")
    FACET_DATE = EXPECTED["facet_date"]
    return runs


def load_pairs(runs):
    pairs = {}
    for (a, b), want in EXPECTED["pairs"].items():
        c = compare_runs.compare(runs[a], runs[b])
        if (c["only_a"], c["only_b"]) != want:
            sys.exit(f"{a} vs {b}: only A won {c['only_a']}, only B won {c['only_b']}; the entry states {want}")
        pairs[(a, b)] = c
    return pairs


def load_yardstick():
    y = games.yardstick(games.secrets_for("valid"))
    got = {k: y[k]["wins"] for k in EXPECTED["yardstick"]}
    if got != EXPECTED["yardstick"]:
        sys.exit(f"games.yardstick() gives {got}, the entry states {EXPECTED['yardstick']}")
    return got


def load_boards():
    """The word finder's lists on the 880 boards, rescored row by row with train_local's own scorer."""
    rows = {r["id"]: r for r in train_local.read_rows("proposer", "valid")}
    rules = masking.Rules()
    facts, ids0 = {}, None
    for arm, want in EXPECTED["boards"].items():
        p = DATA / "boards880" / f"{arm}.jsonl"
        if not p.is_file():
            sys.exit(f"missing {rel(p)}")
        preds = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        ids = [x["id"] for x in preds]
        if len(ids) != N_BOARDS or len(set(ids)) != N_BOARDS or (ids0 is not None and ids != ids0):
            sys.exit(f"{rel(p)}: not the same {N_BOARDS} boards in the same order as the other arms")
        ids0 = ids
        rs = [rows[i] for i in ids]
        outs = [masking.unmask(x["output"], rules) for x in preds]   # tokens read back before scoring
        per = [bool(train_local.score_outputs("proposer", "notes-list-random-spelled", [r], [o])
                    ["recall"]["boards_with_valid"]) for r, o in zip(rs, outs)]
        whole = train_local.score_outputs("proposer", "notes-list-random-spelled", rs, outs)
        total = whole["recall"]["boards_with_valid"]
        if sum(per) != total or total != want:
            sys.exit(f"{rel(p)}: {total} boards with a valid word ({sum(per)} row by row), the entry states {want}")
        facts[arm] = per
    return facts


def board_p(facts, a, b):
    x, y = facts[a], facts[b]
    return compare_runs.sign_test(sum(i and not j for i, j in zip(x, y)), sum(j and not i for i, j in zip(x, y)))


def check_overlap():
    """How many validation secrets are answers in word-finder training rows.

    fiveletter-finder's own rows, from the counts in data/finder_training_answers.json; and the
    laptop recipe's rows, rebuilt here by play_rows.py, where no validation secret is a game's secret.
    """
    secrets = games.secrets_for("valid")
    fta = json.loads((DATA / "finder_training_answers.json").read_text(encoding="utf-8"))
    counts = fta["rows_listing_word"]
    finder = (sum(1 for s in secrets if counts.get(s, 0) > 0), len(secrets), fta["training_rows"])
    rows = play_rows.mix_rows("games+recover", 10000)
    rows = rows[0] if isinstance(rows, tuple) else rows
    answers = {w for r in rows for w in (r.get("random") or [])}
    as_secret = {r.get("secret") for r in rows} & set(secrets)
    laptop = (len(set(secrets) & answers), len(secrets), len(rows))
    got = {"finder": finder, "laptop": laptop}
    if got != EXPECTED["answers_overlap"] or as_secret:
        sys.exit(f"overlap {got}, {len(as_secret)} validation secrets were training secrets; "
                 f"the entry states {EXPECTED['answers_overlap']} and 0")
    return finder


def calls_of(rec):
    return sum(rec["calls_by_model"].values())


def pick_replay(recs):
    """By a stated rule: the first won game, in run order, where the referee failed a word."""
    for i, r in enumerate(recs):
        if r["won"] and any(o["accepted"] and o["passed"] is False for t in r["turns"] for o in t["offers"]):
            return i, r
    sys.exit("no won game where the referee failed a word")


def pick_stop(runs):
    """The secret lost in every Facet run with the loop, each time after the fallback."""
    lost = [s for s in games.secrets_for("valid")
            if all(not r["won"] for name in F_LOOP for r in runs[name] if r["secret"] == s)]
    if tuple(lost) != EXPECTED["lost_every_run"]:
        sys.exit(f"secrets lost in every run: {lost}, the entry states {EXPECTED['lost_every_run']}")
    same = [s for s in lost if all(r["failure"] == "lost_after_fallback"
                                   for name in F_LOOP for r in runs[name] if r["secret"] == s)]
    want = EXPECTED["stop"]
    if same != [want["secret"]]:
        sys.exit(f"lost every time after the fallback: {same}, expected [{want['secret']!r}]")
    secret = same[0]
    games_ = [next(r for r in runs[name] if r["secret"] == secret) for name in F_LOOP]
    turns_one = [[t["turn"] for t in g["turns"] if t["fit_valid"] == 1] for g in games_]
    for g, tt in zip(games_, turns_one):
        if tt != want["turns"]:
            sys.exit(f"{secret}: one valid word fits on turns {tt}, expected {want['turns']}")
        for t in g["turns"]:
            if t["turn"] in tt:
                n = sum(1 for c in t["calls"] if c["task"] == "proposer")
                if n != want["finder_calls"] or t["notes_exact"] or t["how"] == "passed" or \
                        any(c.get("wrote_secret") for c in t["calls"]):
                    sys.exit(f"{secret} turn {t['turn']}: {n} finder calls, notes exact {t['notes_exact']}, "
                             f"played by {t['how']}; the entry states otherwise")
    words = []
    for t in games_[0]["turns"]:
        if t["turn"] in want["turns"]:
            for c in t["calls"]:
                if c["task"] == "proposer":
                    words += [w for w in c["words"] if w not in words]
    near = [w for w in words if sum(a == b for a, b in zip(w, secret)) == 4]
    if near != want["near"] or len(words) != want["words_r1"]:
        sys.exit(f"{secret}: {len(words)} words in run 1, {near} with 4 of 5 letters in place; "
                 f"expected {want['words_r1']} and {want['near']}")
    return secret, games_, near, len(words)


def extra_calls(recs, first=7):
    """Finder calls past the first six on a turn, and how many gave a word the referee passed."""
    n = ok = 0
    for r in recs:
        for t in r["turns"]:
            for c in t["calls"]:
                if c["task"] == "proposer" and c["n"] >= first:
                    n += 1
                    ok += bool(c.get("passed_word"))
    return ok, n


def wilson(k, n, z=five_score.Z95):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def pct(iv):
    return f"{iv[0] * 100:.1f} to {iv[1] * 100:.1f}%"


def fmt_p(p):
    if p >= 0.995:
        return "1.0"
    if p < 0.0001:
        return "< 0.0001"
    return f"{p:.2g}"


# ---------------------------------------------------------------- drawing

class Frame(base.Frame):
    """render.py's Frame, plus a check that no two pieces of text overlap."""

    def __init__(self):
        super().__init__()
        self.boxes = []

    def text(self, x, y, s, f, fill=WHITE, anchor="la", box=None, cap=True):
        bx = super().text(x, y, s, f, fill, anchor, box, cap)
        for o, other in self.boxes:
            if bx[0] < o[2] - 1 and o[0] < bx[2] - 1 and bx[1] < o[3] - 1 and o[1] < bx[3] - 1:
                raise base.Overflow(f"{s!r} overlaps {other!r}")
        self.boxes.append((bx, s))
        return bx

    def ring(self, cx, cy, size, color, width=3):
        h = size / 2
        self.d.ellipse(self._s(cx - h, cy - h, cx + h, cy + h), outline=color, width=round(width * base.SS))


SERIES = "LAB NOTEBOOK · ENTRY 1 · THREE SMALL MODELS, ONE WORD GAME"


def header(fr, cap=False):
    base.header(fr, SERIES, cap=cap)


def series_marker(fr, kind, cx, cy, size=22):
    """Blue circle: the team on Facet. Hollow blue circle: a laptop run. Grey triangle: code, no Model."""
    if kind == "facet":
        fr.marker("circle", cx, cy, size, BLUE)
    elif kind == "laptop":
        fr.ring(cx, cy, size - 2, BLUE)
    else:
        fr.marker("triangle", cx, cy, size, GREY)


def mark_marker(fr, m, cx, cy):
    """The shape under a letter: 2 a blue circle, 1 an orange diamond, 0 a grey dash."""
    if m == "2":
        fr.marker("circle", cx, cy, 15, BLUE)
    elif m == "1":
        fr.marker("diamond", cx, cy, 18, ORANGE)
    else:
        fr.rect(cx - 8, cy - 2, cx + 8, cy + 2, GREY, r=1)


def guess_log(fr, x0, y0, guesses, box, row_h=62):
    """The board as a vertical log: the guess number, its letters, a shape under each, its digits."""
    lab = font("mono", 22)
    for i, (word, marks) in enumerate(guesses):
        y = y0 + i * row_h
        fr.text(x0, y + 6, str(i + 1), font("mono", 24), GREY, box=box, cap=False)
        for j, (ch, m) in enumerate(zip(word, marks)):
            cx = x0 + 60 + j * 44
            fr.text(cx, y, ch, font("mono", 34, 500), WHITE, anchor="ma", box=box, cap=False)
            mark_marker(fr, m, cx, y + 46)
        fr.text(x0 + 60 + 5 * 44, y + 8, marks, lab, GREY, box=box, cap=False)
        fr.cap.append(f"Guess {i + 1}: {word}, marks {marks}.")


def legend(fr, x0, y0, box):
    g = font("geist", 22)
    for i, (m, s) in enumerate((("2", "2: right letter, right spot"), ("1", "1: in the word, another spot"),
                                ("0", "0: not in the word"))):
        y = y0 + i * 32
        mark_marker(fr, m, x0 + 9, y + 13)
        fr.text(x0 + 30, y, s, g, GREY, box=box, cap=False)
    fr.cap.append("Marks: 2, right letter, right spot. 1, in the word, another spot. 0, not in the word.")


def bars(fr, x0, x1, cy, values, scale, kind, track):
    """One bar, or a stack of thin bars for several runs, on one scale."""
    fr.rect(x0, cy - 11, x1, cy + 11, track, r=4)
    color = GREY if kind == "code" else BLUE
    hs = [(cy - 10, cy + 10)] if len(values) == 1 else \
        [(cy - 11 + i * 8, cy - 11 + i * 8 + 6) for i in range(len(values))]
    for v, (a, b) in zip(values, hs):
        w = (x1 - x0) * v / scale
        if kind == "laptop":
            fr.rect(x0, a, x0 + w, b, HOLLOW, r=3, outline=BLUE, width=2 if len(values) == 1 else 1)
        else:
            fr.rect(x0, a, x0 + w, b, color, r=3)


def bar_table(fr, y0, rows, row_h, scale, metric, unit, first, bar_x0=600, count_w=300):
    """Rows of name, sub-line, bar(s) and count(s), all bars on one scale."""
    name_x, count_r = 56, W - 56
    bar_x1 = count_r - count_w
    lab = font("mono", 22)
    fr.text(name_x, y0, first, lab, GREY, cap=False)
    fr.text(bar_x0, y0, metric, lab, GREY, cap=False)
    y = y0 + 36
    for r in rows:
        fr.line(56, y, W - 56, y, RULE)
        cy = y + row_h / 2
        series_marker(fr, r["kind"], name_x + 11, cy - 14)
        nb = (56, y, bar_x0 - 16, y + row_h)
        fr.text(name_x + 36, cy - 28, r["name"], font("geist", 26, 600), box=nb, cap=False)
        fr.text(name_x + 36, cy + 4, r["sub"], font("mono", 22), GREY, box=nb, cap=False)
        bars(fr, bar_x0, bar_x1, cy, r["values"], scale, r["kind"], TRACK_BG)
        fr.text(count_r, cy, " · ".join(fmt(v) for v in r["values"]), font("mono", 32, 500), anchor="rm",
                cap=False)
        fr.cap.append(f"{r['name']}, {r['sub']}: {', '.join(fmt(v) for v in r['values'])} {unit}.")
        y += row_h
    fr.line(56, y, W - 56, y, RULE)
    return y


# ---------------------------------------------------------------- scenes

def scene_card(runs, yard, overlap):
    fr = Frame()
    header(fr, cap=True)
    fr.text(56, 86, "Our five-letter word game, played whole", font("fraunces", 48, 500))
    fr.para(56, 150, f"{N_GAMES} validation secret words, six guesses a game. Three Qwen3.5 0.8B Models, one "
            "training run each on rows our code wrote, with a small loop in plain code.", font("geist", 24),
            W - 112, 32, GREY)
    loop = [sum(r["won"] for r in runs[n]) for n in F_LOOP]
    plain = sum(r["won"] for r in runs[F_PLAIN])
    lone = sum(r["won"] for r in runs[LONE])
    rows = [dict(kind="facet", name="Three Models on Facet, with the loop", sub=f"3 runs, {FACET_DATE}",
                 values=loop),
            dict(kind="facet", name="The same three, no extra tries", sub=f"1 run, {FACET_DATE}", values=[plain]),
            dict(kind="laptop", name="One Model alone, laptop", sub="other rows; not a matched control",
                 values=[lone]),
            dict(kind="code", name="Code: a random valid word that fits", sub="no Model; one draw",
                 values=[yard["random_fit_valid"]])]
    y = bar_table(fr, 218, rows, 64, N_GAMES, f"GAMES WON, OF {N_GAMES}", f"games won of {N_GAMES}", "PLAYER")
    ivs = ", ".join(pct(wilson(k, N_GAMES)) for k in loop)
    y = fr.para(56, y + 18, f"95% intervals: with the loop {ivs}; no extra tries {pct(wilson(plain, N_GAMES))}; "
                f"alone {pct(wilson(lone, N_GAMES))}; code {pct(wilson(yard['random_fit_valid'], N_GAMES))}.",
                font("geist", 22), W - 112, 30, GREY)
    fr.text(56, y + 6, f"All {overlap[0]} secret words are also answers in the word finder's training rows; only "
            "the boards were kept out.", font("geist", 22, 500))
    fr.text(56, y + 38, "Not pre-registered: the headline and the loop came after the first results.",
            font("geist", 22), GREY)
    return fr


def offer_lines(o, guesses):
    """What happened to one word the word finder offered: a short status and why."""
    if not o["accepted"]:
        return "REFUSED", "Not in the game's word list. No guess used."
    if o["passed"]:
        if not o["referee"]:
            return "PLAYED", "The first guess: nothing to check yet."
        n = len(o["referee"])
        return "PASSES", f"The referee checks it against {n} earlier guess{'es' if n > 1 else ''}. Played."
    for chk in o["referee"]:
        word, marks = guesses[chk["guess"] - 1]
        if chk["said"] != marks:
            return "FAILS", (f"The referee: if it were the secret, guess {chk['guess']}, {word}, would get "
                             f"{chk['said']}. The board shows {marks}.")
    sys.exit(f"offer {o['word']} failed with no differing check")


def replay_states(rec):
    """(kind, turn index, offers shown, frames). The first turn with a failed word plays slowly."""
    feature = next(i for i, t in enumerate(rec["turns"])
                   if any(o["passed"] is False or not o["accepted"] for o in t["offers"]))
    states = [("intro", -1, 0, 90)]
    for i, t in enumerate(rec["turns"]):
        k = len(t["offers"])
        if i == feature:
            states += [("turn", i, j, 48 if j < k else HOLD_MIN) for j in range(k + 1)]
        else:
            states.append(("turn", i, k, HOLD_MIN))
    states.append(("done", len(rec["turns"]) - 1, 0, HOLD_MIN + 12))
    return states, feature


def board_last(fr):
    """Caption the board's log and legend after the rest, so a cue reads in the order things happen."""
    board = [c for c in fr.cap if c.startswith(("Guess ", "Marks:", "(no guesses"))]
    fr.cap = [c for c in fr.cap if c not in board] + board
    return fr


def scene_replay(rec, idx, state, calls_per_game):
    return board_last(_scene_replay(rec, idx, state, calls_per_game))


def _scene_replay(rec, idx, state, calls_per_game):
    kind, ti, shown, _ = state
    fr = Frame()
    header(fr)
    L = (56, 92, 540, 676)
    fr.rect(*L, PANEL, r=12)
    fr.text(L[0] + 28, L[1] + 22, f"Game {idx + 1} of {N_GAMES}: {rec['secret']}", font("fraunces", 34, 500),
            box=L)
    fr.para(L[0] + 28, L[1] + 72, f"Run 1 on Facet, {FACET_DATE}. The first game won after the referee "
            "failed a word.", font("geist", 22), L[2] - L[0] - 56, 28, GREY, box=L)
    played = ti + 1 if kind == "done" or (kind == "turn" and shown == len(rec["turns"][ti]["offers"])) else ti
    guesses = [tuple(g) for g in rec["guesses"]]
    if kind == "intro":
        played = 0
    if played:
        guess_log(fr, L[0] + 28, L[1] + 146, guesses[:played], L)
    else:
        fr.text(L[0] + 28, L[1] + 146, "(no guesses yet)", font("mono", 24), GREY, box=L)
    legend(fr, L[0] + 28, L[3] - 124, L)

    R = (572, 92, W - 56, 676)
    rw = R[2] - R[0]
    lab, g = font("mono", 22), font("geist", 22)
    if kind == "intro":
        fr.para(R[0], R[1] + 4, "One move, three Models.", font("fraunces", 40, 500), rw, 48, box=R)
        y = fr.para(R[0], R[1] + 76, "The Reader turns the board into notes. The word finder lists words "
                    "that might fit. The referee checks a word against each earlier guess.", g, rw, 30, GREY,
                    box=R)
        y = fr.para(R[0], y + 14, "Plain code runs the loop around them, and the game refuses a word that "
                    "is not in its list without using a guess.", g, rw, 30, GREY, box=R)
        fr.para(R[0], y + 14, "Replayed from the run's records, one turn at a time.", g, rw, 30, GREY, box=R)
        return fr
    if kind == "done":
        c = rec["calls_by_model"]
        fr.para(R[0], R[1] + 4, f"Won in {rec['guesses_used']} guesses.", font("fraunces", 40, 500), rw, 48,
                box=R)
        y = fr.para(R[0], R[1] + 76, f"{calls_of(rec)} Model calls: Reader {c['reader']}, word finder "
                    f"{c['proposer']}, referee {c['referee']}.", font("geist", 26, 500), rw, 34, box=R)
        y = fr.para(R[0], y + 14, f"The game took {rec['seconds']:.1f} seconds on Facet.", g, rw, 30, GREY,
                    box=R)
        fr.para(R[0], y + 14, f"Over all {N_GAMES} games of run 1: {calls_per_game} Model calls a game.", g, rw,
                30, GREY, box=R)
        return fr

    t = rec["turns"][ti]
    fr.text(R[0], R[1] + 4, f"Turn {t['turn']}", font("fraunces", 36, 500), box=R, cap=False)
    y = R[1] + 64
    fr.text(R[0], y, f"READER · {ON_FACET['reader']}", lab, GREY, box=R, cap=False)
    y = fr.para(R[0], y + 32, t["notes"], font("mono", 22), rw, 28, box=R)
    fr.cap[-1] = f"Turn {t['turn']}. Reader, {ON_FACET['reader']}, writes the notes: {t['notes']}"
    y += 12
    words = []
    for c in t["calls"]:
        if c["task"] == "proposer":
            words += [w for w in c["words"] if w not in words]
    fr.text(R[0], y, f"WORD FINDER · {ON_FACET['proposer']}", lab, GREY, box=R, cap=False)
    shown_words = fr.fit(" ".join(words), font("mono", 24, 500), rw)
    fr.text(R[0], y + 32, shown_words, font("mono", 24, 500), box=R, cap=False)
    fr.cap.append(f"Word finder, {ON_FACET['proposer']}, lists: {', '.join(words)}.")
    y += 80
    if shown:
        fr.text(R[0], y, f"THE GAME AND THE REFEREE · {ON_FACET['referee']}", lab, GREY, box=R, cap=False)
        y += 34
        for o in t["offers"][:shown]:
            status, why = offer_lines(o, guesses)
            fr.text(R[0], y, o["word"], font("mono", 26, 500), box=R, cap=False)
            fr.text(R[0] + 110, y + 3, status, font("mono", 22, 500), WHITE if status != "REFUSED" else GREY,
                    box=R, cap=False)
            y = fr.para(R[0] + 110, y + 34, why, g, rw - 110, 28, GREY, box=R)
            fr.cap[-1] = f"{o['word']}: {status.lower()}. {why}"
            y += 8
    return fr


CHANGES = [
    # label, run A, run B, matched pair
    ("Add a referee to one Model", LONE, LONE_REF, True),
    ("Split into Reader, finder, referee", LONE_REF, SPLIT, False),
    ("Code writes the notes, not the Reader", SPLIT, SPLIT_CODE, True),
    ("Finder trained on whole games", SPLIT, GAMES, True),
    ("Finder drilled on strict rows (dropped)", GAMES, STRICT, True),
    ("Fallback on a stuck turn", GAMES, FALLBACK, True),
    ("Referee checks the fallback (seed 1)", BASE_S1, FBREF_S1, True),
    ("Up to 12 more finder calls (seed 1)", FBREF_S1, LOOP_S1, True),
    ("Recovery rows (seed 1)", LOOP_S1, REC_S1, True),
    ("Recovery rows (seed 2)", LOOP_S2, REC_S2, True),
]
CH_START, CH_STEP, CH_HOLD = 45, 30, 126


def scene_changes(runs, pairs, shown):
    fr = Frame()
    header(fr)
    fr.text(56, 86, "One change at a time", font("fraunces", 48, 500))
    fr.para(56, 150, f"Laptop runs. Each row changes one thing; its two runs are paired game by game on the same "
            f"{N_GAMES} secret words, with the same sampling seed or none. p: exact two-sided sign test on the games only one run "
            "won.", font("geist", 22), W - 112, 30, GREY)
    lab = font("mono", 22)
    y0, row_h = 216, 38
    won_r, mid, half, p_r = 736, 920, 120, W - 56
    most = max(max(pairs[(a, b)]["only_a"], pairs[(a, b)]["only_b"]) for _, a, b, m in CHANGES if m)
    fr.text(56, y0, "CHANGE", lab, GREY, cap=False)
    fr.text(won_r, y0, "GAMES WON", lab, GREY, anchor="ra", cap=False)
    fr.marker("diamond", mid - 102, y0 + 11, 16, ORANGE)
    fr.text(mid - 12, y0, "LOST", lab, GREY, anchor="ra", cap=False)
    fr.text(mid + 12, y0, "GAINED", lab, GREY, cap=False)
    fr.marker("circle", mid + 112, y0 + 11, 15, BLUE)
    fr.text(p_r, y0, "p", lab, GREY, anchor="ra", cap=False)
    y = y0 + 34
    for i, (label, a, b, matched) in enumerate(CHANGES):
        fr.line(56, y, W - 56, y, RULE)
        if i < shown:
            cy = y + row_h / 2
            wa, wb = (sum(r["won"] for r in runs[n]) for n in (a, b))
            fr.text(56, cy, label, font("geist", 24, 500), anchor="lm", cap=False)
            fr.text(won_r, cy, f"{wa} to {wb}", font("mono", 24, 500), anchor="rm", cap=False)
            if matched:
                c = pairs[(a, b)]
                lost, gained = c["only_a"], c["only_b"]
                lw, gw = half * lost / most, half * gained / most
                fr.line(mid, cy - 14, mid, cy + 14, GREY, 1.5)
                if lost:
                    fr.rect(mid - 4 - lw, cy - 8, mid - 4, cy + 8, ORANGE, r=3)
                if gained:
                    fr.rect(mid + 4, cy - 8, mid + 4 + gw, cy + 8, BLUE, r=3)
                fr.text(mid - 12 - lw, cy, f"-{lost}" if lost else "0", font("mono", 22, 500), anchor="rm",
                        cap=False)
                fr.text(mid + 12 + gw, cy, f"+{gained}" if gained else "0", font("mono", 22, 500), anchor="lm",
                        cap=False)
                fr.text(p_r, cy, fmt_p(c["sign_test_p"]), font("mono", 22), anchor="rm", cap=False)
                fr.cap.append(f"{label}: {wa} to {wb} games won; gained {gained}, lost {lost}, "
                              f"p {fmt_p(c['sign_test_p'])}.")
            else:
                fr.text(mid - half - 40, cy, "other Models and rows: not a matched pair", font("geist", 22), GREY,
                        anchor="lm", cap=False)
                fr.cap.append(f"{label}: {wa} to {wb} games won; other Models and rows, not a matched pair.")
        y += row_h
    fr.line(56, y, W - 56, y, RULE)
    if shown < len(CHANGES):
        return fr
    noise = pairs[(BASE_S1, BASE_S2)]   # shown with the full table, so it holds as long
    wa, wb = (sum(r["won"] for r in runs[n]) for n in (BASE_S1, BASE_S2))
    fr.text(56, y + 14, f"Noise: one setup on two seeds won {wa} and {wb}, with {noise['only_a']} and "
            f"{noise['only_b']} games won by one only (p {fmt_p(noise['sign_test_p'])}).", font("geist", 22), GREY)
    return fr


def scene_facet(runs, pairs, yard):
    fr = Frame()
    header(fr)
    fr.text(56, 86, "The same team on Facet, beside code", font("fraunces", 48, 500))
    fr.para(56, 150, f"{', '.join(ON_FACET[k] for k in ('reader', 'proposer', 'referee'))}: v1 each, served by "
            f"Facet. {N_GAMES} games a run, {FACET_DATE}.", font("geist", 22), W - 112, 30, GREY)
    loop = [sum(r["won"] for r in runs[n]) for n in F_LOOP]
    plain = sum(r["won"] for r in runs[F_PLAIN])
    rows = [dict(kind="facet", name="With the loop", sub="3 identical runs", values=loop),
            dict(kind="facet", name="No extra tries", sub="1 run", values=[plain]),
            dict(kind="code", name="Our solver", sub="code, no Model", values=[yard["solver"]]),
            dict(kind="code", name="A random common word that fits", sub="code; one draw",
                 values=[yard["random_fit_pool"]]),
            dict(kind="code", name="A random valid word that fits", sub="code; one draw",
                 values=[yard["random_fit_valid"]])]
    y = bar_table(fr, 206, rows, 62, N_GAMES, f"GAMES WON, OF {N_GAMES}", f"games won of {N_GAMES}", "PLAYER")
    flips = [pairs[(a, b)]["only_a"] + pairs[(a, b)]["only_b"]
             for a, b in ((F_LOOP[0], F_LOOP[1]), (F_LOOP[0], F_LOOP[2]), (F_LOOP[1], F_LOOP[2]))]
    pl = pairs[(F_PLAIN, F_LOOP[0])]
    fr.text(56, y + 18, f"Identical runs disagree on {flips[0]}, {flips[1]} and {flips[2]} games: Facet's answers "
            "do not repeat exactly.", font("geist", 22, 500))
    fr.text(56, y + 50, f"The loop against no extra tries, run 1: gained {pl['only_b']}, lost {pl['only_a']} "
            f"(p {fmt_p(pl['sign_test_p'])}).", font("geist", 22), GREY)
    fr.text(56, y + 82, "Code players read the word list; no Model does.", font("geist", 22), GREY)
    return fr


def scene_weights(facts):
    fr = Frame()
    header(fr)
    fr.text(56, 86, "Same weights, no measurable difference", font("fraunces", 48, 500))
    fr.para(56, 150, f"The word finder alone on {N_BOARDS} single boards, one turn each, temperature 0. "
            "Counted: boards where its list holds a real word that fits.", font("geist", 22), W - 112, 30, GREY)
    tot = {k: sum(v) for k, v in facts.items()}
    rows = [dict(kind="facet", name="Served by Facet", sub="3 passes",
                 values=[tot[f"facet-pass{i}"] for i in (1, 2, 3)]),
            dict(kind="laptop", name="The same weights, laptop GPU", sub="exported, bf16",
                 values=[tot["finder-weights-laptop-bf16"]]),
            dict(kind="laptop", name=f"Our laptop recipe, our {fmt(LAPTOP_ROWS)} rows", sub="3 training seeds",
                 values=[tot[f"laptop-seed{s}"] for s in (7, 8, 9)]),
            dict(kind="laptop", name=f"Laptop recipe on Facet's {fmt(FINDER_ROWS)} rows", sub="1 training run",
                 values=[tot["laptop-on-facet-rows"]])]
    y = bar_table(fr, 220, rows, 62, N_BOARDS, f"BOARDS WITH A VALID WORD, OF {N_BOARDS}",
                  f"boards of {N_BOARDS}", "WORD FINDER")
    same = [board_p(facts, "finder-weights-laptop-bf16", f"facet-pass{i}") for i in (1, 2, 3)]
    seed_ps = [board_p(facts, f"laptop-seed{a}", f"laptop-seed{b}") for a, b in ((7, 8), (7, 9), (8, 9))]
    below = [p for p in seed_ps if p < 0.05]
    want = EXPECTED["seed_pairs"]
    if len(below) != want["below_05"] or fmt_p(below[0]) != want["p"]:
        sys.exit(f"seed pairs p {seed_ps}; the entry states {want}")
    fr.text(56, y + 16, f"Same weights on Facet and on a laptop: no measurable difference (p {min(same):.2f} to "
            f"{max(same):.2f}).", font("geist", 22, 500))
    y = fr.para(56, y + 48, f"Facet's one training run, {tot['finder-weights-laptop-bf16']}, came in under all three "
                f"laptop seeds. One of three seed pairs differs (p {want['p']}); the cause of the "
                f"{tot['finder-weights-laptop-bf16']} is not settled.", font("geist", 22), W - 112, 30, GREY)
    fr.text(56, y + 2, "Only the boards were kept out of training: their secret words are answers in training rows.",
            font("geist", 22), GREY)
    return fr


def scene_stop(stop, extra):
    secret, games_, near, n_words = stop
    want = EXPECTED["stop"]
    fr = Frame()
    header(fr)
    L = (56, 92, 540, 676)
    fr.rect(*L, PANEL, r=12)
    g0 = games_[0]
    fr.text(L[0] + 28, L[1] + 22, f"Secret word: {secret}", font("fraunces", 34, 500), box=L)
    fr.para(L[0] + 28, L[1] + 72, f"Run 1 on Facet. Lost after {g0['guesses_used']} guesses, as in runs 2 and 3.",
            font("geist", 22), L[2] - L[0] - 56, 28, GREY, box=L)
    guess_log(fr, L[0] + 28, L[1] + 140, [tuple(x) for x in g0["guesses"]], L, row_h=50)
    legend(fr, L[0] + 28, L[3] - 112, L)
    R = (572, 92, W - 56, 676)
    rw = R[2] - R[0]
    g = font("geist", 22)
    fr.para(R[0], R[1] + 4, "Where a small model stops", font("fraunces", 40, 500), rw, 48, box=R)
    t0, t1 = want["turns"][0], want["turns"][-1]
    y = fr.para(R[0], R[1] + 76, f"Turns {t0} to {t1}, in all three runs: one word in the game's list fits the "
                f"board, {secret}.", font("geist", 26, 500), rw, 34, box=R)
    y = fr.para(R[0], y + 16, f"The word finder made {want['finder_calls']} calls a turn and never wrote it. "
                f"In run 1 it wrote {n_words} different words; the closest had 4 of 5 letters in place: "
                f"{', '.join(near)}.", g, rw, 30, GREY, box=R)
    y = fr.para(R[0], y + 14, "The Reader's notes were not exact on those turns, and no word passed the referee, "
                "so the loop played words anyway.", g, rw, 30, GREY, box=R)
    ok, n = extra
    fr.para(R[0], y + 26, f"Over run 1, the extra finder calls gave a word the referee passed {ok} times "
            f"in {fmt(n)}.", font("geist", 26, 500), rw, 34, box=R)
    # Caption the right column's heading first, then the left panel's words, then the rest.
    title = "Where a small model stops"
    fr.cap = [title] + [c for c in board_last(fr).cap if c != title]
    return fr


def scene_end():
    fr = Frame()
    header(fr)
    y = 100
    for title, url in (("Check it yourself", "github.com/briggsy007/Facet-demo"),
                       ("Join the waitlist today", "halfspacelabs.com/waitlist")):
        P = (56, y, W - 56, y + 150)
        fr.rect(*P, PANEL, r=12)
        fr.text(P[0] + 32, P[1] + 22, title, font("fraunces", 44, 500), box=P, cap=False)
        fr.text(P[0] + 32, P[1] + 92, url, font("mono", 30, 500), box=P, cap=False)
        fr.cap.append(f"{title}: {url}")
        y += 170
    g = font("geist", 22)
    fr.text(56, y + 14, "The game records behind every number, the game, the scorer and this video's source are in "
            "the repo.", g)
    fr.text(56, y + 50, "Word lists from ENABLE and 12dicts, both public domain. Base model: Qwen3.5 0.8B.", g, GREY)
    fr.para(56, y + 86, "Not affiliated with or endorsed by Alibaba's Qwen team, the compilers of ENABLE or "
            "12dicts, or Peter Norvig.", g, W - 112, 30, GREY)
    return fr


# ---------------------------------------------------------------- output

CUE_MIN = 2 * FPS   # every caption cue stays up at least 2 s


def write_srt(path, scenes):
    """The words of each scene as cues of at least CUE_MIN frames, never across a scene's cut.

    Within a scene, states shorter than CUE_MIN are joined with the states after them (a short
    last one with the one before). Each joined span is cut into as many cues of about two lines
    as it has room for at CUE_MIN each, and its spare time is shared out by characters.
    """
    out, k = [], 1
    for states in scenes:
        spans = []
        for start, length, lines in states:
            if spans and spans[-1][1] < CUE_MIN:
                a, n, ls = spans[-1]
                spans[-1] = (a, n + length, ls + lines)
            else:
                spans.append((start, length, list(lines)))
        if len(spans) > 1 and spans[-1][1] < CUE_MIN:
            (a, n, ls), (_, n2, ls2) = spans[-2], spans[-1]
            spans[-2:] = [(a, n + n2, ls + ls2)]
        for start, length, lines in spans:
            m = max(1, min(math.ceil(len(lines) / 2), length // CUE_MIN))
            per = math.ceil(len(lines) / m)
            chunks = [lines[i:i + per] for i in range(0, len(lines), per)]
            sizes = [sum(len(x) for x in c) for c in chunks]
            floor = min(CUE_MIN, length // len(chunks))
            spare, total, acc = length - floor * len(chunks), sum(sizes) or 1, 0
            for i, (chunk, size) in enumerate(zip(chunks, sizes)):
                a = start + floor * i + spare * acc // total
                acc += size
                b = start + floor * (i + 1) + spare * acc // total
                out.append(f"{k}\n{base.srt_time(a)} --> {base.srt_time(b)}\n" + "\n".join(chunk) + "\n")
                k += 1
    path.write_text("\n".join(out), encoding="utf-8", newline="\n")

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stills-only", action="store_true", help="write the stills and SRT, skip the MP4")
    args = ap.parse_args(argv)

    base.check_fonts()
    if not args.stills_only and not shutil.which("ffmpeg"):
        sys.exit("ffmpeg is not on PATH")
    runs = load_runs()
    pairs = load_pairs(runs)
    yard = load_yardstick()
    facts = load_boards()
    overlap = check_overlap()
    r1 = runs[F_LOOP[0]]
    idx, rec = pick_replay(r1)
    want = EXPECTED["replay"]
    if rec["secret"] != want["secret"] or rec["guesses_used"] != want["guesses"] or \
            rec["calls_by_model"] != want["calls"] or f"{rec['seconds']:.1f}" != want["seconds"]:
        sys.exit(f"replay game {rec['secret']}: {rec['guesses_used']} guesses, calls {rec['calls_by_model']}; "
                 f"the entry states {want}")
    cpg = f"{sum(calls_of(r) for r in r1) / N_GAMES:.1f}"
    if cpg != EXPECTED["calls_per_game_r1"]:
        sys.exit(f"run 1: {cpg} calls a game, the entry states {EXPECTED['calls_per_game_r1']}")
    extra = extra_calls(r1)
    if extra != EXPECTED["extra_calls_r1"]:
        sys.exit(f"run 1: extra calls passed {extra}, the entry states {EXPECTED['extra_calls_r1']}")
    stop = pick_stop(runs)
    print(f"checked: {len(runs)} runs, {len(pairs)} pairs, yardstick {yard}, "
          f"{len(facts)} arms of {N_BOARDS} boards, overlap {overlap[0]} of {overlap[1]}")

    states, _ = replay_states(rec)
    replay = [(scene_replay(rec, idx, s, cpg), s[3]) for s in states]
    n_ch = len(CHANGES)
    ch_frames = [(scene_changes(runs, pairs, k), CH_STEP if k < n_ch else CH_HOLD)
                 for k in range(n_ch + 1)]
    ch_frames[0] = (ch_frames[0][0], CH_START)
    scenes = [
        ("scene1-card", [(scene_card(runs, yard, overlap), 7 * FPS)]),
        ("scene2-one-move", replay),
        ("scene3-one-change-at-a-time", ch_frames),
        ("scene4-on-facet", [(scene_facet(runs, pairs, yard), 9 * FPS)]),
        ("scene5-same-weights", [(scene_weights(facts), 9 * FPS)]),
        ("scene6-where-it-stops", [(scene_stop(stop, extra), 9 * FPS)]),
        ("scene7-end-card", [(scene_end(), 6 * FPS)]),
    ]

    # Hold rules: every static scene, the replay's last state and the full table stay at least 2 s.
    for name, parts in scenes:
        if len(parts) == 1 and parts[0][1] < HOLD_MIN:
            sys.exit(f"{name} lasts {parts[0][1]} frames, under {HOLD_MIN}")
        if parts[-1][1] < HOLD_MIN:
            sys.exit(f"{name}: its last state lasts {parts[-1][1]} frames, under {HOLD_MIN}")
    turns = {}
    for kind, ti, _, n in states:
        turns[(kind, ti)] = turns.get((kind, ti), 0) + n
    if min(turns.values()) < HOLD_MIN:
        sys.exit(f"a turn of the replay is on screen under {HOLD_MIN} frames: {turns}")
    total = sum(n for _, parts in scenes for _, n in parts)
    if not 30 * FPS <= total <= 75 * FPS:
        sys.exit(f"{total / FPS:.1f} s is outside 30 to 75 s")

    OUT.mkdir(exist_ok=True)
    STILLS.mkdir(exist_ok=True)
    images, caps, t = [], [], 0
    stills = {"scene2-one-move": 6, "scene3-one-change-at-a-time": n_ch}
    for name, parts in scenes:
        done = [fr.done() for fr, _ in parts]
        k = stills.get(name, len(parts) // 2)
        done[k].save(STILLS / f"entry1-{name}.png", optimize=True)
        prev_cap, scene_caps = [], []
        for (fr, n), im in zip(parts, done):
            images.append((im, n))
            # A state repeats what the one before it showed; caption only what it adds.
            lines = [c for c in fr.cap if c not in prev_cap] or fr.cap[-1:]
            scene_caps.append((t, n, lines))
            prev_cap = fr.cap
            t += n
        caps.append(scene_caps)
    write_srt(OUT / "entry1.srt", caps)
    print(f"wrote {len(scenes)} stills and entry1.srt, {total} frames, {total / FPS:.1f} s")
    if args.stills_only:
        return 0

    mp4 = OUT / "entry1.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-f", "lavfi", "-t", f"{total / FPS:.3f}",
           "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
           "-map", "0:v", "-map", "1:a",
           "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p",
           "-preset", "slow", "-crf", "18", "-tune", "stillimage", "-g", str(2 * FPS),
           "-c:a", "aac", "-profile:a", "aac_low", "-b:a", "128k", "-ac", "2",
           "-shortest", "-map_metadata", "-1", "-fflags", "+bitexact",
           "-flags:v", "+bitexact", "-flags:a", "+bitexact", "-movflags", "+faststart",
           str(mp4)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    prev = None
    for im, n in images:
        raw = im.tobytes()
        for k in range(n):
            if prev is not None and k < base.FADE and prev is not im:
                proc.stdin.write(Image.blend(prev, im, (k + 1) / (base.FADE + 1)).tobytes())
            else:
                proc.stdin.write(raw)
        prev = im
    proc.stdin.close()
    if proc.wait() != 0:
        sys.exit("ffmpeg failed")
    print(f"wrote {mp4.relative_to(REPO).as_posix()}: {total} frames, {total / FPS:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
