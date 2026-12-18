"""Recompute every number on entry 1's page from the files in data/ and stop on a mismatch.

    python -I entries/01-five-letter-team/check.py           # from the repo root
    python -I entries/01-five-letter-team/check.py --print   # also print each value it checked

Standard library only. It reads entries/01-five-letter-team/data/ and the repo's own
fiveletter/ code and word lists (games.py, compare_runs.py, train_local.py, play_rows.py),
none of which needs a GPU, a network or a key. It does three things:

0. It runs masking.py's check: no file in data/ spells out a held word, or a made-up string
   one letter from a held word or with a blocked run (masking.py says why and how).
1. It recomputes the results from the raw records: games won, intervals, calls, tokens,
   losses and paired comparisons from each run's games.jsonl; the 880-board scores from the
   saved answers with the repo's own scorer; the code yardsticks by playing them again; the
   word overlap from the training rows; costs and minutes from data/builds.json and
   data/prices.json; how Facet serves the word finder from data/export/bundle.json. Where a run's summary.json states the same number, the two must agree.
2. It writes each recomputed number into the sentence or table cell the page uses, and stops
   if that exact text is missing from README.md.
3. It finds every number in README.md's prose and tables and stops if one was not produced by
   step 2 and is not on a short list of numbers that are not results, such as the marks 0,
   1 and 2 or the loop's 12 extra calls (ALLOWED below says what each one is). Numbers inside
   code spans, code blocks and link targets are names, not results, and are skipped.

The word overlap of the rows Facet trained on is counted from data/finder_training_answers.json,
which holds counts only: the export's training rows it was counted from are not in this repo
(only the export's bundle.json is). Every other number
is recomputed from rows that are.

It exits 0 and prints "check.py: all N numbers match" when everything agrees.
"""

import datetime
import json
import math
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(HERE, "data")
RUNS = os.path.join(DATA, "runs")
FIVE = os.path.join(ROOT, "fiveletter")
sys.path.insert(0, FIVE)
sys.path.insert(0, HERE)

import compare_runs  # noqa: E402
import games  # noqa: E402
import masking  # noqa: E402
import solver  # noqa: E402

PRINT = "--print" in sys.argv[1:]
FAILS = []


def fail(msg):
    FAILS.append(msg)
    print("MISMATCH: " + msg, file=sys.stderr)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------- formatting

def n(x):
    """An integer with thousands commas."""
    return f"{x:,}"


def pct(x):
    return f"{100 * x:.1f}%"


def wilson(k, total, z=1.959963984540054):
    p = k / total
    d = 1 + z * z / total
    c = (p + z * z / (2 * total)) / d
    h = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / d
    return max(0.0, c - h), min(1.0, c + h)


def interval(k, total):
    lo, hi = wilson(k, total)
    return f"{100 * lo:.1f} to {100 * hi:.1f}%"


def pv(p):
    """A sign-test p value, two significant figures."""
    if p >= 0.995:
        return "1.0"
    return f"{p:.2g}"


def money(micros, places=2):
    return f"${micros / 1e6:.{places}f}"


# ---------------------------------------------------------------- the masked strings

RULES = masking.Rules()
MASK_FILES, MASK_FOUND = masking.check_data(RULES, DATA)
if MASK_FOUND:
    fail("these data files spell out a string masking.py masks: " + ", ".join(MASK_FOUND))

# ---------------------------------------------------------------- the runs

MANIFEST = read_json(os.path.join(DATA, "runs.json"))["runs"]
RECS = {}
SUMMARY = {}
for m in MANIFEST:
    RECS[m["run"]] = read_jsonl(os.path.join(RUNS, m["run"], "games.jsonl"))
    SUMMARY[m["run"]] = read_json(os.path.join(RUNS, m["run"], "summary.json"))

VALID_SECRETS = games.secrets_for("valid")


def run_stats(name):
    recs = RECS[name]
    total = len(recs)
    wins = sum(1 for r in recs if r["won"])
    calls = sum(sum(r["calls_by_model"].values()) for r in recs)
    kept = sum(sum(r["kept_by_model"].values()) for r in recs)   # answers reused from the run's cache, not sent
    t_in = sum(r["tokens"]["in"] for r in recs) if all(r.get("tokens") for r in recs) else None
    t_out = sum(r["tokens"]["out"] for r in recs) if all(r.get("tokens") for r in recs) else None
    fails = Counter(r["failure"] for r in recs if not r["won"])
    notes_turns = notes_exact = no_pass = 0
    extra_calls = extra_passed = 0
    for r in recs:
        for t in r["turns"]:
            if t.get("notes_exact") is not None:
                notes_turns += 1
                notes_exact += bool(t["notes_exact"])
            if t.get("how") in ("first_accepted", "stuck", "fallback", "fallback_passed"):
                no_pass += 1
            for c in t.get("calls", []):
                if c["task"] == "proposer" and c["n"] >= 7 and not c.get("cached"):
                    extra_calls += 1
                    extra_passed += bool(c.get("passed_word"))
    return {"games": total, "wins": wins, "calls": calls / total, "kept": kept / total,
            "tin": None if t_in is None else t_in / total, "tout": None if t_out is None else t_out / total,
            "fails": fails, "notes": (notes_exact, notes_turns), "no_pass": no_pass,
            "extra": (extra_passed, extra_calls), "secrets": [r["secret"] for r in recs],
            "lost": [r["secret"] for r in recs if not r["won"]]}


STATS = {m["run"]: run_stats(m["run"]) for m in MANIFEST}

# every run plays the same 185 validation secrets in the same order
for name, s in STATS.items():
    if s["games"] != 185:
        fail(f"{name}: {s['games']} games, not 185")
    if s["secrets"] != VALID_SECRETS:
        fail(f"{name}: its secrets are not games.secrets_for('valid') in order")

# each summary.json agrees with its games.jsonl
for name, s in STATS.items():
    sm = SUMMARY[name]
    if sm["wins"] != s["wins"] or sm["games"] != s["games"]:
        fail(f"{name}: summary says {sm['wins']} of {sm['games']}, games.jsonl {s['wins']} of {s['games']}")
    if abs(sm["calls_per_game"]["all"] - s["calls"]) > 0.002:
        fail(f"{name}: calls a game, summary {sm['calls_per_game']['all']}, games.jsonl {s['calls']:.3f}")
    if s["tin"] is not None and abs(sm["tokens_per_game"]["in"] - s["tin"]) > 0.01:
        fail(f"{name}: input tokens a game, summary {sm['tokens_per_game']['in']}, games.jsonl {s['tin']:.2f}")
    sf = {k: v for k, v in sm["failures"].items() if v}
    if sf != dict(s["fails"]):
        fail(f"{name}: losses by cause, summary {sf}, games.jsonl {dict(s['fails'])}")
    rn = sm.get("reader_notes")
    if rn and (rn["exact"], rn["turns"]) != s["notes"]:
        fail(f"{name}: notes exact, summary {rn['exact']}/{rn['turns']}, games.jsonl {s['notes']}")
    lo, hi = wilson(s["wins"], s["games"])
    if [round(lo, 4), round(hi, 4)] != [round(x, 4) for x in sm["wilson95"]]:
        fail(f"{name}: Wilson interval {lo:.4f}, {hi:.4f} against summary {sm['wilson95']}")
    sc = sm.get("stuck_calls")
    if sc:
        later = [sc["by_call"][str(i)] for i in range(7, sc["proposer_calls"] + sc["stuck_calls"] + 1)
                 if str(i) in sc["by_call"]]
        if (sum(x["passed_word"] for x in later), sum(x["calls"] for x in later)) != s["extra"]:
            fail(f"{name}: extra calls that passed a word, summary and games.jsonl differ")

R1, R2, R3 = "notes-finder-all-fbref-stuck12", "notes-finder-all-fbref-stuck12-r2", "notes-finder-all-fbref-stuck12-r3"
PLAIN = "notes-finder-all-fallback"
W = {name: s["wins"] for name, s in STATS.items()}


def pair(a, b):
    return compare_runs.compare(RECS[a], RECS[b])


# ---------------------------------------------------------------- the yardsticks, played again

YARD = games.yardstick(VALID_SECRETS)
for name in STATS:
    ys = SUMMARY[name].get("yardstick")
    if ys:
        for k in ("solver", "random_fit_pool", "random_fit_valid"):
            if ys[k]["wins"] != YARD[k]["wins"]:
                fail(f"{name}: yardstick {k} {ys[k]['wins']} in summary, {YARD[k]['wins']} played again")
Y = {k: YARD[k]["wins"] for k in ("solver", "random_fit_pool", "random_fit_valid")}

# ---------------------------------------------------------------- the 880 single boards

import train_local as tl  # noqa: E402  (torch is imported only when a model is built; scoring needs none)

BOARDS = os.path.join(DATA, "boards880")
ARMS = ["facet-pass1", "facet-pass2", "facet-pass3", "finder-weights-laptop-bf16", "laptop-seed7", "laptop-seed8",
        "laptop-seed9", "laptop-on-facet-rows"]
VALID_ROWS = {r["id"]: r for r in tl.read_rows("proposer", "valid")}
BOARD_SECRET = {b["id"]: b["answer"] for b in read_jsonl(os.path.join(FIVE, "data", "valid.boards.jsonl"))}
ARM_ROWS = {a: read_jsonl(os.path.join(BOARDS, a + ".jsonl")) for a in ARMS}
IDS = [r["id"] for r in ARM_ROWS["facet-pass1"]]
for a in ARMS:
    if [r["id"] for r in ARM_ROWS[a]] != IDS:
        fail(f"boards880/{a}: not the same boards in the same order as facet-pass1")
ROWS880 = [VALID_ROWS[i] for i in IDS]
VALIDS = {}
for a in ARMS:
    outs = [masking.unmask(r["output"], RULES) for r in ARM_ROWS[a]]   # tokens read back before scoring
    whole = tl.score_outputs("proposer", "notes-list-random-spelled", ROWS880, outs)
    per = [bool(tl.score_outputs("proposer", "notes-list-random-spelled", [row], [o])["recall"]["boards_with_valid"])
           for row, o in zip(ROWS880, outs)]
    if sum(per) != whole["recall"]["boards_with_valid"]:
        fail(f"boards880/{a}: per-board facts add to {sum(per)}, the scorer says {whole['recall']['boards_with_valid']}")
    VALIDS[a] = per
B = {a: sum(v) for a, v in VALIDS.items()}


def bpair(a, b):
    """(boards only a got, boards only b got, p)."""
    oa = sum(1 for x, y in zip(VALIDS[a], VALIDS[b]) if x and not y)
    ob = sum(1 for x, y in zip(VALIDS[a], VALIDS[b]) if y and not x)
    return oa, ob, compare_runs.sign_test(oa, ob)


NONE_ANY_PASS = sum(1 for i in range(len(IDS)) if not any(VALIDS[a][i] for a in ARMS[:3]))
SECRETS880 = sorted({BOARD_SECRET[r["board"]] for r in ROWS880})

# ---------------------------------------------------------------- secret words in training rows

FTA = read_json(os.path.join(DATA, "finder_training_answers.json"))
FT = FTA["rows_listing_word"]


def overlap(secrets, counts):
    vals = [counts.get(s, 0) for s in secrets]
    return sum(1 for v in vals if v), min(vals), max(vals)


OV_VALID = overlap(VALID_SECRETS, FT)
OV_880 = overlap(SECRETS880, FT)

import play_rows  # noqa: E402

LAP_ROWS = play_rows.mix_rows("games+recover", 10000)
lap_counts = Counter()
lap_secret_games = Counter()
for r in LAP_ROWS:
    for w in set(r.get("random") or []):
        lap_counts[w] += 1
    lap_secret_games[r.get("secret")] += 1
OV_LAP = overlap(VALID_SECRETS, lap_counts)
LAP_AS_SECRET = sum(1 for s in VALID_SECRETS if lap_secret_games[s])

# ---------------------------------------------------------------- builds and prices

BUILDS = {m["model"]: m for m in read_json(os.path.join(DATA, "builds.json"))["models"]}
INSTR = read_json(os.path.join(DATA, "builds.json"))["instructions_equal_our_rules_text"]
for model in ("fiveletter-referee", "fiveletter-notes", "fiveletter-finder"):
    want = tl.rules(INSTR[model]["task"], INSTR[model]["format"])
    if INSTR[model]["instructions"] != want:
        fail(f"{model}: its Instructions are not fiveletter/train_local.py rules() word for word")
PRICE = read_json(os.path.join(DATA, "prices.json"))
BUNDLE = read_json(os.path.join(DATA, "export", "bundle.json"))   # the bundle.json of Facet's export, unchanged
if BUNDLE["model"] != "fiveletter-finder" or BUNDLE["base_model"] != BUILDS["fiveletter-finder"]["base_model"]:
    fail("data/export/bundle.json is not the export of fiveletter-finder on its base")


def minutes(m):
    t0 = datetime.datetime.fromisoformat(m["started_at"].replace("Z", "+00:00"))
    t1 = datetime.datetime.fromisoformat(m["version_created_at"].replace("Z", "+00:00"))
    return round((t1 - t0).total_seconds() / 60)


def game_cost(name):
    s = STATS[name]
    return (s["tin"] * PRICE["usd_per_million_input_tokens"] + s["tout"] * PRICE["usd_per_million_output_tokens"]) / 1e6


FINAL = ("fiveletter-referee", "fiveletter-notes", "fiveletter-finder")
CHARGED = sum(BUILDS[m]["change_cost_micros"] for m in FINAL)
MONTH = sum(BUILDS[m]["month_training_micros"] for m in FINAL)
PLAYED = {m["run"]: m["played"] for m in MANIFEST}

# ---------------------------------------------------------------- the claims: each is text README.md must hold

CLAIMS = []


def claim(text):
    CLAIMS.append(text)


# lead
if OV_VALID[0] != len(VALID_SECRETS) or OV_LAP[0] != len(VALID_SECRETS):
    fail("the page says every validation secret is a training answer; the counts say otherwise")
if not PLAYED[R1] == PLAYED[R2] == PLAYED[R3]:
    fail("the three runs with the loop were not played on one date")
claim(f"On {PLAYED[R1]} a team of three Qwen3.5 0.8B Models")
claim(f"on the same {n(len(VALID_SECRETS))} validation secret words")
claim(f"The team won {W[R1]}, {W[R2]} and {W[R3]} of {STATS[R1]['games']}.")
claim(f"won {W[PLAIN]} of {STATS[PLAIN]['games']}")
claim(f"won {Y['random_fit_valid']} of the same {len(VALID_SECRETS)}")
claim("so the team plays about as well as, and no better than, random fitting")
if max(W[R1], W[R2], W[R3]) > Y["random_fit_valid"] or Y["random_fit_valid"] - min(W[R1], W[R2], W[R3]) > 5:
    fail("the team is not 'about as well as, and no better than' the random valid player")
claim(f"All {OV_VALID[0]} secret words also appear as answers")

# the card
claim(f"| Three Models on Facet, with the loop (three runs, {PLAYED[R1]}) | {W[R1]}, {W[R2]}, {W[R3]} | "
      f"{interval(W[R1], 185)}; {interval(W[R2], 185)}; {interval(W[R3], 185)} |")
claim(f"| The same three, without the loop (one run, {PLAYED[PLAIN]}) | {W[PLAIN]} | {interval(W[PLAIN], 185)} |")
claim(f"| One 0.8B Model alone, on a laptop (other training rows; not a matched control) | {W['games-player']} | "
      f"{interval(W['games-player'], 185)} |")
claim(f"| Code: a random valid word that fits the marks so far (one draw) | {Y['random_fit_valid']} | "
      f"{interval(Y['random_fit_valid'], 185)} |")
claim(f"| Code: a random common word that fits (one draw) | {Y['random_fit_pool']} | {interval(Y['random_fit_pool'], 185)} |")
claim(f"| Code: our solver | {Y['solver']} | {interval(Y['solver'], 185)} |")

# the game
claim(f"(`fiveletter/words/valid.txt`, {n(len(solver.read_words(os.path.join(FIVE, 'words', 'valid.txt'))))} words)")
claim(f"The {len(VALID_SECRETS)} validation secret words")
claim(f"in all {len(MANIFEST)} runs below")
claim(f"the {len(games.secrets_for('hidden'))} hidden secret words")

# one change at a time
LADDER = [
    ("Add the referee to the one Model", "games-player", "games-player-referee"),
    ("Code writes the notes instead of the Reader", "games-team-split11k", "games-gold-split11k"),
    ("Train the word finder on whole-game rows", "games-team-split11k", "games-team-games"),
    ("Basic fallback", "games-team-games", "games-team-games-fallback"),
    ("Referee checks the fallback (seed 1)", "loop-base-s1", "loop-fbref-s1"),
    ("Up to 12 more word-finder calls (seed 1)", "loop-fbref-s1", "loop-fbref-stuck12-s1"),
    ("Both, against the basic fallback (seed 2)", "loop-base-s2", "loop-fbref-stuck12-s2"),
    ("Recovery rows, with the loop (seed 1)", "loop-fbref-stuck12-s1", "rec-fbref-stuck12-s1"),
    ("Recovery rows, with the loop (seed 2)", "loop-fbref-stuck12-s2", "rec-fbref-stuck12-s2"),
    ("Dead end: a strict drill in the word finder's rows", "games-team-games", "games-team-games-drill-strict"),
    ("No change: two sampling seeds of one setup", "loop-base-s1", "loop-base-s2"),
]
for label, a, b in LADDER:
    c = pair(a, b)
    claim(f"| {label} | [`{a}`](data/runs/{a}/) to [`{b}`](data/runs/{b}/) | {c['wins_a']} to {c['wins_b']} | "
          f"{c['only_b']} / {c['only_a']} | {pv(compare_runs.sign_test(c['only_a'], c['only_b']))} |")
c = pair("games-team-games-fallback", "games-team-games-fallback-noise1")
c2 = pair("games-team-games-fallback", "games-team-games-fallback-noise2")
if c["only_a"] or c["only_b"] or c2["only_a"] or c2["only_b"]:
    fail("the unseeded laptop reruns are not identical game by game")
claim(f"had the same result in all {c['both'] + c['neither']} games")
claim("118 is a score, not a measured gain")  # the first split's 118, checked next
if W["games-team-split11k"] != 118:
    fail("the first split team did not win 118")
claim(f"won {W['games-player-referee']}, and the first split team won {W['games-team-split11k']}")
S1a, S1b = STATS["loop-fbref-stuck12-s1"], STATS["rec-fbref-stuck12-s1"]
claim(f"from {S1a['calls']:.1f} to {S1b['calls']:.1f} Model calls a game and from {S1a['no_pass']} to {S1b['no_pass']} "
      f"turns with no passed word")
claim(f"a further {S1a['kept']:.1f} and {S1b['kept']:.1f} answers a game came from each run's cache")
claim(f"The 10,000-row version of that recipe won {W['rec10k-fbref-stuck12-s1']} with the loop, on seed 1 only.")

# on Facet: builds
for model, role in (("fiveletter-referee", "referee"), ("fiveletter-notes", "Reader"), ("fiveletter-finder", "word finder")):
    m = BUILDS[model]
    state = "at or above its bar" if m["hidden_accuracy"] >= 0.9 else "below its bar"
    claim(f"| `{model}` | {role} | {m['started_at'][:10]} | {n(m['training_rows'])} | {minutes(m)} min | "
          f"{money(m['change_cost_micros'])} ({money(m['quote_micros'])}) | {m['hidden_right']} of {m['hidden_rows']}, {state} |")
claim(f"The three builds were charged {money(CHARGED)}.")
claim(f"{money(MONTH)} for the three")
# on Facet: games
c = pair(PLAIN, R1)
claim(f"from {W[PLAIN]} to {W[R1]} (run 1), with {c['only_b']} games only the loop won and {c['only_a']} only the run "
      f"without it, p {pv(c['sign_test_p'])}")
flips = []
for a, b in ((R1, R2), (R1, R3), (R2, R3)):
    c = pair(a, b)
    flips.append((c["only_a"] + c["only_b"], c["only_a"], c["only_b"]))
claim("between each pair of the three identical runs, " + ", ".join(f"{f[0]}" for f in flips[:-1]) +
      f" and {flips[-1][0]} games changed hands (" + ", ".join(f"{f[1]} / {f[2]}" for f in flips) + ")")
wins3 = [W[R1], W[R2], W[R3]]
gaps = [abs(a - b) for a, b in ((W[R1], W[R2]), (W[R1], W[R3]), (W[R2], W[R3]))]
claim(f"Their wins differed by {min(gaps)} to {max(gaps)} games, so a gap of {max(gaps)} games between two")
claim(f"a further {STATS[R1]['kept']:.1f} answers a game (run 1) came from the run's cache")
claim(f"({STATS[PLAIN]['kept']:.1f} without the loop)")
claim(f"{STATS[R1]['calls']:.1f} Model calls and {n(round(STATS[R1]['tin']))} input tokens a game in run 1, against "
      f"{STATS[PLAIN]['calls']:.1f} and {n(round(STATS[PLAIN]['tin']))} without the loop")
claim(f"(${PRICE['usd_per_million_input_tokens']:.2f} in, ${PRICE['usd_per_million_output_tokens']:.2f} out per million "
      f"tokens, read {PRICE['read_on']})")
claim(f"${game_cost(R1):.5f}, ${game_cost(R2):.5f} and ${game_cost(R3):.5f} a game with the loop and "
      f"${game_cost(PLAIN):.5f} without it")

# same weights
claim(f"on {len(IDS)} single validation boards")
SET_ASIDE = len(VALID_ROWS) - len(IDS)   # the validation rows not in boards880/
if set(IDS) - set(VALID_ROWS) or len(set(IDS)) != len(IDS):
    fail("boards880/ holds a board that is not a validation row, or one twice")
claim(f"{n(len(VALID_ROWS))} single-board validation rows less {SET_ASIDE} we set aside")
claim(f"are those {SET_ASIDE}; that they were the first word-finder build's validation")
QUANT = {"fp8": "FP8, an 8-bit format"}   # how the page names each quantization value
if BUNDLE["quantization"] not in QUANT or "--quantization" not in BUNDLE["serve"] or \
        BUNDLE["serve"][BUNDLE["serve"].index("--quantization") + 1] != BUNDLE["quantization"]:
    fail(f"data/export/bundle.json: quantization {BUNDLE['quantization']!r} is not what the page says or its serve flags")
claim(f"says Facet serves these weights in {QUANT.get(BUNDLE['quantization'], BUNDLE['quantization'])}")
claim(f"Facet serving it: {B['facet-pass1']}, {B['facet-pass2']} and {B['facet-pass3']} boards")
claim(f"The same weights on the laptop: {B['finder-weights-laptop-bf16']}.")
claim(f"finder, at {B['finder-weights-laptop-bf16']}, is below all three")
if B["finder-weights-laptop-bf16"] >= min(B[f"laptop-seed{k}"] for k in (7, 8, 9)):
    fail("Facet's training run is not below all three laptop seeds")
claim(f"the cause of the {B['finder-weights-laptop-bf16']}")
if len(IDS) != 880:
    fail(f"{len(IDS)} boards, not 880")
ps = [bpair("finder-weights-laptop-bf16", a)[2] for a in ARMS[:3]]
claim(f"p from {min(ps):.2f} to {max(ps):.2f}")
claim(f"(seeds 7, 8, 9): {B['laptop-seed7']}, {B['laptop-seed8']} and {B['laptop-seed9']}")
oa, ob, p = bpair("laptop-seed7", "laptop-seed8")
claim(f"Seed 7 against seed 8: {oa} boards only seed 7 got, {ob} only seed 8, p {pv(p)}")
seed_ps = [p]
oa, ob, p = bpair("laptop-seed7", "laptop-seed9")
seed_ps.append(p)
claim(f"Seed 7 against seed 9: {oa} to {ob} (p {pv(p)})")
oa, ob, p = bpair("laptop-seed8", "laptop-seed9")
seed_ps.append(p)
claim(f"seed 8 against seed 9: {oa} to {ob} (p {pv(p)})")
below = sum(1 for x in seed_ps if x < 0.05)
if below != 1:
    fail(f"{below} of the three seed pairs have p under 0.05; the page says one")
claim("One of the three seed pairs differs. Seed 7 against seed 8")
oa, ob, p = bpair("finder-weights-laptop-bf16", "laptop-seed7")
claim(f"against seed 7 it is {oa} to {ob} (p {pv(p)})")
oa, ob, p = bpair("finder-weights-laptop-bf16", "laptop-seed8")
claim(f"against seed 8, {oa} to {ob} (p {pv(p)})")
oa, ob, p = bpair("laptop-on-facet-rows", "finder-weights-laptop-bf16")
claim(f"exactly the {n(FTA['training_rows'])} rows Facet trained the finder on: {B['laptop-on-facet-rows']}, and "
      f"{oa} boards it got that Facet's weights did not, {ob} the other way (p {pv(p)})")
claim(f"On {NONE_ANY_PASS} of the {len(IDS)} boards, none of the three Facet passes")
claim(f"All {OV_880[0]} secret words of the {len(IDS)} boards are answers in those {n(FTA['training_rows'])} rows "
      f"({OV_880[1]} to {OV_880[2]} rows each)")
if OV_880[0] != len(SECRETS880):
    fail("not every 880-board secret is a training answer")

# where it lost
claim(f"Code does as well or better: {Y['random_fit_valid']}, {Y['random_fit_pool']} and {Y['solver']}")
team = [W[R1], W[R2], W[R3]]
claim(f"against {min(team)} to {max(team)} for the team")
ep, ec = STATS[R1]["extra"]
claim(f"passed a word on {ep} of {n(ec)} calls")
lost = [STATS[r]["lost"] for r in (R1, R2, R3)]
allost = Counter(s for L in lost for s in L)
every = sorted(s for s, k in allost.items() if k == 3)
once = sum(1 for k in allost.values() if k == 1)
claim(f"{sum(len(L) for L in lost)} losses over the three runs fell on {len(allost)} secret words; only "
      f"{every[0]} and {every[1]} were lost every time, and {once} were lost once")
if len(every) != 2:
    fail(f"lost in all three runs: {every}")
giz = []
for r in (R1, R2, R3):
    g = next(x for x in RECS[r] if x["secret"] == "gizmo")
    t456 = [t for t in g["turns"] if t["turn"] in (4, 5, 6)]
    ok = all(t["fit_valid"] == 1 and not t["notes_exact"] and t["calls_by_model"]["proposer"] == 18 and
             "gizmo" not in [w for c in t["calls"] if c["task"] == "proposer" for w in c["words"]] for t in t456)
    giz.append(ok and not g["won"] and len(t456) == 3)
if not all(giz):
    fail("the gizmo turns are not as the page says")
claim("On gizmo, turns 4 to 6 of all three runs had exactly one valid word that fit the board")
claim("18 word-finder calls on each of those turns")
ne, nt = STATS[R1]["notes"]
claim(f"The Reader's notes were exact on {ne} of {nt} turns in run 1")
claim(f"Wrong notes are the cause given for {STATS[R1]['fails']['notes_wrong']}, {STATS[R2]['fails']['notes_wrong']} "
      f"and {STATS[R3]['fails']['notes_wrong']} of the losses")
m = BUILDS["fiveletter-notes"]
claim(f"Facet's own score for it is {m['hidden_right']} of {m['hidden_rows']} hidden rows")
claim(f"Without the loop the team won {W[PLAIN]} of 185 ({pct(W[PLAIN] / 185)})")
claim(f"the strict drill {W['games-team-games-drill-strict']}")
claim(f"the retrained Reader {W['games-team-games-reader2']} and {W['games-team-games-fallback-reader2']}")
claim(f"Facet's first word finder {W['facet-all-fallback']} and {W['facet-all-fbref-stuck12']}, which may read high")
# The 120 boards sent to that build are the ones set aside from the 880 (from our private notes, as the page says).
claim(f"sent {SET_ASIDE} validation boards from these {len(VALID_SECRETS)} games")
claim(f"which lists {BUILDS['fiveletter-proposer']['validation_rows']} validation rows for that build")
claim(f"The full drill's {W['games-team-games-drill-full']}")
claim(f"{W['games-player']} alone, {W['games-player-referee']} with the referee")
lone_fail = STATS["games-player"]["fails"]
claim(f"{lone_fail['unfit_guesses']} of its {185 - W['games-player']} losses")
claim(f"laptop teams with the loop won {W['rec-fbref-stuck12-s1']}, {W['rec-fbref-stuck12-s2']} and {W['rec10k-fbref-stuck12-s1']}")

# who wrote what / caveat on laptop rows
claim(f"{OV_LAP[0]} of the {len(VALID_SECRETS)} secret words are answers in the laptop word finder's "
      f"{n(len(LAP_ROWS))} rows ({OV_LAP[1]} to {OV_LAP[2]} rows each), and {LAP_AS_SECRET} of them are secrets of training games")
claim(f"{OV_VALID[0]} of the {len(VALID_SECRETS)} are answers in the {n(FTA['training_rows'])} rows Facet trained the "
      f"word finder on ({OV_VALID[1]} to {OV_VALID[2]} rows each)")

# the full table of runs
for m in MANIFEST:
    seed = "none" if m["sample_seed"] is None else str(m["sample_seed"])
    claim(f"| {m['row']} | [`{m['run']}`](data/runs/{m['run']}/) | {m['what_ran']} | {m['loop']} | {seed} | {m['played']} | "
          f"{W[m['run']]} |")

# ---------------------------------------------------------------- step 2: the claims are on the page

with open(os.path.join(HERE, "README.md"), encoding="utf-8") as f:
    README = f.read()
covered = [False] * len(README)
for text in CLAIMS:
    i = README.find(text)
    if i < 0:
        fail("README.md does not hold: " + text)
        continue
    while i >= 0:
        for k in range(i, i + len(text)):
            covered[k] = True
        i = README.find(text, i + 1)
    if PRINT:
        print("ok: " + text)

# ---------------------------------------------------------------- step 3: no other number on the page

# Numbers that are not results, each with what it is. Anything else must come from a claim above.
ALLOWED = {
    "0.8B": "the base model's size, part of its name (Qwen3.5 0.8B)",
    "0": "the mark 0; seed 0 of the yardsticks",
    "1": "the mark 1; run 1; seed 1",
    "2": "the mark 2; run 2; seed 2",
    "3": "run 3; Python 3",
    "4": "turn 4 (turns 4 to 6)",
    "6": "up to 6 word-finder calls a turn (games.py --proposer-calls 6); turn 6",
    "7": "call 7 (calls 7 to 18); seed 7",
    "8": "up to 8 words a list (the word finder's Instructions); seed 8",
    "9": "seed 9",
    "12": "up to 12 more word-finder calls (games.py --stuck-calls 12); the 12dicts word list; a token's first 12 hex digits",
    "18": "call 18, the last a turn can make with the loop (6 + 12)",
    "95%": "the confidence level of the intervals",
    "90%": "the bar of Facet's Overall eval (data/builds.json)",
    "185": "the number of validation secrets; checked above: every run has 185 games, in games.secrets_for('valid') order",
    "880": "the number of single boards; checked above",
    "10,000": "the laptop recipe's row count; checked in a claim (play_rows.mix_rows)",
}
SKIP_SPANS = [
    (m.start(), m.end()) for m in re.finditer(r"```.*?```", README, re.S)] + [
    (m.start(), m.end()) for m in re.finditer(r"\]\([^)]*\)", README)] + [
    (m.start(), m.end()) for m in re.finditer(r"`[^`\n]*`", README)]
skip = [False] * len(README)
for a, b in SKIP_SPANS:
    for k in range(a, b):
        skip[k] = True
loose = []
for mt in re.finditer(r"(?<![A-Za-z0-9_.-])(?:\d{4}-\d{2}-\d{2}|\$?\d[\d,]*(?:\.\d+)?(?:%|B)?)", README):
    tok = mt.group().rstrip(",")
    a = mt.start()
    b = a + len(tok)
    if all(skip[a:b]) or all(covered[a:b]):
        continue
    if tok in ALLOWED:
        continue
    line = README.count("\n", 0, a) + 1
    loose.append(f"line {line}: {tok}")
if loose:
    fail("numbers on the page that check.py does not recompute or allow: " + "; ".join(loose))

if FAILS:
    print(f"check.py: {len(FAILS)} mismatches", file=sys.stderr)
    sys.exit(1)
print(f"check.py: {MASK_FILES} data files masked as masking.py says; all {len(CLAIMS)} numbers match")
