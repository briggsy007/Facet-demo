"""Build the recovery rows for the Proposer: tight boards where its own wrong words are already tried.

    python fiveletter/recover_rows.py harvest   # ask the trained Proposer (GPU; writes the harvest file)
    python -I fiveletter/recover_rows.py           # write the rows and the manifest from the harvest file
    python -I fiveletter/recover_rows.py --check   # fail if a committed file differs from a rebuild

Why. In whole games the team gets stuck on tight boards: the Proposer writes
a word the game refuses or the referee fails, the loop lists that word as
tried, and the Proposer writes the same word again. In the rows it was
trained on (play_rows.py) a tried word is a word drawn by code that does not
fit the board, so "tried" never held the word the Proposer itself wanted to
write. These rows do: each board's tried list is made of the wrong words the
trained Proposer wrote for that board, and the answer is the pool words that
fit, as in every games row.

The boards. A second walk of whole games (play_rows.walk_guess, the same four
policies and PLAY_MIX, secrets from answers_a.txt, its own seed) is played
until HARVEST_BOARDS different boards are found on which at most FIT_MAX pool
words fit. A board of valid.boards.jsonl or hidden.boards.jsonl is left out.

The harvest (GPU; the one step here that is not a pure function of the word
lists). Each board is put to the trained Proposer in ROUNDS rounds, decoded
greedily. Round 1 has nothing tried. After each round the wrong words it
wrote (not in valid.txt, or a real word that does not fit the board) are
added to the board's tried list (a word already on the board is not), and the
board goes into the next round only if it wrote a new wrong word. This is
close to the team's loop, not the same: the loop ends a turn at the first
word the game accepts and the referee passes, so it never lists the wrong
words an answer holds after such a word, and it samples its later calls,
where these rounds are greedy. Every call is kept in
data/proposer.harvest.jsonl, which is committed, so the rows below rebuild
from it byte for byte with no GPU. That file leaves out the strings no
committed data file spells out (scrub): a held word, and a made-up string
that is one letter away from a held word or holds a blocked run
(split_rows.blocked). A call's "left_out" counts the words it lost that way.

The rows. For each harvested board, in file order, the Proposer's wrong words
are listed in the order it wrote them. A word on the board is dropped; the
strings the harvest file leaves out are never among them. Unlike the strings
code makes up in split_rows.py, these need not look like a word: they are
what the Proposer wrote, and it repeats the odd ones about as often as the
word-like ones. A board with none left gives no row. The row's tried list is the first k of them, k drawn from
1 to all of them (at most TRIED_MAX), by random.Random("recover:<board id>").
The first RECOVER_ROWS rows are kept. A tried word has one of three kinds:
  own-nonword-fit  not in valid.txt, and it fits the board (the game refuses it).
  own-nonword      not in valid.txt, and it does not fit the board.
  own-unfit        a real word that does not fit the board (the referee fails it).
A row has the fields of a games row of play_rows.py: kind "tried", target_set
"fit_pool", source the walk's policy, game the walk game ("rw...").

Files, in data/:
  proposer.harvest.jsonl   one line per board: the board and what the Proposer wrote.
  proposer.recover.jsonl   RECOVER_ROWS rows.
  recover_manifest.json    seeds, settings, counts and sha256 of the files and inputs.

The mix games+recover (play_rows.mix_rows) is every row of
proposer.recover.jsonl plus the first rows of proposer.games.jsonl. Standard
library only, but for the harvest, which loads train_local.py's model.
"""

import argparse
import json
import os
import random
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # python -I leaves the script's folder off sys.path

import export  # noqa: E402
import game  # noqa: E402
import play_rows  # noqa: E402
import split_rows  # noqa: E402
from team_rows import draw, history_of, read_jsonl, sha256, to_jsonl  # noqa: E402

WORDS = play_rows.WORDS
DATA = play_rows.DATA

SEEDS = {"walk": 101}
HARVEST_BOARDS = 4400  # tight boards put to the Proposer
FIT_MAX = 10           # a board is tight when at most this many pool words fit it
ROUNDS = 4             # greedy rounds per board; each adds the wrong words so far to its tried list
RECOVER_ROWS = 2500
TRIED_MAX = play_rows.TRIED_MAX
FORMAT = "notes-list-random-spelled"
ADAPTER_RUN = "proposer-notes-list-random-spelled-games-11000"  # the run folder of the Proposer that was asked

OWN_FIT = export.FITTING_TRIED_KIND
OWN_NONWORD = "own-nonword"
OWN_UNFIT = "own-unfit"
OWN_KINDS = (OWN_FIT, OWN_NONWORD, OWN_UNFIT)

HARVEST_FILE = "proposer.harvest.jsonl"
ROWS_FILE = play_rows.RECOVER_FILE
MANIFEST = "recover_manifest.json"
PREFIX = "pr"
BOARD_FIELDS = ("id", "history", "secret", "source", "game", "depth", "fit_valid", "fit_pool", "unfit")
INPUTS = ("words/valid.txt", "words/pool.txt", "words/hold.sha256", "words/answers_a.txt",
          "data/valid.boards.jsonl", "data/hidden.boards.jsonl")


# The boards.

def tight_boards(c, n, log=None):
    """The first n different tight boards of the recovery walk. Returns (boards, stats)."""
    rng = random.Random(SEEDS["walk"])
    boards, seen = [], set()
    games = left_out = 0
    start = time.monotonic()
    while len(boards) < n:
        games += 1
        gid = f"rw{games:05d}"
        secret = rng.choice(c.answers["a"])
        policy = draw(rng, play_rows.PLAY_MIX)
        history = []
        for _ in range(play_rows.MAX_GUESSES):
            b = None
            if history:
                b = c.board(history, policy, secret, gid)
                key = play_rows.board_key(history)
                if b["fit_pool"] <= FIT_MAX and key not in seen:
                    seen.add(key)
                    if b["left_out"]:
                        left_out += 1
                    elif len(boards) < n:
                        boards.append({"id": f"rb{len(boards) + 1:05d}", "history": b["history"],
                                       "secret": b["answer"], "source": b["source"], "game": b["game"],
                                       "depth": b["depth"], "fit_valid": b["fit_valid"],
                                       "fit_pool": b["fit_pool"], "unfit": b["unfit"]})
            g = play_rows.walk_guess(c, rng, history, b, policy)
            history.append((g, game.clue(g, secret)))
            if g == secret:
                break
        c.forget()
    if log:
        log(f"walk: {games} games, {len(boards)} tight boards in {time.monotonic() - start:.1f} s")
    return boards, {"games": games, "left_out_as_boards_files": left_out}


# The harvest.

def proposer_input(history, tried, fmt=FORMAT):
    """The Proposer's input for a board and a tried list, as export.py writes it."""
    wording, words, _ = game.proposer_format_parts(game.spelled_base(fmt)[0])
    return game.render_proposer(game.notes(history, wording, words), tried)


def answer_words(text, fmt=FORMAT):
    """The five-letter words of a Proposer answer, in order, repeats dropped; none when it is not in shape."""
    if game.spelled_base(fmt)[1]:
        try:
            text = game.unspell(text)
        except ValueError:
            return []
    return game.split_words(text)


def is_wrong(c, word, history):
    """True when the game would refuse the word, or it is a real word that does not fit the board."""
    return word not in c.w.valid or not game.fits(word, history)


def harvest(c, boards, generate, rounds=ROUNDS, fmt=FORMAT, log=None):
    """Ask the Proposer about every board, round by round. generate(texts) gives one answer per text.

    Returns the boards with "calls": [{"tried": [...], "words": [...]}], one per round the board was in.
    """
    out = [dict(b, calls=[]) for b in boards]
    tried = [[] for _ in boards]
    live = list(range(len(boards)))
    for rnd in range(1, rounds + 1):
        if not live:
            break
        start = time.monotonic()
        answers = generate([proposer_input(boards[i]["history"], tried[i], fmt) for i in live])
        if len(answers) != len(live):
            raise ValueError("generate must give one answer per text")
        again = []
        for i, answer in zip(live, answers):
            h = history_of(boards[i])
            on_board = {g for g, _ in h}
            words = answer_words(answer, fmt)
            out[i]["calls"].append({"tried": list(tried[i]), "words": words})
            new = [x for x in words if x not in tried[i] and x not in on_board and is_wrong(c, x, h)]
            new = new[:TRIED_MAX - len(tried[i])]
            if new:
                tried[i].extend(new)
                if len(tried[i]) < TRIED_MAX:
                    again.append(i)
        if log:
            log(f"round {rnd}: {len(live)} boards, {len(again)} go on, {time.monotonic() - start:.0f} s")
        live = again
    return [scrub(c, rec) for rec in out]


def keepable(c, x):
    """False for a string the committed data files never spell out.

    That is a held word, or a made-up string that is one letter away from a
    held word or holds a blocked run. A real word that is not held is kept.
    """
    if x in c.w.valid:
        return x not in c.w.held
    return x not in c.w.near_held and not split_rows.blocked(x)


def scrub(c, rec):
    """A harvested board as the harvest file keeps it: every call without the strings keepable() refuses.

    A call's "left_out" is how many of the words it wrote were taken out; its
    tried list loses them too. The rows never use such a string (own_wrong),
    so the rows are the same with or without this step.
    """
    calls = []
    for call in rec["calls"]:
        words = [x for x in call["words"] if keepable(c, x)]
        calls.append({"tried": [x for x in call["tried"] if keepable(c, x)], "words": words,
                      "left_out": call.get("left_out", 0) + len(call["words"]) - len(words)})
    return dict(rec, calls=calls)


def local_generate(adapter, fmt=FORMAT, log=print, eval_batch=32, eval_tokens=4096):
    """generate(texts) for harvest(): the trained Proposer on this machine, decoded greedily."""
    import train_local
    lm = train_local.LocalModel(log)
    lm.load_adapters({"proposer": adapter})
    rules = train_local.rules("proposer", fmt)
    shape = train_local.shape_key("proposer", fmt)

    def generate(texts):
        prompts = [lm.prompt_ids(rules, t) for t in texts]
        outputs, splits = lm.generate_all(shape, prompts, adapter="proposer", eval_batch=eval_batch,
                                          eval_tokens=eval_tokens)
        if splits:
            log(f"{splits} batches ran out of GPU memory and were split")
        return outputs

    return generate


# The rows.

def own_wrong(c, rec):
    """([(kind, word)], dropped): the Proposer's wrong words for a harvested board, in the order written."""
    h = history_of(rec)
    on_board = {g for g, _ in h}
    out, seen, dropped = [], set(), 0
    for call in rec["calls"]:
        for x in call["words"]:
            if x in seen or x in on_board:
                continue
            seen.add(x)
            fits = game.fits(x, h)
            if x in c.w.valid:
                if not fits and x not in c.w.held:
                    out.append((OWN_UNFIT, x))
            elif x in c.w.near_held or split_rows.blocked(x):
                dropped += 1
            else:
                out.append((OWN_FIT if fits else OWN_NONWORD, x))
    return out, dropped


def recover_row(c, rec, wrong):
    """The row for a harvested board whose usable wrong words are `wrong` (at least one)."""
    rng = random.Random(f"recover:{rec['id']}")
    h = history_of(rec)
    k = rng.randint(1, min(len(wrong), TRIED_MAX))
    fit = c.pool_lexicon.fitting(h)
    if len(fit) != rec["fit_pool"]:
        raise SystemExit(f"board {rec['id']}: {len(fit)} pool words fit, the harvest file says {rec['fit_pool']}")
    return {"id": None, "board": rec["id"], "kind": "tried", "history": rec["history"],
            "tried": [x for _, x in wrong[:k]], "tried_kinds": [kind for kind, _ in wrong[:k]],
            "fix": None, "fix_kind": None, "fix_adds": 0,
            "random": rng.sample(fit, min(game.PROPOSER_LIST, len(fit))), "az": fit[:game.PROPOSER_LIST],
            "solver": c.solver.best_of(fit), "targets": len(fit), "depth": rec["depth"],
            "fit_valid": rec["fit_valid"], "fit_pool": rec["fit_pool"], "source": rec["source"],
            "secret": rec["secret"], "unfit": rec["unfit"], "target_set": "fit_pool", "game": rec["game"]}


def rows_from(c, harvested, n=RECOVER_ROWS):
    """(rows, stats): the first n rows the harvested boards give, numbered."""
    rows, words, dropped, with_wrong = [], Counter(), 0, 0
    for rec in harvested:
        wrong, d = own_wrong(c, rec)
        dropped += d
        if not wrong:
            continue
        with_wrong += 1
        words.update(kind for kind, _ in wrong)
        if len(rows) < n:
            rows.append(recover_row(c, rec, wrong))
    if len(rows) < n:
        raise SystemExit(f"recover: only {len(rows)} boards with a usable wrong word, {n} wanted")
    for k, r in enumerate(rows, 1):
        r["id"] = f"{PREFIX}{k:05d}"
    stats = {"boards": len(harvested), "boards_with_a_usable_wrong_word": with_wrong,
             "wrong_words_by_kind": {k: words[k] for k in OWN_KINDS},
             "words_left_out_of_the_file": sum(call.get("left_out", 0) for rec in harvested for call in rec["calls"]),
             "made_up_strings_dropped": dropped,
             "calls": sum(len(rec["calls"]) for rec in harvested),
             "boards_by_rounds": dict(sorted(Counter(str(len(rec["calls"])) for rec in harvested).items()))}
    return rows, stats


def check_rows(c, rows, harvested=None):
    """Raise SystemExit when a row breaks a rule. With the harvested boards, every tried word must be one it wrote."""
    wrote = None
    if harvested is not None:
        wrote = {rec["id"]: {x for call in rec["calls"] for x in call["words"]} for rec in harvested}
    seen = set()
    for r in rows:
        rid = r["id"]
        h = history_of(r)
        key = play_rows.board_key(h)
        if not 1 <= len(h) <= play_rows.MAX_GUESSES - 1 or r["depth"] != len(h):
            raise SystemExit(f"row {rid}: depth is wrong")
        if key in c.taken:
            raise SystemExit(f"row {rid}: the board is a board of the validation or hidden boards file")
        on_board = set()
        for g, ms in h:
            on_board.add(g)
            if g in c.w.held or g not in c.w.valid:
                raise SystemExit(f"row {rid}: a held word or a non-word is on the board")
            if game.clue(g, r["secret"]) != ms or g == r["secret"]:
                raise SystemExit(f"row {rid}: the marks do not follow from the secret, or the secret is a guess")
        fit = c.pool_lexicon.fitting(h)
        if (r["fit_pool"] != len(fit) or r["fit_valid"] != len(c.valid_lexicon.fitting(h))
                or r["unfit"] != play_rows.unfit_count(h) or not 1 <= len(fit) <= FIT_MAX):
            raise SystemExit(f"row {rid}: fit counts are wrong, or the board is not tight")
        tried = r["tried"]
        if (r["kind"] != "tried" or r["fix"] is not None or r["fix_kind"] is not None or r["fix_adds"] != 0
                or r["target_set"] != "fit_pool" or not 1 <= len(tried) <= TRIED_MAX
                or len(set(tried)) != len(tried) or len(r["tried_kinds"]) != len(tried)):
            raise SystemExit(f"row {rid}: kind, fix or tried list is wrong")
        for kind, x in zip(r["tried_kinds"], tried):
            fits = game.fits(x, h)
            if x in on_board or x in c.w.held:
                raise SystemExit(f"row {rid}: tried word {x!r} is on the board or is held")
            if x in c.w.valid:
                want = None if fits else OWN_UNFIT
            elif x in c.w.near_held or split_rows.blocked(x):
                raise SystemExit(f"row {rid}: made-up string {x!r} breaks a rule")
            else:
                want = OWN_FIT if fits else OWN_NONWORD
            if kind != want:
                raise SystemExit(f"row {rid}: tried word {x!r} is not {kind}")
            if wrote is not None and x not in wrote.get(r["board"], ()):
                raise SystemExit(f"row {rid}: tried word {x!r} is not a word the Proposer wrote for the board")
        if (r["targets"] != len(fit) or r["az"] != fit[:game.PROPOSER_LIST] or r["solver"] != c.solver.best_of(fit)
                or len(r["random"]) != min(game.PROPOSER_LIST, len(fit)) or len(set(r["random"])) != len(r["random"])):
            raise SystemExit(f"row {rid}: the targets do not follow the fit_pool rule")
        for x in r["random"] + r["az"] + [r["solver"]]:
            if x not in fit or x in c.w.held or x in tried:
                raise SystemExit(f"row {rid}: target {x!r} is not a pool word that fits and was not tried")
        input_key = (json.dumps(r["history"]), tuple(tried))
        if input_key in seen:
            raise SystemExit(f"row {rid}: the same input twice")
        seen.add(input_key)


def harvest_jsonl(harvested):
    return to_jsonl(harvested)


def check_harvest(c, harvested, boards):
    """Raise SystemExit when the harvest file is not about the walk's boards, in order."""
    if len(harvested) != len(boards):
        raise SystemExit(f"harvest: {len(harvested)} boards in the file, the walk gives {len(boards)}")
    for rec, b in zip(harvested, boards):
        if {k: rec.get(k) for k in BOARD_FIELDS} != b:
            raise SystemExit(f"harvest: board {rec.get('id')} is not the walk's board {b['id']}")
        calls = rec.get("calls")
        if not isinstance(calls, list) or not 1 <= len(calls) <= ROUNDS:
            raise SystemExit(f"harvest: board {rec['id']} has no calls, or too many")
        for call in calls:
            left_out = call.get("left_out")
            if not isinstance(left_out, int) or isinstance(left_out, bool) or left_out < 0:
                raise SystemExit(f"harvest: board {rec['id']} has a call with no left_out count")
            for x in call["tried"] + call["words"]:
                if not (isinstance(x, str) and len(x) == game.SIZE and x.isascii() and x.isalpha() and x.islower()):
                    raise SystemExit(f"harvest: board {rec['id']} holds {x!r}, not a five-letter string")
                if not keepable(c, x):
                    raise SystemExit(f"harvest: board {rec['id']} spells out a string the file must leave out")


def build(words_dir=WORDS, data_dir=DATA, log=None, harvested=None, boards_n=HARVEST_BOARDS, rows_n=RECOVER_ROWS):
    """The bytes of the rows file and the manifest, by file name, from the harvest file (or the boards given)."""
    c = play_rows.Context(words_dir, data_dir)
    boards, walk_stats = tight_boards(c, boards_n, log)
    harvest_path = os.path.join(data_dir, HARVEST_FILE)
    if harvested is None:
        harvested = read_jsonl(harvest_path)
    check_harvest(c, harvested, boards)
    rows, stats = rows_from(c, harvested, rows_n)
    check_rows(c, rows, harvested)
    data = to_jsonl(rows)
    inputs = {}
    for name in INPUTS:
        folder, base = name.split("/")
        with open(os.path.join(words_dir if folder == "words" else data_dir, base), "rb") as f:
            inputs[name] = sha256(f.read())
    tried_sizes = Counter(len(r["tried"]) for r in rows)
    manifest = {
        "seeds": SEEDS,
        "harvest_boards": boards_n,
        "fit_max": FIT_MAX,
        "rounds": ROUNDS,
        "recover_rows": rows_n,
        "tried_max": TRIED_MAX,
        "list": game.PROPOSER_LIST,
        "play_mix": play_rows.PLAY_MIX,
        "format": FORMAT,
        "proposer_asked": ADAPTER_RUN,
        "walk": walk_stats,
        "harvest": stats,
        "files": {
            HARVEST_FILE: {"boards": len(harvested), "sha256": sha256(harvest_jsonl(harvested))},
            ROWS_FILE: {"rows": len(rows), "sha256": sha256(data),
                        "by_depth": split_rows.by_depth(rows),
                        "by_fit_pool": {str(k): v for k, v in sorted(Counter(r["fit_pool"] for r in rows).items())},
                        "by_source": play_rows.ordered_tally((r["source"] for r in rows), play_rows.SOURCES),
                        "by_tried_kind": play_rows.ordered_tally((k for r in rows for k in r["tried_kinds"]),
                                                                 OWN_KINDS),
                        "by_tried_words": {str(k): tried_sizes[k] for k in sorted(tried_sizes)},
                        "rows_with_a_fitting_tried_word": sum(1 for r in rows if OWN_FIT in r["tried_kinds"]),
                        "unfit_share": round(sum(1 for r in rows if r["unfit"] >= 1) / len(rows), 4)},
        },
        "inputs": inputs,
    }
    return {ROWS_FILE: data, MANIFEST: (json.dumps(manifest, indent=2) + "\n").encode("utf-8")}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the Proposer's recovery rows.")
    ap.add_argument("step", nargs="?", choices=("harvest",),
                    help="harvest: ask the trained Proposer and write the harvest file (GPU)")
    ap.add_argument("--adapter", help="harvest: the Proposer's adapter folder "
                                      f"(default fiveletter/runs/{ADAPTER_RUN}/adapter)")
    ap.add_argument("--boards", type=int, default=HARVEST_BOARDS,
                    help=f"harvest: how many tight boards (default {HARVEST_BOARDS}; another number is for a trial)")
    ap.add_argument("--out", help="harvest: where to write (default the committed harvest file)")
    ap.add_argument("--eval-batch", type=int, default=32, help="harvest: at most this many boards per generate call")
    ap.add_argument("--eval-tokens", type=int, default=4096,
                    help="harvest: about this many prompt tokens per generate call (default 4096)")
    ap.add_argument("--check", action="store_true", help="rebuild in memory and fail if a committed file differs")
    args = ap.parse_args(argv)
    def log(*parts):
        print(*parts, file=sys.stderr)

    start = time.monotonic()
    if args.step == "harvest":
        if args.check:
            ap.error("harvest takes no --check")
        adapter = args.adapter or os.path.join(HERE, "runs", ADAPTER_RUN, "adapter")
        c = play_rows.Context()
        boards, _ = tight_boards(c, args.boards, log)
        generate = local_generate(adapter, log=log, eval_batch=args.eval_batch, eval_tokens=args.eval_tokens)
        harvested = harvest(c, boards, generate, log=log)
        data = harvest_jsonl(harvested)
        path = args.out or os.path.join(DATA, HARVEST_FILE)
        with open(path, "wb") as f:
            f.write(data)
        usable = sum(1 for rec in harvested if own_wrong(c, rec)[0])
        print(f"wrote {os.path.basename(path)}: {len(harvested)} boards, {usable} with a usable wrong word, "
              f"sha256 {sha256(data)}")
        print(f"took {time.monotonic() - start:.0f} s", file=sys.stderr)
        return 0
    if args.adapter or args.out or args.boards != HARVEST_BOARDS:
        ap.error("--adapter, --boards and --out go with harvest")
    files = build(log=log)
    bad = []
    for name, data in files.items():
        path = os.path.join(DATA, name)
        if args.check:
            try:
                with open(path, "rb") as f:
                    same = f.read() == data
            except FileNotFoundError:
                same = False
            print(f"{name}: {'same' if same else 'DIFFERS'}")
            if not same:
                bad.append(name)
        else:
            with open(path, "wb") as f:
                f.write(data)
            print(f"wrote {name}: {len(data)} bytes, sha256 {sha256(data)}")
    print(f"took {time.monotonic() - start:.0f} s", file=sys.stderr)
    if bad:
        print("differs from the rebuild: " + ", ".join(bad), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
