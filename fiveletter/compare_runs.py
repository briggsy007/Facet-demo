"""Compare two finished runs of games.py on the same secrets, game by game.

    python -I fiveletter/compare_runs.py RUN_A RUN_B

RUN_A and RUN_B are run folders (each with its games.jsonl) or games.jsonl
files. One run of 185 games carries about plus or minus 11 games of chance,
so a change worth a few games cannot be seen by comparing two totals. Played
on the same secrets in the same order (and, for a fair pairing, with the same
--sample-seed), the two runs can be compared game by game instead: the games
only one of them won are the ones that tell them apart.

It prints and returns: the wins of each; the games only A won, only B won,
both and neither; the exact two-sided sign test on the games only one run
won (under "no difference", each such game is A's or B's with chance one
half); and the mean guesses of each run over the games both won. Runs whose
secrets differ, in order or in number, are refused: the pairing would mean
nothing. It also prints each run's --sample-seed (from its run.json) and
warns, on stderr, when a run has no summary.json (it stopped before its last
game, so its totals are not the run's result) or when the two runs' seeds
differ (the pairing then counts seed noise as the change's effect). Standard
library only; it reads the records, never a word list.
"""

import json
import math
import os
import sys


def read_games(path):
    """The game records of a run: path is a run folder or its games.jsonl. Every line must be whole."""
    if os.path.isdir(path):
        path = os.path.join(path, "games.jsonl")
    records = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except ValueError:
                raise ValueError(f"{path}: line {i} is not whole JSON; finish or repair the run first") from None
    return records


def run_folder(path):
    """The run folder of path: path itself, or the folder of its games.jsonl."""
    return path if os.path.isdir(path) else os.path.dirname(os.path.abspath(path))


def sample_seed_of(path):
    """The run's --sample-seed in its run.json: a number, "none" (played without it), or "unknown" (no run.json)."""
    try:
        with open(os.path.join(run_folder(path), "run.json"), encoding="utf-8") as f:
            settings = json.load(f).get("settings") or {}
    except (OSError, ValueError):
        return "unknown"
    seed = settings.get("sample_seed")
    return "none" if seed is None else seed


def warnings(path_a, path_b, name_a="A", name_b="B"):
    """What makes the pairing unfair, as plain lines: a run not finished, and seeds that differ."""
    out = []
    for name, path in ((name_a, path_a), (name_b, path_b)):
        if not os.path.exists(os.path.join(run_folder(path), "summary.json")):
            out.append(f"warning: run {name} has no summary.json: it stopped before its last game, so these "
                       "counts are not its result")
    seeds = (sample_seed_of(path_a), sample_seed_of(path_b))
    if seeds[0] != seeds[1]:
        out.append(f"warning: the runs' sample seeds differ ({name_a} {seeds[0]}, {name_b} {seeds[1]}): the "
                   "games only one won mix seed noise with the change")
    return out


def sign_test(b, c):
    """The exact two-sided sign test p-value for b games only A won against c only B won (1.0 when both are 0).

    Twice the chance of a split at least as uneven as the smaller side, under
    a fair coin over the b + c games, capped at 1.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, j) for j in range(k + 1))
    return min(1.0, 2 * tail / 2 ** n)


def compare(a, b):
    """Compare two lists of game records, game by game; a dict of the counts. ValueError when the secrets differ."""
    sa, sb = [r["secret"] for r in a], [r["secret"] for r in b]
    if sa != sb:
        if len(sa) != len(sb):
            raise ValueError(f"the runs played {len(sa)} and {len(sb)} games; compare finished runs on the same "
                             "secrets")
        at = next(i for i, (x, y) in enumerate(zip(sa, sb)) if x != y)
        raise ValueError(f"the runs' secrets differ in order, first at game {at + 1}; they cannot be paired")
    only_a = [r["secret"] for r, s in zip(a, b) if r["won"] and not s["won"]]
    only_b = [s["secret"] for r, s in zip(a, b) if s["won"] and not r["won"]]
    both = [(r, s) for r, s in zip(a, b) if r["won"] and s["won"]]
    neither = sum(1 for r, s in zip(a, b) if not r["won"] and not s["won"])

    def mean(xs):
        return round(sum(xs) / len(xs), 3) if xs else None

    return {
        "games": len(a),
        "wins_a": sum(1 for r in a if r["won"]),
        "wins_b": sum(1 for s in b if s["won"]),
        "only_a": len(only_a),
        "only_b": len(only_b),
        "both": len(both),
        "neither": neither,
        "sign_test_p": round(sign_test(len(only_a), len(only_b)), 6),
        "mean_guesses_both_a": mean([r["guesses_used"] for r, _ in both]),
        "mean_guesses_both_b": mean([s["guesses_used"] for _, s in both]),
        "only_a_secrets": only_a,
        "only_b_secrets": only_b,
    }


def report(c, name_a="A", name_b="B"):
    """The comparison as plain lines of text."""
    return "\n".join([
        f"games: {c['games']}",
        f"wins: {name_a} {c['wins_a']}, {name_b} {c['wins_b']}",
        f"only {name_a} won: {c['only_a']} {' '.join(c['only_a_secrets'])}".rstrip(),
        f"only {name_b} won: {c['only_b']} {' '.join(c['only_b_secrets'])}".rstrip(),
        f"both won: {c['both']}; neither: {c['neither']}",
        f"sign test on the {c['only_a'] + c['only_b']} games only one run won: two-sided p = {c['sign_test_p']}",
        f"mean guesses in games both won: {name_a} {c['mean_guesses_both_a']}, {name_b} {c['mean_guesses_both_b']}",
    ]) + "\n"


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2 or any(x.startswith("-") for x in argv):
        print("usage: python fiveletter/compare_runs.py RUN_A RUN_B", file=sys.stderr)
        return 2
    try:
        c = compare(read_games(argv[0]), read_games(argv[1]))
    except (OSError, ValueError, KeyError) as e:
        print(f"compare_runs.py: {e}", file=sys.stderr)
        return 1
    for line in warnings(argv[0], argv[1]):
        print(line, file=sys.stderr)
    sys.stdout.write(report(c))
    print(f"sample seed: A {sample_seed_of(argv[0])}, B {sample_seed_of(argv[1])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
