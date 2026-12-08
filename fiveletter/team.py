"""A team of narrow Models plays the five-letter word game: one move per board.

    python fiveletter/team.py --simulate --player-valid 0.3 --referee-acc 0.98 --wordcheck-acc 0.95 --k 8
    python fiveletter/team.py --simulate --grid
    python fiveletter/team.py --backend local --boards valid --limit 200 --k 8 \\
        --player-adapter fiveletter/runs/player-pairs-2000/adapter \\
        --referee-adapter fiveletter/runs/referee-spaced-8000/adapter \\
        --wordcheck-adapter fiveletter/runs/wordcheck-spaced-6000/adapter
    python -I fiveletter/team.py --backend endpoint --base-url https://api.example.com/v1 \\
        --player-model five-player --referee-model five-referee --wordcheck-model five-wordcheck

The Models:
  player     the board -> one five-letter word
  referee    one guess and one candidate word -> the five marks the guess
             would get if the candidate were the secret word
  wordcheck  five letters -> yes or no: is this a real English word

The loop is plain code with no game knowledge. It asks the player for up to
k different candidates. For each candidate, in order: if the word check is
in the team and does not say yes, the candidate is out; then the referee is
asked once per guess on the board, and its answer is compared with the marks
the board shows for that guess, as text. The first candidate that passes
every check is the move. If none passes, the move is the player's first
candidate, and the fallback is recorded. The code never computes a mark or
looks a word up while playing: the Models do. The scorer, afterwards, uses
the real rules (score.py and grader.py).

--team picks who plays: player (the player alone, one greedy answer),
player+referee, or player+referee+wordcheck. So each Model's share of the
result can be measured.

Backends answer ask(task, format, input, n=1) with a list of up to n
different answers:
  LocalBackend     the base on this machine, with one saved LoRA adapter per
                   task (train_local.py writes them), switched per call. torch
                   is imported only when this backend is made. Run without -I.
  EndpointBackend  an OpenAI-compatible chat-completions endpoint. Standard
                   library only.
  FakeBackend      answers from the real rules with set error rates, from a
                   seeded generator, for tests and --simulate.
The first answer to a question is greedy (temperature 0). When the player is
asked for more, the backend samples at --temperature with seeds 1, 2, ...,
drops repeats, and stops at n different answers or after --tries calls per
answer wanted.

The referee's and the word check's answers are kept by input, so a question
asked again (on another board or for another candidate) is not sent again.
A kept answer is still the Model's answer. --no-cache turns this off.

Writes into --out (default fiveletter/runs/team-<team>-<backend>-<boards>):
  predictions.jsonl  one {"id", "output"} per board, scored by score.py
  moves.jsonl        per board: the candidates, each one's checks, the move
  trace.jsonl        one line per Model call, in order: board, candidate,
                     task, input, output, seconds, tokens when known, and
                     whether the answer was a kept one
  summary.json       the share of valid moves and what the loop did
predictions.jsonl and moves.jsonl grow one line per board as it is played,
so a run that stops early keeps the boards it finished; summary.json is
written at the end.

--simulate plays the validation boards with FakeBackend and prints the
summary; --grid prints a table over player and referee accuracy. Nothing is
written.
"""

import argparse
import concurrent.futures
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # python -I leaves the script's folder off sys.path

import game  # noqa: E402
import score as scoring  # noqa: E402

DATA = os.path.join(HERE, "data")
WORDS = os.path.join(HERE, "words")
BOARD_FILES = {"valid": "valid.boards.jsonl", "hidden": "hidden.boards.jsonl"}
TASKS = ("player", "referee", "wordcheck")
TEAMS = ("player", "player+referee", "player+referee+wordcheck")
MAX_TOKENS = {"player": 8, "referee": 8, "wordcheck": 4}
WORD = re.compile(r"[a-z]{5}")

GRID_PLAYER = (0.1, 0.3, 0.5, 0.7)
GRID_REFEREE = (0.9, 0.95, 0.98, 0.995)

# Final failures, one per move that is not valid.
FAILURES = {
    "no_valid_candidate": "no valid candidate was proposed",
    "referee_passed_bad": "the referee passed a word that breaks a mark",
    "wordcheck_passed_nonword": "the word check passed a non-word",
    "nonword_unchecked": "a non-word passed, with no word check in the team",
    "rejected_every_valid": "the checks rejected every valid candidate",
    "not_five_letters": "the move is not five lowercase letters",
}


def team_models(team):
    if team not in TEAMS:
        raise ValueError(f"unknown team {team!r}; use one of {TEAMS}")
    return team.split("+")


def marks_text(marks):
    """The marks a board shows, as the five digits a referee writes."""
    return "".join(str(m) for m in marks)


# The trace: one line per Model call.

class Trace:
    """Every Model call, in order. Writes JSONL when given a path; keeps the current move's lines."""

    def __init__(self, path=None):
        self.f = open(path, "w", encoding="utf-8", newline="\n") if path else None
        self.context = {}
        self.count = 0
        self.move = []

    def start(self, board_id):
        self.context = {"board": board_id, "candidate": None}
        self.move = []

    def call(self, task, fmt, text, output, seconds=None, tokens_in=None, tokens_out=None, cached=False, **extra):
        self.count += 1
        line = {"call": self.count, **self.context, "task": task, "format": fmt, "input": text,
                "output": output, "seconds": None if seconds is None else round(seconds, 4),
                "tokens_in": tokens_in, "tokens_out": tokens_out, "cached": cached, **extra}
        self.move.append(line)
        if self.f:
            self.f.write(json.dumps(line, ensure_ascii=False) + "\n")
        return line

    def close(self):
        if self.f:
            self.f.close()
            self.f = None


# Backends.

class Backend:
    """ask(task, fmt, text, n=1) -> up to n different answers.

    A subclass gives calls(task, fmt, text, temperature, seeds): one answer
    per seed (seed None at temperature 0), each call recorded with record().
    """

    def __init__(self, temperature=1.0, tries=2):
        if tries < 1:
            raise ValueError("tries must be 1 or more")
        self.temperature, self.tries = temperature, tries
        self.trace = None

    def record(self, *args, **kwargs):
        if self.trace is not None:
            self.trace.call(*args, **kwargs)

    def calls(self, task, fmt, text, temperature, seeds):
        raise NotImplementedError

    def ask(self, task, fmt, text, n=1):
        answers = self.calls(task, fmt, text, 0.0, [None])
        unique = list(dict.fromkeys(answers))
        made, budget, seed = 1, n * self.tries, 1
        while len(unique) < n and made < budget:
            want = min(n - len(unique), budget - made)
            seeds = list(range(seed, seed + want))
            seed += want
            made += want
            for a in self.calls(task, fmt, text, self.temperature, seeds):
                if a not in unique:
                    unique.append(a)
        return unique[:n]


class FakeWorld:
    """The word lists and, per board, the words a fake player draws from. Loaded once, shared."""

    def __init__(self, words_dir=WORDS):
        import solver
        from make_rows import Lexicon
        self.valid_list = solver.read_words(os.path.join(words_dir, "valid.txt"))
        self.valid = set(self.valid_list)
        hold = solver.read_hold(os.path.join(words_dir, "hold.sha256"))
        self.held = {w for w in self.valid_list if solver.digest(w) in hold}
        self.near_held = {w[:i] + c + w[i + 1:] for w in self.held for i in range(game.SIZE) for c in game.LETTERS}
        self.clean = [w for w in self.valid_list if w not in self.held]
        self.lexicon = Lexicon(self.clean)
        self._boards = {}

    def board(self, text):
        """(fitting words, near misses) for a board text; never a held word.

        A near miss is a real word that fits every guess on the board but one.
        On an empty board every word fits and there are no near misses.
        """
        if text not in self._boards:
            history = game.parse(text)
            fitting = self.lexicon.fitting(history)
            near = []
            if history:
                fit = set(fitting)
                near_set = set()
                for j in range(len(history)):
                    near_set.update(self.lexicon.fitting(history[:j] + history[j + 1:]))
                near = [w for w in self.clean if w in near_set and w not in fit]
                if not near:
                    near = [w for w in self.clean if w not in fit]
            self._boards[text] = (fitting, near)
        return self._boards[text]

    def nonword(self, rng, base):
        """A one-letter change of base that is not a word, never a held word or one letter from one."""
        for _ in range(200):
            i = rng.randrange(game.SIZE)
            s = base[:i] + rng.choice(game.LETTERS) + base[i + 1:]
            if s not in self.valid and s not in self.near_held:
                return s
        return None


class FakeBackend(Backend):
    """Answers from the real rules with set error rates. For tests and --simulate only.

    player: each answer is, with chance player_valid, a random real word that
    fits the board. Otherwise it is a non-word one letter from a word that
    fits (chance nonword_share), or else a near miss: a real word that fits
    every guess but one. Draws come from one generator seeded with seed.

    referee: right with chance referee_acc; otherwise one spot of the true
    marks is changed to another mark. wordcheck: right with chance
    wordcheck_acc, else the other answer. Checker errors are fixed per input
    (seeded by the input), as a model decoding greedily would give the same
    answer to the same question every time.
    """

    def __init__(self, world, player_valid=0.3, referee_acc=0.98, wordcheck_acc=0.95, nonword_share=0.2,
                 seed=0, temperature=1.0, tries=2):
        super().__init__(temperature, tries)
        self.world = world
        self.player_valid, self.referee_acc, self.wordcheck_acc = player_valid, referee_acc, wordcheck_acc
        self.nonword_share, self.seed = nonword_share, seed
        self.rng = random.Random(seed)

    def _player(self, text):
        rng, world = self.rng, self.world
        fitting, near = world.board(text)
        if rng.random() < self.player_valid:
            return rng.choice(fitting)
        if near and rng.random() >= self.nonword_share:
            return rng.choice(near)
        return world.nonword(rng, rng.choice(fitting)) or rng.choice(near or fitting)

    def _checker_rng(self, task, text):
        return random.Random(f"{self.seed}:{task}:{text}")

    def _referee(self, text):
        guess, word = game.parse_referee(text)
        truth = game.referee_answer(guess, word)
        rng = self._checker_rng("referee", text)
        if rng.random() < self.referee_acc:
            return truth
        i = rng.randrange(game.SIZE)
        return truth[:i] + rng.choice([m for m in "012" if m != truth[i]]) + truth[i + 1:]

    def _wordcheck(self, text):
        truth = "yes" if game.parse_wordcheck(text) in self.world.valid else "no"
        if self._checker_rng("wordcheck", text).random() < self.wordcheck_acc:
            return truth
        return "no" if truth == "yes" else "yes"

    def calls(self, task, fmt, text, temperature, seeds):
        answer = {"player": self._player, "referee": self._referee, "wordcheck": self._wordcheck}[task]
        out = []
        for seed in seeds:
            a = answer(text)
            self.record(task, fmt, text, a, seconds=0.0, temperature=temperature, seed=seed)
            out.append(a)
        return out


class EndpointBackend(Backend):
    """An OpenAI-compatible chat-completions endpoint, one model name per task.

    Each call sends one user message, the input, and only these fields:
    model, messages, max_tokens, temperature, and seed when temperature is
    above 0. One answer per call: the player's extra candidates are separate
    calls at --temperature with different seeds, sent side by side. A Model
    served this way already holds its rules, so no system message is sent;
    send_rules adds the rules text as one, for an endpoint that serves a bare
    model. Calls answered 429 or 503 are tried again after the Retry-After
    time; calls that get no answer (a timeout, a dropped connection) are tried
    again after 1, 2, 4, ... seconds. The API key is read from the environment variable named by
    api_key_env.
    """

    def __init__(self, base_url, models, api_key_env="FACET_API_KEY", temperature=1.0, tries=2,
                 concurrency=8, timeout=60.0, retries=6, send_rules=False, sleep=time.sleep):
        super().__init__(temperature, tries)
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.models = dict(models)
        key = os.environ.get(api_key_env)
        if not key:
            raise SystemExit(f"set the API key in the environment variable {api_key_env}")
        self.key = key
        self.concurrency, self.timeout, self.retries = concurrency, timeout, retries
        self.send_rules, self.sleep = send_rules, sleep

    def body(self, task, fmt, text, temperature, seed):
        if task not in self.models:
            raise ValueError(f"no model name for {task}")
        messages = [{"role": "user", "content": text}]
        if self.send_rules:
            import train_local
            messages.insert(0, {"role": "system", "content": train_local.rules(task, fmt)})
        body = {"model": self.models[task], "messages": messages, "max_tokens": MAX_TOKENS[task],
                "temperature": temperature}
        if temperature > 0 and seed is not None:
            body["seed"] = seed
        return body

    def post(self, body):
        data = json.dumps(body).encode("utf-8")
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(self.url, data=data, method="POST", headers={
                "Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                if e.code not in (429, 503) or attempt == self.retries:
                    detail = e.read().decode("utf-8", "replace")[:300]
                    raise RuntimeError(f"{self.url} answered {e.code}: {detail}") from None
                wait = e.headers.get("Retry-After")
                try:
                    wait = float(wait)
                except (TypeError, ValueError):
                    wait = 2.0 ** attempt
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                # No answer at all: a timeout, a dropped connection, a name lookup that failed.
                if attempt == self.retries:
                    raise RuntimeError(f"{self.url} gave no answer: {e}") from None
                wait = 2.0 ** attempt
            self.sleep(min(max(wait, 0.0), 60.0))
        raise AssertionError("not reached")

    def _one(self, task, fmt, text, temperature, seed):
        t0 = time.time()
        reply = self.post(self.body(task, fmt, text, temperature, seed))
        seconds = time.time() - t0
        content = reply["choices"][0]["message"].get("content") or ""
        usage = reply.get("usage") or {}
        return content.strip(), seconds, usage.get("prompt_tokens"), usage.get("completion_tokens")

    def calls(self, task, fmt, text, temperature, seeds):
        if len(seeds) == 1:
            results = [self._one(task, fmt, text, temperature, seeds[0])]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(self.concurrency, len(seeds)))) as ex:
                results = list(ex.map(lambda s: self._one(task, fmt, text, temperature, s), seeds))
        out = []
        for seed, (answer, seconds, tin, tout) in zip(seeds, results):
            self.record(task, fmt, text, answer, seconds=seconds, tokens_in=tin, tokens_out=tout,
                        temperature=temperature, seed=seed)
            out.append(answer)
        return out


class LocalBackend(Backend):
    """The base on this machine with one saved LoRA adapter per task, switched per call.

    adapters maps a task to an adapter folder, or to "base" for the plain
    base. The rules text for the task and format is the system message, as in
    training. Decoding is held to the task's shape. The player's extra
    candidates are sampled in one batch per round, seeded with the round's
    first seed; each is one trace line, with the batch's seconds shared out.
    """

    def __init__(self, adapters, temperature=1.0, tries=2, log=print):
        super().__init__(temperature, tries)
        import train_local
        self.tl = train_local
        self.lm = train_local.LocalModel(log)
        self.names = {}
        load = {}
        for task, path in adapters.items():
            if path == train_local.BASE_ADAPTER:
                self.names[task] = train_local.BASE_ADAPTER
            else:
                self.names[task] = task
                load[task] = path
        if load:
            self.lm.load_adapters(load)
        else:
            self.lm.to_device()
        self._prompts = {}

    def calls(self, task, fmt, text, temperature, seeds):
        if task not in self.names:
            raise ValueError(f"no adapter for {task}")
        key = (task, fmt, text)
        if key not in self._prompts:
            if len(self._prompts) > 20000:
                self._prompts.clear()
            self._prompts[key] = self.lm.prompt_ids(self.tl.rules(task, fmt), text)
        prompt = self._prompts[key]
        t0 = time.time()
        if temperature > 0:
            seqs = self.lm.generate(task, [prompt], adapter=self.names[task], temperature=temperature,
                                    seed=seeds[0], n=len(seeds))[0]
        else:
            seqs = [self.lm.generate(task, [prompt], adapter=self.names[task])[0][0] for _ in seeds]
        seconds = (time.time() - t0) / len(seeds)
        out = []
        for m, (answer, used) in enumerate(seqs):
            self.record(task, fmt, text, answer, seconds=seconds, tokens_in=len(prompt), tokens_out=used,
                        temperature=temperature, seed=seeds[0], sample=m)
            out.append(answer)
        return out


# The loop.

def play_move(history, backends, k=8, team=TEAMS[-1], formats=None, trace=None, cache=None):
    """One move on a board: what the team plays, and why.

    history: the board's guesses and their marks, oldest first. backends: one
    Backend for all three tasks, or {task: Backend}. k: the most candidates
    asked of the player (the player alone asks for one). formats: {task:
    format}; default pairs for the player, spaced for the checkers. cache: a
    dict to keep checker answers by input, or None.
    """
    models = team_models(team)
    formats = {"player": "pairs", "referee": "spaced", "wordcheck": "spaced", **(formats or {})}
    if not isinstance(backends, dict):
        backends = {t: backends for t in TASKS}
    if trace is None:
        trace = Trace()
    for t in models:
        backends[t].trace = trace

    def check(task, text):
        key = (task, formats[task], text)
        if cache is not None and key in cache:
            trace.call(task, formats[task], text, cache[key], seconds=0.0, tokens_in=0, tokens_out=0, cached=True)
            return cache[key]
        answer = backends[task].ask(task, formats[task], text, 1)[0]
        if cache is not None:
            cache[key] = answer
        return answer

    board = game.render(history, formats["player"])
    raw = backends["player"].ask("player", formats["player"], board, 1 if models == ["player"] else k)
    candidates = list(dict.fromkeys(a for a in raw if isinstance(a, str) and WORD.fullmatch(a)))
    record = {"raw": raw, "candidates": candidates, "checks": [], "chosen": None, "fallback": False}
    if models == ["player"]:
        record["move"] = raw[0] if raw else ""
        record["chosen"] = 0 if candidates and raw[0] == candidates[0] else None
        return record
    for i, c in enumerate(candidates):
        trace.context["candidate"] = i
        result = {"candidate": c, "wordcheck": None, "referee": [], "passed": False, "why": None}
        record["checks"].append(result)
        if "wordcheck" in models:
            result["wordcheck"] = check("wordcheck", game.render_wordcheck(c, formats["wordcheck"]))
            if result["wordcheck"] != "yes":
                result["why"] = "the word check did not say yes"
                continue
        for n, (guess, marks) in enumerate(history, 1):
            said = check("referee", game.render_referee(guess, c, formats["referee"]))
            result["referee"].append(said)
            if said != marks_text(marks):
                result["why"] = f"guess {n}: the referee gave {said}, the board shows {marks_text(marks)}"
                break
        else:
            result["passed"] = True
            record["chosen"] = i
            record["move"] = c
            break
    trace.context["candidate"] = None
    if record["chosen"] is None:
        record["fallback"] = True
        record["move"] = candidates[0] if candidates else (raw[0] if raw else "")
    return record


def play_boards(boards, backends, k, team, formats=None, trace=None, cache=None, done=None):
    """play_move on every board; each record also holds its board id and its trace lines.

    done, when given, is called with each record as soon as its board is played.
    """
    trace = trace or Trace()
    records = []
    for b in boards:
        trace.start(b["id"])
        r = play_move(b["history"], backends, k, team, formats, trace, cache)
        r["id"] = b["id"]
        r["calls"] = trace.move
        records.append(r)
        if done:
            done(r)
    return records


# Scoring afterwards, with the real rules.

def judge(boards, records, team, fmt, valid_words, grader=None):
    """The summary of a run: the share of valid moves and what the loop did."""
    models = team_models(team)
    grader = grader or scoring.load_grader()
    lines = [json.dumps({"id": r["id"], "output": r["move"]}, ensure_ascii=False) + "\n" for r in records]
    result = scoring.score(boards, lines, fmt, grader)
    n = len(records)

    def ok(word, history):
        return isinstance(word, str) and word in valid_words and game.fits(word, history)

    failures = dict.fromkeys(FAILURES, 0)
    first_valid = changed = changed_to_valid = fell_back = any_valid = 0
    calls = {t: 0 for t in models}
    kept = {t: 0 for t in models}
    tokens = {"in": 0, "out": 0, "known": True}
    seconds = 0.0
    for b, r in zip(boards, records):
        h = [(g, tuple(int(m) for m in ms)) for g, ms in b["history"]]
        valid_cands = [c for c in r["candidates"] if ok(c, h)]
        first = r["raw"][0] if r["raw"] else None
        first_valid += ok(first, h)
        any_valid += bool(valid_cands)
        fell_back += r["fallback"]
        if not r["fallback"] and r["move"] != first:
            changed += 1
            changed_to_valid += ok(r["move"], h) and not ok(first, h)
        for line in r["calls"]:
            if line["cached"]:
                kept[line["task"]] += 1
                continue
            calls[line["task"]] += 1
            seconds += line["seconds"] or 0.0
            if line["tokens_in"] is None or line["tokens_out"] is None:
                tokens["known"] = False
            else:
                tokens["in"] += line["tokens_in"]
                tokens["out"] += line["tokens_out"]
        move = r["move"]
        if ok(move, h):
            continue
        if not (isinstance(move, str) and WORD.fullmatch(move)):
            kind = "not_five_letters"
        elif r["fallback"] or models == ["player"]:
            kind = "rejected_every_valid" if valid_cands else "no_valid_candidate"
        elif move not in valid_words:
            kind = "wordcheck_passed_nonword" if "wordcheck" in models else "nonword_unchecked"
        else:
            kind = "referee_passed_bad"
        failures[kind] += 1
    if result["valid"] != n - sum(failures.values()):
        raise AssertionError("the grader and the rules disagree on a move")

    def per_move(x):
        return round(x / n, 3) if n else None

    return {
        "team": team,
        "boards": n,
        "valid": result["valid"],
        "share": result["share"],
        "wilson95": result["wilson95"],
        "first_candidate_valid": {"moves": first_valid, "share": per_move(first_valid),
                                  "wilson95": scoring.wilson(first_valid, n)},
        "some_candidate_valid": any_valid,
        "loop_changed_move": changed,
        "changed_to_valid": changed_to_valid,
        "fell_back": fell_back,
        "candidates_per_move": per_move(sum(len(r["candidates"]) for r in records)),
        "calls_per_move": {**{t: per_move(c) for t, c in calls.items()}, "all": per_move(sum(calls.values()))},
        "kept_answers_per_move": {t: per_move(c) for t, c in kept.items() if t != "player"},
        "tokens_per_move": ({"in": per_move(tokens["in"]), "out": per_move(tokens["out"])}
                            if tokens["known"] else None),
        "seconds_per_move": per_move(seconds),
        "failures": failures,
        "failure_meaning": FAILURES,
        "score": result,
    }


def read_boards(which, limit=0, data_dir=DATA):
    boards = scoring.read_boards(os.path.join(data_dir, BOARD_FILES[which]))
    return boards[:limit] if limit else boards


def simulate(boards, world, team, k, player_valid, referee_acc, wordcheck_acc, seed=0, grader=None, cache=True):
    fake = FakeBackend(world, player_valid, referee_acc, wordcheck_acc, seed=seed)
    records = play_boards(boards, fake, k, team, cache={} if cache else None)
    return judge(boards, records, team, "pairs", world.valid, grader)


def grid(boards, world, k, wordcheck_acc, seed=0, out=print):
    grader = scoring.load_grader()
    alone_share = {}
    head = "| player valid | alone | " + " | ".join(f"referee {a}" for a in GRID_REFEREE) + " |"
    for team in ("player+referee", "player+referee+wordcheck"):
        title = "player + referee" if team == "player+referee" else f"player + referee + word check ({wordcheck_acc})"
        out(f"\n{title}, k = {k}, {len(boards)} validation boards: share of valid moves\n")
        out(head)
        out("|---" * (len(GRID_REFEREE) + 2) + "|")
        for p in GRID_PLAYER:
            if p not in alone_share:
                alone_share[p] = simulate(boards, world, "player", k, p, 1.0, 1.0, seed, grader)["share"]
            alone = alone_share[p]
            cells = [simulate(boards, world, team, k, p, a, wordcheck_acc, seed, grader)["share"]
                     for a in GRID_REFEREE]
            out(f"| {p} | {alone:.3f} | " + " | ".join(f"{c:.3f}" for c in cells) + " |")


def main(argv=None):
    ap = argparse.ArgumentParser(description="A team of narrow Models plays one move per board.")
    ap.add_argument("--boards", default="valid", choices=sorted(BOARD_FILES), help="which boards (default valid)")
    ap.add_argument("--limit", type=int, default=0, help="play the first N boards (default: all)")
    ap.add_argument("--k", type=int, default=8, help="the most candidates asked of the player (default 8)")
    ap.add_argument("--team", default=TEAMS[-1], choices=TEAMS, help="who plays (default all three)")
    ap.add_argument("--backend", default="local", choices=("local", "endpoint", "fake"))
    ap.add_argument("--player-format", default="pairs", choices=game.FORMATS, help="the board format (default pairs)")
    ap.add_argument("--referee-format", default="spaced", choices=game.TEAM_FORMATS,
                    help="the referee's input format (default spaced)")
    ap.add_argument("--wordcheck-format", default="spaced", choices=game.TEAM_FORMATS,
                    help="the word check's input format (default spaced)")
    ap.add_argument("--temperature", type=float, default=1.0, help="for the player's extra candidates (default 1.0)")
    ap.add_argument("--tries", type=int, default=2, help="player calls per candidate wanted, at most (default 2)")
    ap.add_argument("--no-cache", action="store_true", help="send every checker question, even one asked before")
    ap.add_argument("--out", help="output folder (default fiveletter/runs/team-<team>-<backend>-<boards>)")
    loc = ap.add_argument_group("local backend")
    for t in TASKS:
        loc.add_argument(f"--{t}-adapter", help=f"the {t}'s saved LoRA folder, or base for the plain base")
    end = ap.add_argument_group("endpoint backend")
    end.add_argument("--base-url", help="e.g. https://api.example.com/v1")
    end.add_argument("--api-key-env", default="FACET_API_KEY", help="the environment variable with the key")
    for t in TASKS:
        end.add_argument(f"--{t}-model", help=f"the {t}'s model name; pin a version where the endpoint allows it")
    end.add_argument("--concurrency", type=int, default=8, help="player calls in flight at once (default 8)")
    end.add_argument("--send-rules", action="store_true", help="send the rules text as a system message")
    fake = ap.add_argument_group("fake backend and simulation")
    fake.add_argument("--simulate", action="store_true", help="play the boards with the fake backend; print only")
    fake.add_argument("--grid", action="store_true", help="with --simulate: print the table over accuracies")
    fake.add_argument("--player-valid", type=float, default=0.3, help="chance a candidate is valid (default 0.3)")
    fake.add_argument("--referee-acc", type=float, default=0.98, help="referee accuracy (default 0.98)")
    fake.add_argument("--wordcheck-acc", type=float, default=0.95, help="word check accuracy (default 0.95)")
    fake.add_argument("--seed", type=int, default=0, help="the fake backend's seed (default 0)")
    args = ap.parse_args(argv)
    if args.k < 1 or args.limit < 0 or args.tries < 1:
        ap.error("--k and --tries must be 1 or more, --limit 0 or more")
    boards = read_boards(args.boards, args.limit)
    models = team_models(args.team)

    if args.simulate:
        world = FakeWorld()
        if args.grid:
            grid(boards, world, args.k, args.wordcheck_acc, args.seed)
            return 0
        s = simulate(boards, world, args.team, args.k, args.player_valid, args.referee_acc, args.wordcheck_acc,
                     args.seed, cache=not args.no_cache)
        s.pop("score")
        s.pop("failure_meaning")
        sys.stdout.buffer.write((json.dumps(s, indent=2) + "\n").encode("utf-8"))
        return 0

    formats = {"player": args.player_format, "referee": args.referee_format, "wordcheck": args.wordcheck_format}
    if args.backend == "local":
        adapters = {}
        for t in models:
            path = getattr(args, f"{t}_adapter")
            if not path:
                ap.error(f"--backend local needs --{t}-adapter (a folder, or base)")
            adapters[t] = path
        backend = LocalBackend(adapters, args.temperature, args.tries)
    elif args.backend == "endpoint":
        names = {t: getattr(args, f"{t}_model") for t in models}
        if not args.base_url or not all(names.values()):
            ap.error("--backend endpoint needs --base-url and a --<task>-model for each Model in the team")
        backend = EndpointBackend(args.base_url, names, args.api_key_env, args.temperature, args.tries,
                                  args.concurrency, send_rules=args.send_rules)
    else:
        backend = FakeBackend(FakeWorld(), args.player_valid, args.referee_acc, args.wordcheck_acc,
                              seed=args.seed, temperature=args.temperature, tries=args.tries)

    out = args.out or os.path.join(HERE, "runs", f"team-{args.team.replace('+', '-')}-{args.backend}-{args.boards}")
    os.makedirs(out, exist_ok=True)
    trace = Trace(os.path.join(out, "trace.jsonl"))
    # predictions.jsonl and moves.jsonl get one line per board as it is played, so a run
    # that stops early keeps the boards it finished.
    preds = open(os.path.join(out, "predictions.jsonl"), "w", encoding="utf-8", newline="\n")
    moves = open(os.path.join(out, "moves.jsonl"), "w", encoding="utf-8", newline="\n")

    def done(r):
        preds.write(json.dumps({"id": r["id"], "output": r["move"]}, ensure_ascii=False) + "\n")
        moves.write(json.dumps({k: v for k, v in r.items() if k != "calls"}, ensure_ascii=False) + "\n")
        preds.flush()
        moves.flush()

    t0 = time.time()
    try:
        records = play_boards(boards, backend, args.k, args.team, formats, trace,
                              None if args.no_cache else {}, done)
    finally:
        trace.close()
        preds.close()
        moves.close()
    took = time.time() - t0
    import solver
    valid_words = set(solver.read_words(os.path.join(WORDS, "valid.txt")))
    summary = judge(boards, records, args.team, args.player_format, valid_words)
    summary["run"] = {"backend": args.backend, "boards_file": args.boards, "k": args.k, "formats": formats,
                      "temperature": args.temperature, "tries": args.tries, "cache": not args.no_cache,
                      "seconds": round(took, 1)}
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(summary, indent=2) + "\n")
    print(f"share valid: {summary['valid']}/{summary['boards']} = {summary['share']} (95% {summary['wilson95']}); "
          f"first candidate valid {summary['first_candidate_valid']['share']}; fell back {summary['fell_back']}")
    print("calls per move:", json.dumps(summary["calls_per_move"]))
    print("failures:", json.dumps({k: v for k, v in summary["failures"].items() if v}))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
