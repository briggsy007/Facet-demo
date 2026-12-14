"""Train one Model of the team on your own machine, then score it.

    python fiveletter/train_local.py --task referee --format spaced --no-train --eval-rows 100
    python fiveletter/train_local.py --task referee --format spaced --rows 8000
    python fiveletter/train_local.py --task wordcheck --format spaced --rows 6000
    python fiveletter/train_local.py --task player --format pairs --rows 2000
    python fiveletter/train_local.py --task referee --format spaced --rows 8000 --eval-file hidden
    python fiveletter/train_local.py --task reader --format pairs-notes --rows 2000
    python fiveletter/train_local.py --task proposer --format notes-list-random --rows 2000

The team has three Models, each for one narrow task:
  player     the board -> one five-letter word
  referee    one guess and one candidate word -> the five marks the guess
             would get if the candidate were the secret word
  wordcheck  five letters -> yes or no: is this a real English word

The split team (see game.py) replaces the player with two Models:
  reader     the board -> short notes that hold everything the board says
  proposer   the notes and the words already tried -> a list of common words
             that fit the notes (or one word, by format)
Their formats name two things at once: the Reader's is <board>-<notes form>
(pairs-notes, split-regex-bare, ...), the Proposer's <notes form>-<target>
(notes-list-random, regex-one-solver, ...). The Proposer's training input is
always the notes code computes from the board (gold notes). No results are
measured yet for either.

This is pilot_local.py made generic: the same base, tokenizer, LoRA settings
and training loop, for any of the three tasks. Run it with the Python that
has torch, transformers and peft (for example the repo's .venv), and without
-I, because -I also hides the user's site-packages, where some installs keep
torch's own dependencies.

The model is Qwen/Qwen3.5-0.8B. The tokenizer and chat template come from the
public adapter halfspacelabs/facet-massive-qwen3.5-0.8b, and so do the LoRA
settings: rank, alpha, dropout and target modules are read from its
adapter_config.json at run time. The base is the commit named in that
config, loaded as the text-only model class.

Training. Each row is one chat: the system message is the task's rules text
for the format (game.INSTRUCTIONS or game.TEAM_INSTRUCTIONS, the text
export.py --instructions prints), the user message is the row's input (the
text export.py writes), the assistant message is its output. Loss is on the
output and the end-of-turn token only. AdamW, learning rate 2e-4, a short
warmup, then a linear decay to zero; an effective batch of 16 through
gradient accumulation; bf16 autocast when the GPU supports it; activation
checkpointing, so 8 rows a pass fit on a 4 GB card (4 for the reader, whose
rows are longer). The training rows are the
first --rows rows of the task's training file after a shuffle with a fixed
seed. Thinking is off: the chat template's generation prompt already closes
an empty thinking block.

Scoring. Greedy decoding held to the task's output shape, the way a server
with schema-constrained output would do it:
  player     ^[a-z]{5}$
  referee    ^[012]{5}$
  wordcheck  exactly yes or no
  reader     characters of game.READER_CHARS only, no space first or last
             and never two in a row, at most game.READER_MAX_TOKENS tokens
  proposer   ^[a-z]{5}( [a-z]{5}){0,7}$ for the list targets, ^[a-z]{5}$
             for the one-word targets
  spelled    ^[a-z]( [a-z]){4}$ for one word (the player's -spelled
             formats and the Proposer's one-word ones), and
             ^[a-z]( [a-z]){4}(, [a-z]( [a-z]){4}){0,7}$ for a list, one
             letter per token (SpelledShape)
Each shape is a small automaton over characters (Shape below). From it, one
table per shape gives the tokens allowed next for each state, built once from
the vocabulary: a token is allowed when every character of its text leads on
from the state, and the end-of-turn token only where the output may end. So
every output has the right shape, and the score measures only whether it is
right. The old shapes read the tokenizer's raw piece strings, where a space
is a marker character, so no piece with a space is ever allowed. The reader
and proposer shapes must write spaces, so they read each token's decoded text
instead (" globe" for the piece that starts with the space marker).

The reader is scored by score_reader: exact notes, and, by the words of
valid.txt each side lets through, notes too strict (they rule out a word
that fits the board) or too loose (they let through one that does not). The
proposer is scored by score_proposer: recall (some listed word is a real
word that fits the board), the first word, and how often the words obey the
fixed letters, the needed letters and the banned spots of the notes.

A spelled format (pairs-spelled, notes-list-random-spelled, ...) trains on
the same rows with the answer written one letter per token: "g l o b e", or
"g l o b e, s l o p e" for a list. A model writes a plain word as one or two
whole tokens, so it cannot see its letters; spelled, each letter is a token
it wrote. Scoring turns the spelled answer back into plain words
(game.unspell) and scores them with exactly the plain format's code; an
answer not in the spelled shape counts as off shape.

    python fiveletter/train_local.py --task proposer --format notes-one-random-spelled --rows 2000
    python fiveletter/train_local.py --task player --format pairs-spelled --rows 2000

--mix NAME trains on a named training set for whole games under the
standard rules (play_rows.mix_rows: games, games+drill-strict,
games+drill-full for the proposer, reader-games for the reader) in place of
the task's training file; --rows is its size. The run folder is then
fiveletter/runs/<task>-<format>-<mix>-<rows>, with + written as -.

    python fiveletter/train_local.py --task proposer --format notes-list-random-spelled --mix games+drill-strict --rows 11000
    python fiveletter/train_local.py --task reader --format pairs-notes --mix reader-games --rows 10000

Writes into --out (default fiveletter/runs/<task>-<format>-<rows>, with
-hidden added when scoring the hidden rows):
  predictions.jsonl  one {"id", "output"} per eval row, in file order
  score.json         the task's scores plus run facts (rows, epochs, steps,
                     seconds, tokens per row, peak GPU memory). The player is
                     scored by score.py; the referee, the word check, the
                     reader and the proposer by score_referee,
                     score_wordcheck, score_reader and score_proposer below.
  log.txt            everything this script printed
  adapter/           the trained LoRA (on by default; --no-save-adapter to skip).
                     team.py loads it with --<task>-adapter.
  checkpoint.pt      while training, every --checkpoint-minutes (default 15) and
                     after the last step: what training needs to go on exactly
                     where it was. Removed once score.json is written.

Restarts. Run the same command again after a crash or a restart and training
goes on from the checkpoint, when the checkpoint is for the same run (task,
format, mix, rows, epochs, batch, lr, the tokenised rows, this file's seed,
batch and warmup, the LoRA's settings, ...); log.txt is appended to, and
score.json says how many times the run was resumed. A
checkpoint for another run, or one that cannot be read, is reported and
ignored. --no-resume starts afresh; --checkpoint-minutes 0 saves none. A run
that is never stopped trains exactly as it would with no checkpoints.

The Hugging Face hub is used offline unless HF_HUB_OFFLINE is set to 0, and
hub kernels are off unless USE_HUB_KERNELS is set to YES.

Nothing here imports torch until a model is loaded, so the shapes and the
scoring functions can be used and tested with the standard library alone.
"""

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # python -I leaves the script's folder off sys.path

import export  # noqa: E402
import game  # noqa: E402
import score as scoring  # noqa: E402

REPO = "halfspacelabs/facet-massive-qwen3.5-0.8b"  # tokenizer, chat template, LoRA settings
BASE = "Qwen/Qwen3.5-0.8B"
DATA = os.path.join(HERE, "data")

WORDS = os.path.join(HERE, "words")

TASKS = ("player", "referee", "wordcheck")
SPLIT_TASKS = game.SPLIT_TASKS  # reader, proposer
ALL_TASKS = TASKS + SPLIT_TASKS
TASK_FORMATS = {"player": game.FORMATS, "referee": game.TEAM_FORMATS, "wordcheck": game.TEAM_FORMATS,
                "reader": game.READER_FORMATS, "proposer": game.PROPOSER_FORMATS}
# The spelled formats: the same rows, the answer written one letter per token ("g l o b e").
SPELLED_TASK_FORMATS = {"player": game.PLAYER_SPELLED_FORMATS, "proposer": game.PROPOSER_SPELLED_FORMATS}
DEFAULT_ROWS = {"player": 2000, "referee": 8000, "wordcheck": 6000, "reader": 10000, "proposer": 11000}
# Training rows per forward pass. The Reader's rows are about twice the
# player's tokens (its rules text is longer), so 8 of them do not fit on a
# 4 GB card; 4 do. The effective batch stays EFFECTIVE_BATCH either way.
DEFAULT_BATCH = {"player": 8, "referee": 8, "wordcheck": 8, "reader": 4, "proposer": 8}
FILES = {
    "player": {"train": "train.boards.jsonl", "valid": "valid.boards.jsonl", "hidden": "hidden.boards.jsonl"},
    "referee": {"train": "referee.train.jsonl", "valid": "referee.valid.jsonl", "hidden": "referee.hidden.jsonl"},
    "wordcheck": {"train": "wordcheck.train.jsonl", "valid": "wordcheck.valid.jsonl",
                  "hidden": "wordcheck.hidden.jsonl"},
    "reader": {"train": "reader.train.jsonl", "valid": "reader.valid.jsonl", "hidden": "reader.hidden.jsonl"},
    "proposer": {"train": "proposer.train.jsonl", "valid": "proposer.valid.jsonl",
                 "hidden": "proposer.hidden.jsonl"},
}
TIGHT = 5  # a board is tight when at most this many valid.txt words fit it
EVAL_FILES = ("valid", "hidden")
BASE_ADAPTER = "base"  # the adapter name that means the plain base, with no LoRA

SHUFFLE_SEED = 20261207  # picks the training rows
TRAIN_SEED = 7  # LoRA init and epoch order
EFFECTIVE_BATCH = 16
WARMUP_SHARE = 0.05  # of all optimizer steps, at least one step


# Output shapes and their token tables. Standard library only.

class Shape:
    """An output shape: a small automaton over characters.

    states[s] maps a character to the state it leads to. The output starts in
    state 0 and may end in any state of accept. The automaton has no loops, so
    every output is short.

    decoded says what the token table is built over: False (the old shapes)
    for the tokenizer's raw piece strings, True for each token's decoded
    text, which a shape with spaces needs. max_tokens is the most new tokens
    a generate call writes, the end-of-turn token included.
    """

    def __init__(self, name, states, accept):
        self.name = name
        self.states = [dict(s) for s in states]
        self.accept = frozenset(accept)
        self.alphabet = frozenset(c for s in self.states for c in s)
        self.max_chars = self._longest(0, set())
        self.decoded = False
        self.max_tokens = self.max_chars + 1

    def _longest(self, s, path):
        if s in path:
            raise ValueError(f"shape {self.name!r} has a loop")
        nexts = set(self.states[s].values())
        return max((1 + self._longest(n, path | {s}) for n in nexts), default=0)

    @classmethod
    def spots(cls, name, classes):
        """One character per spot, from that spot's class: spots("x", ["ab", "01"]) is ^[ab][01]$."""
        states = [{c: i + 1 for c in chars} for i, chars in enumerate(classes)] + [{}]
        return cls(name, states, {len(classes)})

    @classmethod
    def choice(cls, name, words):
        """Exactly one of the words."""
        states, accept = [{}], set()
        for w in words:
            s = 0
            for c in w:
                if c not in states[s]:
                    states.append({})
                    states[s][c] = len(states) - 1
                s = states[s][c]
            accept.add(s)
        return cls(name, states, accept)

    @classmethod
    def word_list(cls, name, max_words):
        """1 to max_words words of five lowercase letters, one space between: ^[a-z]{5}( [a-z]{5}){0,max_words-1}$.

        Six states per word: five letters, then the state after the fifth
        letter, where the output may end or a space starts the next word.
        """
        states, accept = [], set()
        for _ in range(max_words):
            if states:
                states[-1][" "] = len(states)
            for _ in range(game.SIZE):
                states.append({c: len(states) + 1 for c in game.LETTERS})
            states.append({})
            accept.add(len(states) - 1)
        return cls(name, states, accept)

    def walk(self, text, state=0):
        """The state after text, from state; None when text cannot follow."""
        for c in text:
            state = self.states[state].get(c)
            if state is None:
                return None
        return state

    def matches(self, text):
        return isinstance(text, str) and self.walk(text) in self.accept

    def table(self, pieces):
        """For each state, {token id: next state} for every token whose text can follow.

        pieces[t] is the text of token t. For a shape with no space the
        tokenizer's own piece strings will do: in a byte-level vocabulary a
        letter or a digit is itself, and a piece with a space marker or any
        other character is never allowed. A shape with spaces needs the
        decoded texts (LocalModel.token_texts). A text with a character
        outside the shape's alphabet, such as the replacement character "\\ufffd"
        of a piece that holds part of a multi-byte letter, is never allowed.
        """
        out = [{} for _ in self.states]
        for t, p in enumerate(pieces):
            if not isinstance(p, str) or not p or not set(p) <= self.alphabet:
                continue
            for s in range(len(self.states)):
                n = self.walk(p, s)
                if n is not None:
                    out[s][t] = n
        for s, nexts in enumerate(out):
            if not nexts and s not in self.accept and self._reachable(s):
                raise ValueError(f"shape {self.name!r}: no token can follow state {s}")
        return out

    def _reachable(self, target):
        seen, todo = {0}, [0]
        while todo:
            s = todo.pop()
            for n in self.states[s].values():
                if n not in seen:
                    seen.add(n)
                    todo.append(n)
        return target in seen

    def allowed(self, table, state, end_id):
        """The token ids that may come next in state: the table's, plus end where the output may end."""
        out = set(table[state])
        if state in self.accept:
            out.add(end_id)
        return out

    def state_after(self, table, token_ids):
        """The state after these tokens; None when one of them was not allowed."""
        s = 0
        for t in token_ids:
            s = table[s].get(t)
            if s is None:
                return None
        return s


class CharsetShape(Shape):
    """Any text of the given characters, at most max_chars long: no space first
    or last, and never two spaces in a row.

    Three states: 0 at the start, 1 after any other character (the output may
    end here), 2 after a space. Unlike Shape it loops, so the length is held
    by max_tokens in generate and checked by matches; an output cut off at
    max_tokens may not match.
    """

    def __init__(self, name, chars, max_chars, max_tokens):
        rest = {c: 1 for c in chars if c != " "}
        self.name = name
        self.states = [dict(rest), {**rest, **({" ": 2} if " " in chars else {})}, dict(rest)]
        self.accept = frozenset({1})
        self.alphabet = frozenset(chars)
        self.max_chars = max_chars
        self.decoded = False
        self.max_tokens = max_tokens

    def matches(self, text):
        return isinstance(text, str) and 0 < len(text) <= self.max_chars and self.walk(text) in self.accept


class SpelledShape(Shape):
    """1 to max_words words, each spelled one letter per token, a comma and a space between words:
    ^[a-z]( [a-z]){4}(, [a-z]( [a-z]){4}){0,max_words-1}$.

    The characters make an automaton like Shape.word_list's. The token table
    allows only three kinds of token, so every letter the Model writes is a
    token of its own, the way the tokenizer splits a spelled answer: a bare
    letter ("g") for the first letter of the answer, a space and a letter
    (" l") for every other letter, the first letter of a later word included,
    and a comma (",") after the fifth letter of a word. So "g l o b e, s l o p e"
    is written g, " l", " o", " b", " e", ",", " s", " l", " o", " p", " e".
    No other token is ever allowed: not a lone space, not a word, not ", ".
    max_tokens is one token per letter and comma, plus the end-of-turn token.
    """

    def __init__(self, name, max_words):
        states, accept = [], set()
        for _ in range(max_words):
            if states:
                states[-1][","] = len(states)
                states.append({" ": len(states) + 1})
            for i in range(game.SIZE):
                if i:
                    states.append({" ": len(states) + 1})
                states.append({c: len(states) + 1 for c in game.LETTERS})
            states.append({})
            accept.add(len(states) - 1)
        super().__init__(name, states, accept)
        self.decoded = True
        self.units = frozenset(game.LETTERS) | {" " + c for c in game.LETTERS} | {","}
        self.max_tokens = game.SIZE * max_words + (max_words - 1) + 1

    def table(self, pieces):
        """Shape.table over the tokens whose text is one unit: a letter, a space and a letter, or a comma."""
        return super().table([p if p in self.units else None for p in pieces])


def _decoded(shape, max_tokens=None):
    """The shape, with its token table built over decoded token texts."""
    shape.decoded = True
    if max_tokens is not None:
        shape.max_tokens = max_tokens
    return shape


SHAPES = {
    "player": Shape.spots("five lowercase letters", [game.LETTERS] * game.SIZE),
    "referee": Shape.spots("five marks", ["012"] * game.SIZE),
    "wordcheck": Shape.choice("yes or no", game.WORDCHECK_ANSWERS),
    "reader": _decoded(CharsetShape("notes", game.READER_CHARS, game.READER_MAX_CHARS, game.READER_MAX_TOKENS)),
    "proposer-list": _decoded(Shape.word_list(f"up to {game.PROPOSER_LIST} words", game.PROPOSER_LIST),
                              game.PROPOSER_MAX_TOKENS),
    "proposer-one": _decoded(Shape.spots("one word", [game.LETTERS] * game.SIZE)),
}
# The shapes of the spelled formats, keyed by the plain format's key with -spelled after it.
SPELLED_SHAPES = {
    "player-spelled": SpelledShape("five letters, spelled", 1),
    "proposer-list-spelled": SpelledShape(f"up to {game.PROPOSER_LIST} words, spelled", game.PROPOSER_LIST),
    "proposer-one-spelled": SpelledShape("one word, spelled", 1),
}
ALL_SHAPES = {**SHAPES, **SPELLED_SHAPES}


def shape_key(task, fmt):
    """The ALL_SHAPES key for a task and format: the task itself for player, referee
    and wordcheck; "reader"; "proposer-list" or "proposer-one" by the
    Proposer format's target. A spelled format's key is its base format's key
    with -spelled after it: "player-spelled", "proposer-list-spelled"."""
    base, spelled = game.spelled_base(fmt)
    if spelled:
        if fmt not in SPELLED_TASK_FORMATS.get(task, ()):
            raise ValueError(f"task {task!r} takes no spelled format {fmt!r}")
        return shape_key(task, base) + "-" + game.SPELLED
    if task == "reader":
        game.reader_format_parts(fmt)
        return "reader"
    if task == "proposer":
        target = game.proposer_format_parts(fmt)[2]
        return "proposer-list" if target.startswith("list") else "proposer-one"
    if task in TASKS:
        return task
    raise ValueError(f"unknown task {task!r}; use one of {ALL_TASKS}")


def rules(task, fmt):
    """The rules text a task's Model gets as its system message."""
    return export.instructions("board" if task == "player" else task, fmt)


def task_formats(task):
    """Every format a task takes: TASK_FORMATS[task], then its spelled formats."""
    return TASK_FORMATS[task] + SPELLED_TASK_FORMATS.get(task, ())


def check_task_format(task, fmt):
    if task not in ALL_TASKS:
        raise ValueError(f"unknown task {task!r}; use one of {ALL_TASKS}")
    if fmt not in task_formats(task):
        raise ValueError(f"task {task} takes format {', '.join(task_formats(task))}, not {fmt!r}")


def read_rows(task, which, data_dir=DATA):
    """The rows of a task's file: "train", "valid" or "hidden"."""
    return export.read_boards(os.path.join(data_dir, FILES[task][which]))


def upload_rows(task, fmt, rows):
    """{"id", "input", "output"} for each row, the text export.py writes."""
    check_task_format(task, fmt)
    if task == "player":
        return export.export_rows(rows, fmt)
    if task in SPLIT_TASKS:
        return export.export_split_rows(rows, task, fmt)
    return export.export_team_rows(rows, task, fmt)


def pick_train_rows(task, n, data_dir=DATA):
    rows = read_rows(task, "train", data_dir)
    if n > len(rows):
        raise SystemExit(f"--rows {n} is more than the {len(rows)} training rows for {task}")
    random.Random(SHUFFLE_SEED).shuffle(rows)
    return rows[:n]


# Scoring the referee and the word check. Standard library only.

def _share(k, n):
    return round(k / n, 4) if n else None


def _group(groups, key, ok):
    g = groups.setdefault(key, [0, 0])
    g[0] += 1
    g[1] += ok


def _groups(groups, keys):
    return {str(k): {"rows": groups[k][0], "right": groups[k][1], "share": _share(groups[k][1], groups[k][0])}
            for k in keys}


def score_referee(rows, outputs):
    """Scores of referee outputs against rows {"id", "guess", "word", "marks", "kind"}.

    outputs[i] is the raw output for rows[i] (None when missing). A row is
    right when the output is exactly its marks. Also: accuracy per spot and
    over all marks; a confusion table of each true mark against the mark
    written in that spot; how many spots the wrong answers get wrong; and
    accuracy by kind and by the number of non-zero marks. An output that is
    not five digits 0-2 counts as wrong in every spot.
    """
    if len(rows) != len(outputs):
        raise ValueError("one output per row")
    n = len(rows)
    right = 0
    spot_right = [0] * game.SIZE
    confusion = {t: {p: 0 for p in "012"} for t in "012"}
    not_marks = 0
    wrong_by_spots = {str(k): 0 for k in range(1, game.SIZE + 1)}
    by_kind, by_nonzero = {}, {}
    for r, out in zip(rows, outputs):
        truth = r["marks"]
        ok = out == truth
        right += ok
        if isinstance(out, str) and re.fullmatch(r"[012]{5}", out):
            wrong_spots = 0
            for i, (t, p) in enumerate(zip(truth, out)):
                confusion[t][p] += 1
                spot_right[i] += t == p
                wrong_spots += t != p
            if wrong_spots:
                wrong_by_spots[str(wrong_spots)] += 1
        else:
            not_marks += 1
        _group(by_kind, r.get("kind"), ok)
        _group(by_nonzero, sum(1 for m in truth if m != "0"), ok)
    marks_right = sum(spot_right)
    true_count = {t: sum(1 for r in rows for m in r["marks"] if m == t) for t in "012"}
    return {
        "task": "referee",
        "rows": n,
        "right": right,
        "share": _share(right, n),
        "wilson95": scoring.wilson(right, n),
        "wrong": n - right,
        "not_five_marks": not_marks,
        "wrong_by_spots": wrong_by_spots,
        "marks": {
            "total": n * game.SIZE,
            "right": marks_right,
            "share": _share(marks_right, n * game.SIZE),
            "by_spot": [_share(k, n) for k in spot_right],
            "by_true_mark": {t: _share(confusion[t][t], true_count[t]) for t in "012"},
            "confusion": confusion,
        },
        "by_kind": _groups(by_kind, sorted(by_kind, key=str)),
        "by_nonzero_marks": _groups(by_nonzero, sorted(by_nonzero)),
    }


def score_wordcheck(rows, outputs):
    """Scores of word-check outputs against rows {"id", "letters", "answer", "kind"}.

    A row is right when the output is exactly its answer, yes or no. Also:
    the confusion of the true answer against the answer given (anything but
    yes or no counts as "other"), and by kind how many rows were answered yes
    and no.
    """
    if len(rows) != len(outputs):
        raise ValueError("one output per row")
    n = len(rows)
    right = 0
    confusion = {t: {"yes": 0, "no": 0, "other": 0} for t in game.WORDCHECK_ANSWERS}
    by_kind = {}
    for r, out in zip(rows, outputs):
        said = out if out in game.WORDCHECK_ANSWERS else "other"
        ok = out == r["answer"]
        right += ok
        confusion[r["answer"]][said] += 1
        k = by_kind.setdefault(r.get("kind"), {"rows": 0, "right": 0, "yes": 0, "no": 0, "other": 0})
        k["rows"] += 1
        k["right"] += ok
        k[said] += 1
    for k in by_kind.values():
        k["share"] = _share(k["right"], k["rows"])
    return {
        "task": "wordcheck",
        "rows": n,
        "right": right,
        "share": _share(right, n),
        "wilson95": scoring.wilson(right, n),
        "confusion": confusion,
        "by_kind": {str(k): by_kind[k] for k in sorted(by_kind, key=str)},
    }


# Scoring the reader and the proposer. Standard library only. Both use the
# real rules (game.fits, game.facts, the word lists): scoring comes after the
# Model wrote its answer, so it may.

def _int_history(row):
    """The row's history with int marks, as make_rows.Lexicon.fitting needs."""
    return [(g, tuple(int(m) for m in ms)) for g, ms in row["history"]]


def _depth(row):
    return row.get("depth", len(row["history"]))


def _bin_keys(groups):
    names = [name for name, _, _ in scoring.BINS] + ["other"]
    return [k for k in names if k in groups]


def _rate(k, n):
    return {"rows": k, "share": _share(k, n), "wilson95": scoring.wilson(k, n)}


def score_reader(rows, outputs, fmt, lexicon, pool):
    """Scores of Reader outputs against rows {"id", "history", "depth", "fit_valid", ...}.

    lexicon is a make_rows.Lexicon over valid.txt, pool a set of pool words.
    A row is right when the output is exactly the gold notes,
    game.notes(history) in the format's wording, with or without the guess
    words. An output that is not notes in either wording (game.parse_notes
    raises) is unreadable: wrong, and neither too strict nor too loose. For
    the rest, A is the valid.txt words the output's notes let through and B
    the words that fit the board: too_strict when B - A is not empty (the
    notes rule out a word that fits), too_loose when A - B is not empty (a
    row can be both), strict_pool when a pool word is ruled out, and
    same_words_not_exact when A == B but the text differs from the gold.
    words_wrong: with words, the notes' guess words are not the board's
    guesses (none is right only on the empty board); bare, the notes have
    guess words at all.
    """
    if len(rows) != len(outputs):
        raise ValueError("one output per row")
    _, wording, words = game.reader_format_parts(fmt)
    n = len(rows)
    right = unreadable = same = words_wrong = strict = loose = strict_pool = 0
    by_depth, by_fit = {}, {}
    chars = []
    for r, out in zip(rows, outputs):
        history = _int_history(r)
        exact = out == game.notes(history, wording, words)
        right += exact
        if isinstance(out, str):
            chars.append(len(out))
        too_strict = False
        try:
            parsed = game.parse_notes(out)
        except ValueError:
            parsed = None
            unreadable += 1
        if parsed is not None:
            a = set(game.fitting_by_notes(parsed, lexicon))
            b = set(lexicon.fitting(history))
            too_strict = bool(b - a)
            strict += too_strict
            loose += bool(a - b)
            strict_pool += bool((b - a) & pool)
            same += a == b and not exact
            guesses = tuple(g for g, _ in history)
            words_wrong += (parsed["words"] != (guesses or None)) if words else parsed["words"] is not None
        for groups, key in ((by_depth, _depth(r)), (by_fit, scoring.fit_bin(r.get("fit_valid")))):
            g = groups.setdefault(key, [0, 0, 0])
            g[0] += 1
            g[1] += exact
            g[2] += too_strict

    def table(groups, keys):
        return {str(k): {"rows": groups[k][0], "right": groups[k][1], "share": _share(groups[k][1], groups[k][0]),
                         "too_strict": groups[k][2]} for k in keys}

    return {
        "task": "reader",
        "format": fmt,
        "rows": n,
        "right": right,
        "share": _share(right, n),
        "wilson95": scoring.wilson(right, n),
        "wrong": n - right,
        "unreadable": unreadable,
        "same_words_not_exact": same,
        "words_wrong": words_wrong,
        "too_strict": _rate(strict, n),
        "too_loose": _rate(loose, n),
        "strict_pool": {"rows": strict_pool, "share": _share(strict_pool, n)},
        "by_depth": table(by_depth, sorted(by_depth)),
        "by_fit_valid": table(by_fit, _bin_keys(by_fit)),
        "chars": {"mean": round(sum(chars) / len(chars), 1) if chars else None, "max": max(chars, default=None)},
    }


PROPOSER_WORD_FACTS = ("pool", "real", "nonword", "obeys", "fixed", "has", "bans", "fits", "valid")


def _word_facts(word, history, parsed, valid, pool):
    """What one listed word is: in the pool, real (in valid.txt), obeys the
    three rules of the notes (and each one), fits the board, valid (real and fits)."""
    obeys = game.obeys_notes(word, parsed)
    real = word in valid
    fits = game.fits(word, history)
    return {"pool": word in pool, "real": real, "nonword": not real, "obeys": all(obeys.values()), **obeys,
            "fits": fits, "valid": real and fits}


def _keeps(word, pattern):
    return all(c is None or word[i] == c for i, c in enumerate(pattern))


def _counts(counts, n):
    return {k: {"count": counts[k], "share": _share(counts[k], n)} for k in PROPOSER_WORD_FACTS}


def score_proposer(rows, outputs, fmt, valid, pool):
    """Scores of Proposer outputs against rows {"id", "history", "tried", "fix", "depth", "fit_valid", ...}.

    valid and pool are sets of words. The listed words are
    game.split_words(output). Each listed word is checked against the gold
    facts of the board (game.facts): pool, real (in valid.txt), nonword,
    obeys (all three of game.obeys_notes: fixed letters, needed letters,
    banned spots) and each rule, fits (game.fits), valid (real and fits),
    tried_hit (a word of the row's tried list), keeps_fix (on a row with a
    fix word, the word keeps the letters of game.repair_pattern).
    first_word counts the first listed word of each row, with shares over
    all rows (a row with no word counts only in none); all_words counts every
    listed word, with shares over all listed words (keeps_fix over the words
    of rows with a fix). Recall is the share of rows where some listed word
    is valid; tight rows have at most TIGHT valid words that fit.
    """
    if len(rows) != len(outputs):
        raise ValueError("one output per row")
    shape = SHAPES[shape_key("proposer", fmt)]
    n = len(rows)
    first = dict.fromkeys(PROPOSER_WORD_FACTS, 0)
    every = dict.fromkeys(PROPOSER_WORD_FACTS, 0)
    none = words = tried_hit = keeps_fix = fix_words = off_shape = repeats = 0
    tightness = {"tight": [0, 0], "wide": [0, 0]}  # words, words that obey
    recall, recall_tight, first_valid = [0, 0], [0, 0], 0
    by_depth, by_fit = {}, {}
    for r, out in zip(rows, outputs):
        off_shape += not shape.matches(out)
        raw = [w for w in out.split(" ") if re.fullmatch(r"[a-z]{5}", w)] if isinstance(out, str) else []
        listed = game.split_words(out)
        repeats += len(raw) != len(listed)
        history = _int_history(r)
        parsed = game.facts(history)
        tried = set(r.get("tried") or ())
        pattern = game.repair_pattern(parsed, r["fix"]) if r.get("fix") else None
        tight = isinstance(r.get("fit_valid"), int) and r["fit_valid"] <= TIGHT
        any_valid = False
        for k, w in enumerate(listed):
            f = _word_facts(w, history, parsed, valid, pool)
            for key in PROPOSER_WORD_FACTS:
                every[key] += f[key]
                if k == 0:
                    first[key] += f[key]
            first_valid += k == 0 and f["valid"]
            words += 1
            tried_hit += w in tried
            if pattern is not None:
                fix_words += 1
                keeps_fix += _keeps(w, pattern)
            t = tightness["tight" if tight else "wide"]
            t[0] += 1
            t[1] += f["obeys"]
            any_valid = any_valid or f["valid"]
        none += not listed
        recall[0] += 1
        recall[1] += any_valid
        if tight:
            recall_tight[0] += 1
            recall_tight[1] += any_valid
        for groups, key in ((by_depth, _depth(r)), (by_fit, scoring.fit_bin(r.get("fit_valid")))):
            g = groups.setdefault(key, [0, 0])
            g[0] += 1
            g[1] += any_valid

    def recall_block(k_n):
        n_rows, k = k_n
        return {"rows": n_rows, "boards_with_valid": k, "share": _share(k, n_rows),
                "wilson95": scoring.wilson(k, n_rows)}

    def table(groups, keys):
        return {str(k): {"rows": groups[k][0], "share": _share(groups[k][1], groups[k][0])} for k in keys}

    return {
        "task": "proposer",
        "format": fmt,
        "rows": n,
        "off_shape": off_shape,
        "first_word": {"rows": n, "none": none, **_counts(first, n)},
        "all_words": {"words": words, **_counts(every, words),
                      "tried_hit": {"count": tried_hit, "share": _share(tried_hit, words)},
                      "keeps_fix": {"count": keeps_fix, "words": fix_words, "share": _share(keeps_fix, fix_words)}},
        "obeys_by_tightness": {k: {"words": v[0], "share": _share(v[1], v[0])} for k, v in tightness.items()},
        "recall": recall_block(recall),
        "recall_tight": recall_block(recall_tight),
        "recall_by_depth": table(by_depth, sorted(by_depth)),
        "recall_by_fit_valid": table(by_fit, _bin_keys(by_fit)),
        "first_word_valid": {"rows": n, "valid": first_valid, "share": _share(first_valid, n),
                             "wilson95": scoring.wilson(first_valid, n)},
        "distinct_per_list": _share(words, n),
        "lists_with_repeats": repeats,
    }


_word_lists = {}


def word_lists(words_dir=WORDS):
    """(make_rows.Lexicon over valid.txt, set of valid words, set of pool words), loaded once per folder."""
    if words_dir not in _word_lists:
        import make_rows
        import solver
        valid = solver.read_words(os.path.join(words_dir, "valid.txt"))
        pool = solver.read_words(os.path.join(words_dir, "pool.txt"))
        _word_lists[words_dir] = (make_rows.Lexicon(valid), frozenset(valid), frozenset(pool))
    return _word_lists[words_dir]


# The model on this machine. torch is imported here, only when a model loads.

class Log:
    """Print and keep a copy for log.txt: a new file, or added to the end of it with append."""

    def __init__(self, path=None, append=False):
        self.f = open(path, "a" if append else "w", encoding="utf-8", newline="\n") if path else None

    def __call__(self, *parts):
        line = " ".join(str(p) for p in parts)
        print(line, flush=True)
        if self.f:
            self.f.write(line + "\n")
            self.f.flush()


class LocalModel:
    """The base, its tokenizer and the LoRA settings of the public adapter, loaded once.

    prompt_ids builds a chat; generate decodes held to a task's shape. The
    model is the plain base until lora() or load_adapters() wraps it.
    """

    def __init__(self, log=print, seed=None):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        # In training mode transformers reaches for compiled kernels from the hub
        # for the model's linear-attention layers. They need Triton, which a
        # Windows laptop usually lacks, and offline the lookup fails outright. The
        # plain PyTorch path is correct, only slower.
        os.environ.setdefault("USE_HUB_KERNELS", "NO")
        import torch
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch, self.log = torch, log
        if seed is not None:  # before anything draws, as the pilot does
            random.seed(seed)
            torch.manual_seed(seed)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.bf16 = self.device == "cuda" and torch.cuda.is_bf16_supported()
        self.dtype = torch.bfloat16 if self.bf16 else torch.float32
        if self.device == "cuda":
            log("gpu:", torch.cuda.get_device_name(0),
                f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB",
                "bf16" if self.bf16 else "no bf16")
        else:
            log("no GPU: running on the CPU in float32, slowly")

        tok = AutoTokenizer.from_pretrained(REPO)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        self.tok = tok
        self.end_id = tok.convert_tokens_to_ids("<|im_end|>")

        # Same LoRA settings as the public adapter. Its base path ends in the
        # base's commit, which we load.
        self.public = LoraConfig.from_pretrained(REPO)
        rev = self.public.base_model_name_or_path.rstrip("/").split("/")[-1]
        self.base_rev = rev if len(rev) == 40 else None
        self.base = AutoModelForCausalLM.from_pretrained(BASE, revision=self.base_rev, dtype=self.dtype)
        log(f"base {BASE} at {self.base_rev or 'main'} as {type(self.base).__name__}, {self.dtype}")
        self.model = self.base
        self.adapters = set()

        # The public adapter's module names are suffixes, so they are the same on
        # the text-only model; only its saved weight names carry an extra
        # segment, which matters when loading its weights, not here.
        linear = {n.split(".")[-1] for n, m in self.base.named_modules() if isinstance(m, torch.nn.Linear)}
        targets = sorted(self.public.target_modules)
        missing = [t for t in targets if t not in linear]
        if missing:
            log("target modules not on the text-only model, left out:", missing)
        self.targets = [t for t in targets if t in linear]

        self.pieces = tok.convert_ids_to_tokens(list(range(len(tok))))
        self._texts = None
        self.vocab = self.base.get_output_embeddings().weight.shape[0]
        self._tensors = {}

    def token_texts(self):
        """The decoded text of each token, built once: " globe" for the piece that
        starts with the space marker; "�" where a piece holds only part of a
        multi-byte character."""
        if self._texts is None:
            convert = self.tok.convert_tokens_to_string
            self._texts = [None if p is None else convert([p]) for p in self.pieces]
        return self._texts

    def prompt_ids(self, system, user):
        text = self.tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True)
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def answer_ids(self, output):
        return self.tok(output, add_special_tokens=False)["input_ids"] + [self.end_id]

    def lora(self, grad_checkpoint=True):
        """Wrap the base in a fresh LoRA with the public adapter's settings, ready to train."""
        from peft import LoraConfig, get_peft_model
        p = self.public
        self.log(f"lora r={p.r} alpha={p.lora_alpha} dropout={p.lora_dropout} targets={self.targets}")
        cfg = LoraConfig(r=p.r, lora_alpha=p.lora_alpha, lora_dropout=p.lora_dropout,
                         target_modules=self.targets, bias="none", task_type="CAUSAL_LM")
        self.model = get_peft_model(self.base, cfg)  # adapter weights stay float32 over a bf16 base
        if grad_checkpoint:
            self.base.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
            self.base.enable_input_require_grads()
        self.model.to(self.device)
        return self.model

    def load_adapters(self, paths):
        """Load saved LoRA adapters, {name: folder}, onto the base, for use(name)."""
        from peft import PeftModel
        for name, path in paths.items():
            if self.model is self.base:
                self.model = PeftModel.from_pretrained(self.base, path, adapter_name=name)
            else:
                self.model.load_adapter(path, adapter_name=name)
            self.adapters.add(name)
            self.log(f"adapter {name} from {path}")
        self.model.to(self.device)
        self.model.eval()

    def to_device(self):
        self.model.to(self.device)
        self.model.eval()

    def _context(self, adapter):
        """The adapter to decode with: None for the model as it stands (a just-trained
        LoRA, say), "base" for the plain base, or a loaded adapter's name."""
        import contextlib
        if adapter is None or (adapter == BASE_ADAPTER and self.model is self.base):
            return contextlib.nullcontext()
        if adapter == BASE_ADAPTER:
            return self.model.disable_adapter()
        if adapter not in self.adapters:
            raise ValueError(f"no adapter {adapter!r} loaded")
        self.model.set_adapter(adapter)
        return contextlib.nullcontext()

    def shape_tensors(self, task):
        """(next state, allowed) tensors for a shape, built once.

        task is a key of ALL_SHAPES: shape_key(task, format), which for the
        player, the referee and the word check is the task's own name. The
        last state is "done": the end-of-turn token was written, and only it
        or padding may follow (for rows of a batch that finished early).
        """
        if task in self._tensors:
            return self._tensors[task]
        torch, shape = self.torch, ALL_SHAPES[task]
        table = shape.table(self.token_texts() if shape.decoded else self.pieces)
        done = len(shape.states)
        nxt = torch.full((done + 1, self.vocab), done, dtype=torch.long)
        allowed = torch.zeros((done + 1, self.vocab), dtype=torch.bool)
        for s, nexts in enumerate(table):
            if nexts:
                ids = torch.tensor(list(nexts), dtype=torch.long)
                nxt[s, ids] = torch.tensor(list(nexts.values()), dtype=torch.long)
                allowed[s, ids] = True
            if s in shape.accept:
                allowed[s, self.end_id] = True
        allowed[done, self.end_id] = True
        allowed[done, self.tok.pad_token_id] = True
        self.log(f"{task} shape ({shape.name}): allowed tokens by state",
                 {s: int(allowed[s].sum()) for s in range(done + 1)})
        self._tensors[task] = (nxt.to(self.device), allowed.to(self.device))
        return self._tensors[task]

    def processor(self, task, start):
        from transformers import LogitsProcessor
        nxt, allowed = self.shape_tensors(task)
        torch = self.torch

        class HeldToShape(LogitsProcessor):
            def __call__(self, input_ids, scores):
                state = torch.zeros(input_ids.shape[0], dtype=torch.long, device=input_ids.device)
                for k in range(start, input_ids.shape[1]):
                    state = nxt[state, input_ids[:, k]]
                return scores.masked_fill(~allowed[state], float("-inf"))

        return HeldToShape()

    def generate(self, task, prompts, adapter=None, temperature=0.0, seed=None, n=1):
        """For each prompt (a list of token ids), n outputs as (text, output tokens).

        task is a key of ALL_SHAPES (shape_key(task, format)); the output is held
        to that shape and to its max_tokens new tokens. temperature 0 decodes
        greedily; above 0 it samples n outputs at that temperature with top_p
        1 and no top-k, from torch's generator seeded with seed.
        """
        from transformers import LogitsProcessorList
        torch, tok = self.torch, self.tok
        width = max(len(p) for p in prompts)
        ids = torch.full((len(prompts), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(prompts), width), dtype=torch.long)
        for j, p in enumerate(prompts):  # left padding
            ids[j, width - len(p):] = torch.tensor(p)
            mask[j, width - len(p):] = 1
        ids, mask = ids.to(self.device), mask.to(self.device)
        sample = {}
        if temperature > 0:
            if seed is not None:
                torch.manual_seed(seed)
            sample = {"do_sample": True, "temperature": temperature, "top_p": 1.0, "top_k": 0,
                      "num_return_sequences": n}
        elif n != 1:
            raise ValueError("greedy decoding gives one output per prompt")
        else:
            sample = {"do_sample": False}
        with self._context(adapter), torch.no_grad(), \
                torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.bf16):
            gen = self.model.generate(
                input_ids=ids, attention_mask=mask, max_new_tokens=ALL_SHAPES[task].max_tokens,
                eos_token_id=self.end_id, pad_token_id=tok.pad_token_id,
                logits_processor=LogitsProcessorList([self.processor(task, width)]), **sample)
        out = []
        for j in range(len(prompts)):
            seqs = []
            for m in range(n):
                new = gen[j * n + m, width:].tolist()
                used = new.index(self.end_id) + 1 if self.end_id in new else len(new)
                seqs.append((tok.decode(new[:used], skip_special_tokens=True).strip(), used))
            out.append(seqs)
        return out

    def generate_all(self, task, prompts, adapter=None, eval_batch=32, eval_tokens=4096):
        """Greedy outputs for many prompts, in batches of similar length.

        Each batch holds at most eval_batch prompts and about eval_tokens
        prompt tokens. A batch that runs out of GPU memory is split in two and
        tried again. Returns (outputs, splits).
        """
        torch = self.torch
        order = sorted(range(len(prompts)), key=lambda i: (len(prompts[i]), i))
        chunks, chunk = [], []
        for i in order:
            width = len(prompts[i])  # the longest so far, as order is by length
            if chunk and (len(chunk) == eval_batch or width * (len(chunk) + 1) > eval_tokens):
                chunks.append(chunk)
                chunk = []
            chunk.append(i)
        chunks.append(chunk)
        outputs = [None] * len(prompts)
        splits = 0
        while chunks:
            chunk = chunks.pop(0)
            try:
                got = self.generate(task, [prompts[i] for i in chunk], adapter=adapter)
            except torch.OutOfMemoryError:
                if len(chunk) == 1:
                    raise
                torch.cuda.empty_cache()
                splits += 1
                half = len(chunk) // 2
                chunks[:0] = [chunk[:half], chunk[half:]]
                continue
            for i, seqs in zip(chunk, got):
                outputs[i] = seqs[0][0]
        return outputs, splits


# Training checkpoints: one file in the run folder, so a run stopped by a crash or a restart goes on
# where it was when the same command runs again.

CHECKPOINT = "checkpoint.pt"
CHECKPOINT_FORMAT = 1
CHECKPOINT_KEYS = ("format", "fingerprint", "weights", "optimizer", "scheduler", "torch_rng", "cuda_rng", "counters")
COUNTER_KEYS = ("epoch", "batch", "step", "seen", "recent", "final", "epoch_rng", "train_seconds", "resumed")


def _clock():
    """Seconds on a clock that only goes forward, for the time between checkpoints. Tests replace it."""
    return time.monotonic()


def run_fingerprint(lm, examples, args):
    """What a run is. A checkpoint is resumed only when its fingerprint is this one: the flags, the
    tokenised rows, and the recipe this file sets (seed, batch, warmup, the LoRA's settings), so a run
    started again after one of those changed trains from the start, not half with each."""
    h = hashlib.sha256()
    for p, a in examples:
        h.update(json.dumps([list(p), list(a)], separators=(",", ":")).encode())
        h.update(b"\n")
    public = getattr(lm, "public", None)
    targets = getattr(lm, "targets", None)
    return {"task": getattr(args, "task", None), "format": getattr(args, "format", None),
            "mix": getattr(args, "mix", None), "rows": getattr(args, "rows", None) or len(examples),
            "epochs": args.epochs, "batch": args.batch, "lr": args.lr,
            "grad_checkpoint": getattr(args, "grad_checkpoint", True),
            "base_revision": getattr(lm, "base_rev", None),
            "examples": len(examples), "examples_sha256": h.hexdigest(),
            "train_seed": TRAIN_SEED, "effective_batch": EFFECTIVE_BATCH, "warmup_share": WARMUP_SHARE,
            "lora_r": getattr(public, "r", None), "lora_alpha": getattr(public, "lora_alpha", None),
            "lora_dropout": getattr(public, "lora_dropout", None),
            "lora_targets": None if targets is None else sorted(str(t) for t in targets)}


def _to_cpu(torch, x):
    """x with every tensor in it on the CPU: a copy of a GPU tensor, a CPU tensor as it is."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu()
    if isinstance(x, dict):
        return {k: _to_cpu(torch, v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_to_cpu(torch, v) for v in x)
    return x


def write_whole(path, write):
    """Write a file whole or not at all: write(f) into path.tmp, flushed to the disk, then renamed
    over path, so a power cut while writing leaves what was at path as it was."""
    tmp = path + ".tmp"
    try:
        with open(tmp, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def save_checkpoint(torch, path, state):
    """Write state to path whole or not at all, so a power cut while saving leaves the last checkpoint."""
    write_whole(path, lambda f: torch.save(state, f))


def _first_line(e):
    text = str(e).strip().splitlines()
    return f"{type(e).__name__}: {text[0][:200] if text else ''}"


def load_checkpoint(torch, path, fingerprint, log):
    """The checkpoint at path when it is one for this run; else None, with the reason in the log."""
    if not os.path.exists(path):
        return None
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:  # torn by a power cut, not a checkpoint at all, locked, ...
        log(f"checkpoint {path} cannot be read ({_first_line(e)}); ignored, training from the start")
        return None
    if (not isinstance(state, dict) or state.get("format") != CHECKPOINT_FORMAT
            or any(k not in state for k in CHECKPOINT_KEYS) or not isinstance(state["fingerprint"], dict)
            or not isinstance(state["counters"], dict) or any(k not in state["counters"] for k in COUNTER_KEYS)):
        log(f"checkpoint {path} is not one this script wrote; ignored, training from the start")
        return None
    have = state["fingerprint"]
    differs = sorted(k for k in set(fingerprint) | set(have) if have.get(k) != fingerprint.get(k))
    if differs:
        log(f"checkpoint {path} is for another run (it differs in {', '.join(differs)}); "
            "ignored, training from the start")
        return None
    return state


def train(lm, examples, args, log, checkpoint=None, minutes=0.0, resume=False):
    """Train the LoRA in place on (prompt ids, answer ids) pairs; return the run facts.

    checkpoint is the path of the training checkpoint, or None for none. With
    minutes above 0, one is saved at the first optimizer step that ends at
    least that many minutes after the last save (or the start), and one after
    the last step. It holds the LoRA weights, the optimizer and scheduler,
    the counters, the shuffle's state at the start of the epoch, torch's
    random state and the training seconds so far, all on the CPU. Saving
    draws nothing and changes nothing, so a run with checkpoints trains
    exactly as one without; a save that fails is a warning in the log, and
    training goes on. With resume, a checkpoint for this run (run_fingerprint)
    is loaded and training goes on from it; one for another run, or one that
    cannot be read, is logged and ignored.
    """
    torch, model, base = lm.torch, lm.model, lm.base
    log(f"training rows: {len(examples)}; mean tokens {sum(len(p) + len(a) for p, a in examples) / len(examples):.1f}")
    accum = EFFECTIVE_BATCH // args.batch
    micro_per_epoch = math.ceil(len(examples) / args.batch)
    steps_per_epoch = math.ceil(micro_per_epoch / accum)
    total = steps_per_epoch * args.epochs
    warmup = max(1, round(WARMUP_SHARE * total))
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for p in model.parameters() if p.requires_grad]

    def optimizer():
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warmup if s < warmup else max(0.0, (total - s) / max(1, total - warmup)))
        return opt, sched

    opt, sched = optimizer()
    log(f"batch {args.batch} x accumulation {accum} = {EFFECTIVE_BATCH}; {total} optimizer steps, warmup {warmup}")

    backbone = base.model  # the decoder without the head, so logits are made only where the loss reads
    head = base.lm_head
    pad, device, bf16 = lm.tok.pad_token_id, lm.device, lm.bf16
    rng = random.Random(TRAIN_SEED)
    step, seen, recent, final = 0, 0, [], None
    start_epoch, start_batch, before, resumed = 0, 0, 0.0, 0  # before: training seconds of earlier sessions
    fingerprint = run_fingerprint(lm, examples, args) if checkpoint else None
    state = load_checkpoint(torch, checkpoint, fingerprint, log) if checkpoint and resume else None
    if state is not None:
        torch_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state() if device == "cuda" else None
        try:
            w, c = state["weights"], state["counters"]
            if sorted(w) != sorted(n for n, _ in named) or any(tuple(w[n].shape) != tuple(p.shape) for n, p in named):
                raise ValueError("its LoRA weights are not this model's")
            opt.load_state_dict(state["optimizer"])
            sched.load_state_dict(state["scheduler"])
            torch.set_rng_state(state["torch_rng"])
            if device == "cuda" and state["cuda_rng"] is not None:
                torch.cuda.set_rng_state(state["cuda_rng"])
            version, inner, gauss = c["epoch_rng"]
            rng.setstate((version, tuple(inner), gauss))
            counters = (int(c["epoch"]), int(c["batch"]), int(c["step"]), int(c["seen"]),
                        [float(x) for x in c["recent"]], None if c["final"] is None else float(c["final"]),
                        float(c["train_seconds"]), int(c["resumed"]) + 1)
            with torch.no_grad():  # last: nothing after it can fail
                for n, p in named:
                    p.copy_(w[n])
            start_epoch, start_batch, step, seen, recent, final, before, resumed = counters
        except Exception as e:  # undo whatever was loaded and start afresh
            log(f"checkpoint {checkpoint} cannot be used ({_first_line(e)}); ignored, training from the start")
            opt, sched = optimizer()
            torch.set_rng_state(torch_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng)
            rng = random.Random(TRAIN_SEED)
            state = None
        else:
            log(f"resumed from {checkpoint} at step {step}/{total} (epoch {start_epoch + 1}, "
                f"{start_batch} of {micro_per_epoch} batches done), {before:.1f} s trained before; "
                f"resume {resumed}" + ("; the last step is done, no training left" if step == total else ""))
        del state
    model.train()
    t0 = time.time()

    def save(epoch, next_batch, epoch_rng):
        """Save a checkpoint; a failure is a warning only."""
        t = time.time()
        try:
            save_checkpoint(torch, checkpoint, {
                "format": CHECKPOINT_FORMAT, "fingerprint": fingerprint,
                "weights": {n: p.detach().cpu() for n, p in named},
                "optimizer": _to_cpu(torch, opt.state_dict()),
                "scheduler": _to_cpu(torch, sched.state_dict()),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
                "counters": {"epoch": epoch, "batch": next_batch, "step": step, "seen": seen,
                             "recent": list(recent), "final": final, "epoch_rng": epoch_rng,
                             "train_seconds": before + (t - t0), "resumed": resumed},
            })
        except Exception as e:
            log(f"warning: checkpoint not saved at step {step}/{total} ({_first_line(e)}); training goes on")
        else:
            log(f"checkpoint at step {step}/{total} saved in {time.time() - t:.1f} s")

    if resumed and checkpoint and minutes > 0:
        # The same state again with this resume counted, so a session that stops before its first save
        # is still counted when the next one starts. rng is at the start of start_epoch, as loaded.
        save(start_epoch, start_batch, rng.getstate())
    last_save = _clock()

    for epoch in range(start_epoch, args.epochs):
        epoch_rng = rng.getstate()  # rebuilds this epoch's order, and the later ones, on resume
        order = list(range(len(examples)))
        rng.shuffle(order)
        batches = [order[i: i + args.batch] for i in range(0, len(order), args.batch)]
        for b, idx in enumerate(batches):
            if epoch == start_epoch and b < start_batch:
                continue  # done before the checkpoint
            width = max(len(examples[i][0]) + len(examples[i][1]) for i in idx)
            ids = torch.full((len(idx), width), pad, dtype=torch.long)
            mask = torch.zeros((len(idx), width), dtype=torch.long)
            where, target = [], []
            for j, i in enumerate(idx):  # right padding
                p, a = examples[i]
                seq = p + a
                ids[j, : len(seq)] = torch.tensor(seq)
                mask[j, : len(seq)] = 1
                for k in range(len(a)):  # the state before each answer token predicts it
                    where.append((j, len(p) - 1 + k))
                    target.append(a[k])
            ids, mask = ids.to(device), mask.to(device)
            rows_idx = torch.tensor([w[0] for w in where], device=device)
            cols_idx = torch.tensor([w[1] for w in where], device=device)
            target = torch.tensor(target, device=device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                hidden = backbone(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
                logits = head(hidden[rows_idx, cols_idx])
            loss = torch.nn.functional.cross_entropy(logits.float(), target)
            (loss / accum).backward()
            recent.append(loss.item())
            seen += len(idx)
            if (b + 1) % accum == 0 or b + 1 == len(batches):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0 or step == total:
                    took = before + (time.time() - t0)  # seen counts the earlier sessions' rows too
                    log(f"epoch {epoch + 1} step {step}/{total} loss {sum(recent) / len(recent):.4f} "
                        f"lr {sched.get_last_lr()[0]:.2e} {seen / took:.1f} rows/s")
                    final = sum(recent) / len(recent)
                    recent = []
                if checkpoint and minutes > 0 and (step == total or _clock() - last_save >= minutes * 60):
                    save(epoch, b + 1, epoch_rng)
                    last_save = _clock()
    took = before + (time.time() - t0)
    log(f"trained {len(examples)} rows x {args.epochs} epochs in {took:.1f} s ({seen / took:.2f} rows/s)"
        + (f"; resumed {resumed} {'time' if resumed == 1 else 'times'}" if resumed else ""))
    return {"steps": step, "train_seconds": round(took, 1), "train_rows_per_second": round(seen / took, 2),
            "final_loss": None if final is None else round(final, 4), "resumed": resumed}


def score_outputs(task, fmt, eval_rows, outputs):
    """The task's scores for outputs aligned with eval_rows.

    A spelled format's outputs are first turned back into plain words
    (game.unspell), then scored by exactly the same code as the plain format,
    so the numbers can be compared. What changes: an output that is not in
    the spelled shape counts as off shape (off_shape, for the Proposer), the
    Proposer's format is the spelled one, and "spelled" says what was done.
    """
    base, spelled = game.spelled_base(fmt)
    if spelled:
        check_task_format(task, fmt)
        shape = ALL_SHAPES[shape_key(task, fmt)]
        plain = [game.unspell(o) for o in outputs]
        result = score_outputs(task, base, eval_rows, plain)
        off_shape = sum(1 for o in outputs if not shape.matches(o))
        if task == "proposer":
            result["format"] = fmt
            result["off_shape"] = off_shape
        result["spelled"] = {"format": fmt, "scored_as": base, "off_shape": off_shape}
        return result
    if task == "player":
        lines = [json.dumps({"id": r["id"], "output": o}, ensure_ascii=False) + "\n"
                 for r, o in zip(eval_rows, outputs)]
        return scoring.score(eval_rows, lines, fmt, scoring.load_grader())
    if task == "referee":
        return score_referee(eval_rows, outputs)
    if task == "reader":
        lexicon, _, pool = word_lists()
        return score_reader(eval_rows, outputs, fmt, lexicon, pool)
    if task == "proposer":
        _, valid, pool = word_lists()
        return score_proposer(eval_rows, outputs, fmt, valid, pool)
    return score_wordcheck(eval_rows, outputs)


def headline(task, result):
    if task == "player":
        return (f"share valid: {result['valid']}/{result['rows']} = {result['share']} "
                f"(95% {result['wilson95']}); matches solver {result['matches_solver']}")
    if task == "reader":
        return (f"exact: {result['right']}/{result['rows']} = {result['share']} (95% {result['wilson95']}); "
                f"too strict {result['too_strict']['rows']}, too loose {result['too_loose']['rows']}")
    if task == "proposer":
        rc, fw = result["recall"], result["first_word_valid"]
        return (f"recall: {rc['boards_with_valid']}/{rc['rows']} = {rc['share']} (95% {rc['wilson95']}); "
                f"first word valid {fw['valid']}/{fw['rows']} = {fw['share']}")
    return f"share right: {result['right']}/{result['rows']} = {result['share']} (95% {result['wilson95']})"


# The named training sets for whole games under the standard rules (play_rows.MIXES), written out
# here so the parser does not load play_rows.py; a test checks the two agree.
MIX_TASKS = {"games": "proposer", "games+drill-strict": "proposer", "games+drill-full": "proposer",
             "reader-games": "reader", "games+recover": "proposer"}
MIX_NAMES = tuple(MIX_TASKS)


def train_rows_for(task, n, mix=None, data_dir=DATA):
    """The training rows: the first n after the fixed shuffle, or play_rows.mix_rows(mix, n)."""
    if mix is None:
        return pick_train_rows(task, n, data_dir)
    import play_rows  # only for a mix, so the other runs never load it
    if play_rows.MIXES.get(mix) != task:
        raise SystemExit(f"--mix {mix} is not a training set for --task {task}")
    try:
        return play_rows.mix_rows(mix, n, data_dir)
    except ValueError as e:
        raise SystemExit(f"--mix {mix} --rows {n}: {e}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train one Model of the team locally and score it.")
    ap.add_argument("--task", required=True, choices=ALL_TASKS,
                    help="player, referee, wordcheck, reader or proposer")
    ap.add_argument("--format", required=True,
                    choices=game.FORMATS + game.TEAM_FORMATS + game.READER_FORMATS + game.PROPOSER_FORMATS
                    + game.PLAYER_SPELLED_FORMATS + game.PROPOSER_SPELLED_FORMATS,
                    help="pairs, split or rows for the player; spaced, hyphen or plain for the referee and the "
                         "word check; <board>-<notes form> for the reader, such as pairs-notes; "
                         "<notes form>-<target> for the proposer, such as notes-list-random; a player or "
                         "proposer format with -spelled after it to write the answer one letter per token")
    ap.add_argument("--rows", type=int, help="training rows (default: player 2000, referee 8000, wordcheck 6000, "
                                             "reader 10000, proposer 11000)")
    ap.add_argument("--epochs", type=int, default=2, help="passes over the training rows (default 2)")
    ap.add_argument("--eval-rows", type=int, default=0, help="score the first M eval rows (default: all)")
    ap.add_argument("--eval-file", default="valid", choices=EVAL_FILES, help="rows to score")
    ap.add_argument("--out", help="output folder (default fiveletter/runs/<task>-<format>-<rows>)")
    ap.add_argument("--no-train", action="store_true", help="score the untrained base")
    ap.add_argument("--save-adapter", dest="save_adapter", action="store_true", default=True,
                    help="save the trained LoRA under OUT/adapter (the default)")
    ap.add_argument("--no-save-adapter", dest="save_adapter", action="store_false", help="do not save the LoRA")
    ap.add_argument("--batch", type=int,
                    help="training rows per forward pass (default 8; 4 for the reader, whose rows are longer)")
    ap.add_argument("--eval-batch", type=int, default=32, help="at most this many rows per generate call (default 32)")
    ap.add_argument("--eval-tokens", type=int, default=4096,
                    help="at most about this many prompt tokens per generate call (default 4096)")
    ap.add_argument("--lr", type=float, default=2e-4, help="peak learning rate (default 2e-4)")
    ap.add_argument("--no-grad-checkpoint", dest="grad_checkpoint", action="store_false",
                    help="keep all activations in training: faster, but about 1.2 GB per row on this model")
    ap.add_argument("--mix", choices=MIX_NAMES,
                    help="train on a named training set for whole games (play_rows.py) in place of the task's "
                         "training file; --rows is its size")
    ap.add_argument("--checkpoint-minutes", type=float, default=15.0,
                    help="save a training checkpoint in the run folder this often, and after the last step, so the "
                         "same command goes on from it after a crash or a restart (default 15; 0 saves none)")
    ap.add_argument("--no-resume", dest="resume", action="store_false",
                    help="train from the start even when the run folder holds a checkpoint for this run")
    args = ap.parse_args(argv)
    if args.batch is None:
        args.batch = DEFAULT_BATCH[args.task]
    if args.format not in task_formats(args.task):
        ap.error(f"--task {args.task} takes --format {', '.join(task_formats(args.task))}")
    if args.mix is not None and MIX_TASKS[args.mix] != args.task:
        ap.error(f"--mix {args.mix} is a training set for --task {MIX_TASKS[args.mix]}")
    rows = 0 if args.no_train else (args.rows if args.rows is not None else DEFAULT_ROWS[args.task])
    if not args.no_train and (rows < 1 or args.epochs < 1):
        ap.error("--rows and --epochs must be 1 or more")
    if args.batch < 1 or EFFECTIVE_BATCH % args.batch:
        ap.error(f"--batch must divide {EFFECTIVE_BATCH}")
    if args.eval_rows < 0 or args.eval_batch < 1 or args.eval_tokens < 1:
        ap.error("--eval-rows must be 0 or more, --eval-batch and --eval-tokens 1 or more")
    if not args.checkpoint_minutes >= 0:
        ap.error("--checkpoint-minutes must be 0 or more")
    task, fmt = args.task, args.format
    mix = "" if args.mix is None else args.mix.replace("+", "-") + "-"
    out = args.out or os.path.join(
        HERE, "runs", f"{task}-{fmt}-{mix}{rows}" + ("" if args.eval_file == "valid" else f"-{args.eval_file}"))
    os.makedirs(out, exist_ok=True)
    checkpoint = os.path.join(out, CHECKPOINT)
    # A run that may resume keeps the log of the sessions before it.
    append = not args.no_train and args.resume and os.path.exists(checkpoint)
    log = Log(os.path.join(out, "log.txt"), append=append)
    if append:
        log(f"started again: {checkpoint} is here, so log.txt goes on")
    log("args:", json.dumps(vars(args), sort_keys=True))

    eval_rows = read_rows(task, args.eval_file)
    if args.eval_rows:
        eval_rows = eval_rows[: args.eval_rows]
    train_rows = train_rows_for(task, rows, args.mix) if rows else []

    lm = LocalModel(log, seed=TRAIN_SEED)
    torch = lm.torch
    system = rules(task, fmt)
    key = shape_key(task, fmt)

    eval_text = upload_rows(task, fmt, eval_rows)
    eval_prompts = [lm.prompt_ids(system, r["input"]) for r in eval_text]
    input_tokens = [len(lm.tok(r["input"], add_special_tokens=False)["input_ids"]) for r in eval_text]
    tokens = {
        "instructions": len(lm.tok(system, add_special_tokens=False)["input_ids"]),
        "input_mean": round(sum(input_tokens) / len(input_tokens), 1),
        "input_max": max(input_tokens),
        "prompt_mean": round(sum(map(len, eval_prompts)) / len(eval_prompts), 1),
        "prompt_max": max(map(len, eval_prompts)),
    }
    log("tokens:", json.dumps(tokens))

    if lm.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    facts = {"rows_trained": rows, "epochs": 0 if args.no_train else args.epochs, "steps": 0,
             "train_seconds": 0.0, "train_rows_per_second": None, "final_loss": None, "resumed": 0,
             "peak_gpu_mib_train": None}
    if not args.no_train:
        model = lm.lora(args.grad_checkpoint)
        log(f"trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
        examples = [(lm.prompt_ids(system, r["input"]), lm.answer_ids(r["output"]))
                    for r in upload_rows(task, fmt, train_rows)]
        if not args.resume and os.path.exists(checkpoint):
            log(f"--no-resume: {checkpoint} is not read, training from the start")
        facts.update(train(lm, examples, args, log, checkpoint=checkpoint,
                           minutes=args.checkpoint_minutes, resume=args.resume))
        if lm.device == "cuda":
            facts["peak_gpu_mib_train"] = round(torch.cuda.max_memory_allocated() / 2**20)
        if args.save_adapter:
            path = os.path.join(out, "adapter")
            model.save_pretrained(path)
            log(f"adapter saved to {path} (weight names are the text-only model's: model.layers...)")
        if args.grad_checkpoint:
            lm.base.activation_checkpointing_disable()
    lm.to_device()

    if lm.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    outputs, splits = lm.generate_all(key, eval_prompts, eval_batch=args.eval_batch, eval_tokens=args.eval_tokens)
    if splits:
        log(f"{splits} scoring batches ran out of GPU memory and were split; lower --eval-tokens next time")
    score_seconds = time.time() - t0
    peak_score = round(torch.cuda.max_memory_allocated() / 2**20) if lm.device == "cuda" else None
    off_shape = sum(1 for o in outputs if not ALL_SHAPES[key].matches(o))
    log(f"scored {len(outputs)} rows in {score_seconds:.1f} s ({len(outputs) / score_seconds:.2f} rows/s); "
        f"{off_shape} outputs not {ALL_SHAPES[key].name}")

    with open(os.path.join(out, "predictions.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps({"id": r["id"], "output": o}, ensure_ascii=False) + "\n"
                     for r, o in zip(eval_rows, outputs))
    result = score_outputs(task, fmt, eval_rows, outputs)
    result["run"] = {
        "task": task, "format": fmt,
        "model": BASE, "base_revision": lm.base_rev, "trained": not args.no_train,
        **facts,
        "eval_file": args.eval_file, "eval_rows": len(eval_rows),
        "score_seconds": round(score_seconds, 1),
        "rows_per_second": round(len(outputs) / score_seconds, 2),
        "outputs_off_shape": off_shape,
        "tokens": tokens,
        "peak_gpu_mib_score": peak_score,
    }
    # score.json says the run is done (a queue skips a run that has one), so it is written whole and on
    # the disk before the checkpoint goes: never an empty score.json with no checkpoint to go on from.
    text = json.dumps(result, indent=2) + "\n"
    write_whole(os.path.join(out, "score.json"), lambda f: f.write(text.encode("utf-8")))
    if not args.no_train:  # the run is done: its checkpoint is no longer needed
        for path in (checkpoint, checkpoint + ".tmp"):
            try:
                os.remove(path)
            except FileNotFoundError:
                continue
            except OSError as e:
                log(f"warning: {path} not removed ({_first_line(e)})")
            else:
                log(f"removed {path}")

    log(headline(task, result))
    if task == "player":
        log("failures:", json.dumps({k: v for k, v in result["failures"].items() if v}))
        log("by depth:", json.dumps({k: v["share"] for k, v in result["by_depth"].items()}))
    elif task == "referee":
        log("marks right:", result["marks"]["share"], "wrong by spots:", json.dumps(result["wrong_by_spots"]))
        log("by kind:", json.dumps({k: v["share"] for k, v in result["by_kind"].items()}))
        log("by non-zero marks:", json.dumps({k: v["share"] for k, v in result["by_nonzero_marks"].items()}))
    elif task == "reader":
        log("unreadable:", result["unreadable"], "same words, not exact:", result["same_words_not_exact"],
            "words wrong:", result["words_wrong"], "strict on a pool word:", result["strict_pool"]["rows"])
        log("by depth:", json.dumps({k: v["share"] for k, v in result["by_depth"].items()}))
        log("by fit_valid:", json.dumps({k: v["share"] for k, v in result["by_fit_valid"].items()}))
    elif task == "proposer":
        fw, aw = result["first_word"], result["all_words"]
        log("first word: obeys", fw["obeys"]["share"], "fits", fw["fits"]["share"], "nonword", fw["nonword"]["share"],
            "none", fw["none"])
        log("all words:", aw["words"], "obeys", aw["obeys"]["share"], "valid", aw["valid"]["share"],
            "nonword", aw["nonword"]["share"], "tried", aw["tried_hit"]["count"],
            "per list", result["distinct_per_list"])
        log("recall tight:", result["recall_tight"]["share"],
            "by depth:", json.dumps({k: v["share"] for k, v in result["recall_by_depth"].items()}))
    else:
        log("confusion (true -> said):", json.dumps(result["confusion"]))
        log("by kind:", json.dumps({k: v["share"] for k, v in result["by_kind"].items()}))
    log(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
