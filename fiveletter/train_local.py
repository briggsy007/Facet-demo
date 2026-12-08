"""Train one Model of the team on your own machine, then score it.

    python fiveletter/train_local.py --task referee --format spaced --no-train --eval-rows 100
    python fiveletter/train_local.py --task referee --format spaced --rows 8000
    python fiveletter/train_local.py --task wordcheck --format spaced --rows 6000
    python fiveletter/train_local.py --task player --format pairs --rows 2000
    python fiveletter/train_local.py --task referee --format spaced --rows 8000 --eval-file hidden

The team has three Models, each for one narrow task:
  player     the board -> one five-letter word
  referee    one guess and one candidate word -> the five marks the guess
             would get if the candidate were the secret word
  wordcheck  five letters -> yes or no: is this a real English word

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
checkpointing, so 8 rows a pass fit on a 4 GB card. The training rows are the
first --rows rows of the task's training file after a shuffle with a fixed
seed. Thinking is off: the chat template's generation prompt already closes
an empty thinking block.

Scoring. Greedy decoding held to the task's output shape, the way a server
with schema-constrained output would do it:
  player     ^[a-z]{5}$
  referee    ^[012]{5}$
  wordcheck  exactly yes or no
Each shape is a small automaton over characters (Shape below). From it, one
table per task gives the tokens allowed next for each state, built once from
the vocabulary: a token is allowed when every character of its text leads on
from the state, and the end-of-turn token only where the output may end. So
every output has the right shape, and the score measures only whether it is
right.

Writes into --out (default fiveletter/runs/<task>-<format>-<rows>, with
-hidden added when scoring the hidden rows):
  predictions.jsonl  one {"id", "output"} per eval row, in file order
  score.json         the task's scores plus run facts (rows, epochs, steps,
                     seconds, tokens per row, peak GPU memory). The player is
                     scored by score.py; the referee and the word check by
                     score_referee and score_wordcheck below.
  log.txt            everything this script printed
  adapter/           the trained LoRA (on by default; --no-save-adapter to skip).
                     team.py loads it with --<task>-adapter.

The Hugging Face hub is used offline unless HF_HUB_OFFLINE is set to 0, and
hub kernels are off unless USE_HUB_KERNELS is set to YES.

Nothing here imports torch until a model is loaded, so the shapes and the
scoring functions can be used and tested with the standard library alone.
"""

import argparse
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

TASKS = ("player", "referee", "wordcheck")
TASK_FORMATS = {"player": game.FORMATS, "referee": game.TEAM_FORMATS, "wordcheck": game.TEAM_FORMATS}
DEFAULT_ROWS = {"player": 2000, "referee": 8000, "wordcheck": 6000}
FILES = {
    "player": {"train": "train.boards.jsonl", "valid": "valid.boards.jsonl", "hidden": "hidden.boards.jsonl"},
    "referee": {"train": "referee.train.jsonl", "valid": "referee.valid.jsonl", "hidden": "referee.hidden.jsonl"},
    "wordcheck": {"train": "wordcheck.train.jsonl", "valid": "wordcheck.valid.jsonl",
                  "hidden": "wordcheck.hidden.jsonl"},
}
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
    """

    def __init__(self, name, states, accept):
        self.name = name
        self.states = [dict(s) for s in states]
        self.accept = frozenset(accept)
        self.alphabet = frozenset(c for s in self.states for c in s)
        self.max_chars = self._longest(0, set())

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

        pieces[t] is the text of token t. The tokenizer's own piece strings will
        do: in a byte-level vocabulary a letter or a digit is itself, and a
        piece with a space marker or any other character is never allowed.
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


SHAPES = {
    "player": Shape.spots("five lowercase letters", [game.LETTERS] * game.SIZE),
    "referee": Shape.spots("five marks", ["012"] * game.SIZE),
    "wordcheck": Shape.choice("yes or no", game.WORDCHECK_ANSWERS),
}


def rules(task, fmt):
    """The rules text a task's Model gets as its system message."""
    return export.instructions("board" if task == "player" else task, fmt)


def check_task_format(task, fmt):
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; use one of {TASKS}")
    if fmt not in TASK_FORMATS[task]:
        raise ValueError(f"task {task} takes format {', '.join(TASK_FORMATS[task])}, not {fmt!r}")


def read_rows(task, which, data_dir=DATA):
    """The rows of a task's file: "train", "valid" or "hidden"."""
    return export.read_boards(os.path.join(data_dir, FILES[task][which]))


def upload_rows(task, fmt, rows):
    """{"id", "input", "output"} for each row, the text export.py writes."""
    check_task_format(task, fmt)
    if task == "player":
        return export.export_rows(rows, fmt)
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


# The model on this machine. torch is imported here, only when a model loads.

class Log:
    """Print and keep a copy for log.txt."""

    def __init__(self, path=None):
        self.f = open(path, "w", encoding="utf-8", newline="\n") if path else None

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
        self.vocab = self.base.get_output_embeddings().weight.shape[0]
        self._tensors = {}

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
        """(next state, allowed) tensors for a task's shape, built once.

        The last state is "done": the end-of-turn token was written, and only
        it or padding may follow (for rows of a batch that finished early).
        """
        if task in self._tensors:
            return self._tensors[task]
        torch, shape = self.torch, SHAPES[task]
        table = shape.table(self.pieces)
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

        temperature 0 decodes greedily; above 0 it samples n outputs at that
        temperature with top_p 1 and no top-k, from torch's generator seeded
        with seed.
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
                input_ids=ids, attention_mask=mask, max_new_tokens=SHAPES[task].max_chars + 1,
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


def train(lm, examples, args, log):
    """Train the LoRA in place on (prompt ids, answer ids) pairs; return the run facts."""
    torch, model, base = lm.torch, lm.model, lm.base
    log(f"training rows: {len(examples)}; mean tokens {sum(len(p) + len(a) for p, a in examples) / len(examples):.1f}")
    accum = EFFECTIVE_BATCH // args.batch
    micro_per_epoch = math.ceil(len(examples) / args.batch)
    steps_per_epoch = math.ceil(micro_per_epoch / accum)
    total = steps_per_epoch * args.epochs
    warmup = max(1, round(WARMUP_SHARE * total))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else max(0.0, (total - s) / max(1, total - warmup)))
    log(f"batch {args.batch} x accumulation {accum} = {EFFECTIVE_BATCH}; {total} optimizer steps, warmup {warmup}")

    backbone = base.model  # the decoder without the head, so logits are made only where the loss reads
    head = base.lm_head
    pad, device, bf16 = lm.tok.pad_token_id, lm.device, lm.bf16
    rng = random.Random(TRAIN_SEED)
    model.train()
    step, seen, recent, final = 0, 0, [], None
    t0 = time.time()
    for epoch in range(args.epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        batches = [order[i: i + args.batch] for i in range(0, len(order), args.batch)]
        for b, idx in enumerate(batches):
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
                    took = time.time() - t0
                    log(f"epoch {epoch + 1} step {step}/{total} loss {sum(recent) / len(recent):.4f} "
                        f"lr {sched.get_last_lr()[0]:.2e} {seen / took:.1f} rows/s")
                    final = sum(recent) / len(recent)
                    recent = []
    took = time.time() - t0
    log(f"trained {len(examples)} rows x {args.epochs} epochs in {took:.1f} s ({seen / took:.2f} rows/s)")
    return {"steps": step, "train_seconds": round(took, 1), "train_rows_per_second": round(seen / took, 2),
            "final_loss": None if final is None else round(final, 4)}


def score_outputs(task, fmt, eval_rows, outputs):
    """The task's scores for outputs aligned with eval_rows."""
    if task == "player":
        lines = [json.dumps({"id": r["id"], "output": o}, ensure_ascii=False) + "\n"
                 for r, o in zip(eval_rows, outputs)]
        return scoring.score(eval_rows, lines, fmt, scoring.load_grader())
    if task == "referee":
        return score_referee(eval_rows, outputs)
    return score_wordcheck(eval_rows, outputs)


def headline(task, result):
    if task == "player":
        return (f"share valid: {result['valid']}/{result['rows']} = {result['share']} "
                f"(95% {result['wilson95']}); matches solver {result['matches_solver']}")
    return f"share right: {result['right']}/{result['rows']} = {result['share']} (95% {result['wilson95']})"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train one Model of the team locally and score it.")
    ap.add_argument("--task", required=True, choices=TASKS, help="player, referee or wordcheck")
    ap.add_argument("--format", required=True, choices=game.FORMATS + game.TEAM_FORMATS,
                    help="pairs, split or rows for the player; spaced, hyphen or plain for the others")
    ap.add_argument("--rows", type=int, help="training rows (default: player 2000, referee 8000, wordcheck 6000)")
    ap.add_argument("--epochs", type=int, default=2, help="passes over the training rows (default 2)")
    ap.add_argument("--eval-rows", type=int, default=0, help="score the first M eval rows (default: all)")
    ap.add_argument("--eval-file", default="valid", choices=EVAL_FILES, help="rows to score")
    ap.add_argument("--out", help="output folder (default fiveletter/runs/<task>-<format>-<rows>)")
    ap.add_argument("--no-train", action="store_true", help="score the untrained base")
    ap.add_argument("--save-adapter", dest="save_adapter", action="store_true", default=True,
                    help="save the trained LoRA under OUT/adapter (the default)")
    ap.add_argument("--no-save-adapter", dest="save_adapter", action="store_false", help="do not save the LoRA")
    ap.add_argument("--batch", type=int, default=8, help="training rows per forward pass (default 8)")
    ap.add_argument("--eval-batch", type=int, default=32, help="at most this many rows per generate call (default 32)")
    ap.add_argument("--eval-tokens", type=int, default=4096,
                    help="at most about this many prompt tokens per generate call (default 4096)")
    ap.add_argument("--lr", type=float, default=2e-4, help="peak learning rate (default 2e-4)")
    ap.add_argument("--no-grad-checkpoint", dest="grad_checkpoint", action="store_false",
                    help="keep all activations in training: faster, but about 1.2 GB per row on this model")
    args = ap.parse_args(argv)
    if args.format not in TASK_FORMATS[args.task]:
        ap.error(f"--task {args.task} takes --format {', '.join(TASK_FORMATS[args.task])}")
    rows = 0 if args.no_train else (args.rows if args.rows is not None else DEFAULT_ROWS[args.task])
    if not args.no_train and (rows < 1 or args.epochs < 1):
        ap.error("--rows and --epochs must be 1 or more")
    if args.batch < 1 or EFFECTIVE_BATCH % args.batch:
        ap.error(f"--batch must divide {EFFECTIVE_BATCH}")
    if args.eval_rows < 0 or args.eval_batch < 1 or args.eval_tokens < 1:
        ap.error("--eval-rows must be 0 or more, --eval-batch and --eval-tokens 1 or more")
    task, fmt = args.task, args.format
    out = args.out or os.path.join(
        HERE, "runs", f"{task}-{fmt}-{rows}" + ("" if args.eval_file == "valid" else f"-{args.eval_file}"))
    os.makedirs(out, exist_ok=True)
    log = Log(os.path.join(out, "log.txt"))
    log("args:", json.dumps(vars(args), sort_keys=True))

    eval_rows = read_rows(task, args.eval_file)
    if args.eval_rows:
        eval_rows = eval_rows[: args.eval_rows]
    train_rows = pick_train_rows(task, rows) if rows else []

    lm = LocalModel(log, seed=TRAIN_SEED)
    torch = lm.torch
    system = rules(task, fmt)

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
             "train_seconds": 0.0, "train_rows_per_second": None, "final_loss": None,
             "peak_gpu_mib_train": None}
    if not args.no_train:
        model = lm.lora(args.grad_checkpoint)
        log(f"trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
        examples = [(lm.prompt_ids(system, r["input"]), lm.answer_ids(r["output"]))
                    for r in upload_rows(task, fmt, train_rows)]
        facts.update(train(lm, examples, args, log))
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
    outputs, splits = lm.generate_all(task, eval_prompts, eval_batch=args.eval_batch, eval_tokens=args.eval_tokens)
    if splits:
        log(f"{splits} scoring batches ran out of GPU memory and were split; lower --eval-tokens next time")
    score_seconds = time.time() - t0
    peak_score = round(torch.cuda.max_memory_allocated() / 2**20) if lm.device == "cuda" else None
    off_shape = sum(1 for o in outputs if not SHAPES[task].matches(o))
    log(f"scored {len(outputs)} rows in {score_seconds:.1f} s ({len(outputs) / score_seconds:.2f} rows/s); "
        f"{off_shape} outputs not {SHAPES[task].name}")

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
    with open(os.path.join(out, "score.json"), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(result, indent=2) + "\n")

    log(headline(task, result))
    if task == "player":
        log("failures:", json.dumps({k: v for k, v in result["failures"].items() if v}))
        log("by depth:", json.dumps({k: v["share"] for k, v in result["by_depth"].items()}))
    elif task == "referee":
        log("marks right:", result["marks"]["share"], "wrong by spots:", json.dumps(result["wrong_by_spots"]))
        log("by kind:", json.dumps({k: v["share"] for k, v in result["by_kind"].items()}))
        log("by non-zero marks:", json.dumps({k: v["share"] for k, v in result["by_nonzero_marks"].items()}))
    else:
        log("confusion (true -> said):", json.dumps(result["confusion"]))
        log("by kind:", json.dumps({k: v["share"] for k, v in result["by_kind"].items()}))
    log(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
