"""Fine-tune a small open model on the training boards on your own machine,
then measure its share of valid moves on the validation boards.

    python fiveletter/pilot_local.py --format pairs --no-train --eval-rows 100
    python fiveletter/pilot_local.py --format pairs --rows 2000
    python fiveletter/pilot_local.py --format rows --rows 5000 --epochs 2 --save-adapter
    python fiveletter/pilot_local.py --format pairs --rows 2000 --eval-file hidden

The point is to see, for free, how many rows the game needs before a model
makes valid moves. Run it with the Python that has torch, transformers and
peft (for example the repo's .venv); the other scripts here need only the
standard library. It is run without -I, because -I also hides the user's
site-packages, where some installs keep torch's own dependencies.

The model is Qwen/Qwen3.5-0.8B. The tokenizer and chat template come from the
public adapter halfspacelabs/facet-massive-qwen3.5-0.8b, and so do the LoRA
settings: rank, alpha, dropout and target modules are read from its
adapter_config.json at run time. The base is loaded the way
massive/run_local.py loads it: the commit named in that config, the
text-only model class.

Training. Each row is one chat: the system message is game.INSTRUCTIONS for
the format, the user message is the board text (the same text export.py
writes), the assistant message is the solver's move. Loss is on the move and
the end-of-turn token only. AdamW, learning rate 2e-4, a short warmup, then
a linear decay to zero; an effective batch of 16 through gradient
accumulation; bf16 autocast when the GPU supports it; activation
checkpointing, so 8 rows a pass fit in about 2.4 GB. The training rows are
the first --rows boards of train.boards.jsonl after a shuffle with a fixed
seed. Thinking is off: the chat template's generation prompt already closes
an empty thinking block, as in massive/run_local.py.

Scoring. Greedy decoding held to the pattern ^[a-z]{5}$, the way a server
with regex-constrained output would do it: at each step only tokens made of
lowercase letters a-z, and no longer than the letters still needed, are
allowed; once five letters are written only the end-of-turn token is. So
every move has the right shape, and the measure is whether it is a real word
that fits every mark. Moves are graded by grader.py through score.py's
scoring function.

Writes into --out (default fiveletter/runs/<format>-<rows>, with -hidden
added when scoring the hidden boards):
  predictions.jsonl  one {"id", "output"} per board, in boards-file order
  score.json         score.py's result plus run facts (rows, epochs, steps,
                     seconds, tokens per board, peak GPU memory)
  log.txt            everything this script printed
  adapter/           the trained LoRA, with --save-adapter

The Hugging Face hub is used offline unless HF_HUB_OFFLINE is set to 0, and
hub kernels are off unless USE_HUB_KERNELS is set to YES.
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
EVAL_FILES = {"valid": "valid.boards.jsonl", "hidden": "hidden.boards.jsonl"}

SHUFFLE_SEED = 20261207  # picks the training rows
TRAIN_SEED = 7  # LoRA init and epoch order
EFFECTIVE_BATCH = 16
WARMUP_SHARE = 0.05  # of all optimizer steps, at least one step
LETTERS_ONLY = re.compile(r"[a-z]+")


class Log:
    """Print and keep a copy for log.txt."""

    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8", newline="\n")

    def __call__(self, *parts):
        line = " ".join(str(p) for p in parts)
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def pick_train_boards(n):
    boards = export.read_boards(os.path.join(DATA, "train.boards.jsonl"))
    if n > len(boards):
        raise SystemExit(f"--rows {n} is more than the {len(boards)} training boards")
    random.Random(SHUFFLE_SEED).shuffle(boards)
    return boards[:n]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fine-tune a small model on the boards and measure valid moves.")
    ap.add_argument("--format", required=True, choices=game.FORMATS, help="the board text format")
    ap.add_argument("--rows", type=int, default=2000, help="training rows (default 2000)")
    ap.add_argument("--epochs", type=int, default=2, help="passes over the training rows (default 2)")
    ap.add_argument("--eval-rows", type=int, default=0, help="score the first M boards (default: all)")
    ap.add_argument("--eval-file", default="valid", choices=sorted(EVAL_FILES), help="boards to score")
    ap.add_argument("--out", help="output folder (default fiveletter/runs/<format>-<rows>)")
    ap.add_argument("--no-train", action="store_true", help="score the untrained base")
    ap.add_argument("--save-adapter", action="store_true", help="save the trained LoRA under OUT/adapter")
    ap.add_argument("--batch", type=int, default=8, help="training rows per forward pass (default 8)")
    ap.add_argument("--eval-batch", type=int, default=32, help="at most this many boards per generate call (default 32)")
    ap.add_argument("--eval-tokens", type=int, default=4096,
                    help="at most about this many prompt tokens per generate call (default 4096)")
    ap.add_argument("--lr", type=float, default=2e-4, help="peak learning rate (default 2e-4)")
    ap.add_argument("--no-grad-checkpoint", dest="grad_checkpoint", action="store_false",
                    help="keep all activations in training: faster, but about 1.2 GB per row on this model")
    args = ap.parse_args(argv)
    rows = 0 if args.no_train else args.rows
    if not args.no_train and (rows < 1 or args.epochs < 1):
        ap.error("--rows and --epochs must be 1 or more")
    if args.batch < 1 or EFFECTIVE_BATCH % args.batch:
        ap.error(f"--batch must divide {EFFECTIVE_BATCH}")
    if args.eval_rows < 0 or args.eval_batch < 1 or args.eval_tokens < 1:
        ap.error("--eval-rows must be 0 or more, --eval-batch and --eval-tokens 1 or more")
    out = args.out or os.path.join(
        HERE, "runs", f"{args.format}-{rows}" + ("" if args.eval_file == "valid" else f"-{args.eval_file}"))
    os.makedirs(out, exist_ok=True)
    log = Log(os.path.join(out, "log.txt"))
    log("args:", json.dumps(vars(args), sort_keys=True))

    eval_boards = scoring.read_boards(os.path.join(DATA, EVAL_FILES[args.eval_file]))
    if args.eval_rows:
        eval_boards = eval_boards[: args.eval_rows]
    train_boards = pick_train_boards(rows) if rows else []

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    # In training mode transformers reaches for compiled kernels from the hub
    # for the model's linear-attention layers. They need Triton, which a
    # Windows laptop usually lacks, and offline the lookup fails outright. The
    # plain PyTorch path is correct, only slower.
    os.environ.setdefault("USE_HUB_KERNELS", "NO")
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

    random.seed(TRAIN_SEED)
    torch.manual_seed(TRAIN_SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float32
    if device == "cuda":
        log("gpu:", torch.cuda.get_device_name(0),
            f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB", "bf16" if bf16 else "no bf16")
    else:
        log("no GPU: running on the CPU in float32, slowly")

    tok = AutoTokenizer.from_pretrained(REPO)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    system = game.INSTRUCTIONS[args.format]

    def prompt_ids(board_text):
        text = tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": board_text}],
            tokenize=False, add_generation_prompt=True)
        return tok(text, add_special_tokens=False)["input_ids"]

    # Same LoRA settings as the public adapter. Its base path ends in the
    # base's commit, which we load (as massive/run_local.py does).
    public = LoraConfig.from_pretrained(REPO)
    base_rev = public.base_model_name_or_path.rstrip("/").split("/")[-1]
    base_rev = base_rev if len(base_rev) == 40 else None
    base = AutoModelForCausalLM.from_pretrained(BASE, revision=base_rev, dtype=dtype)
    log(f"base {BASE} at {base_rev or 'main'} as {type(base).__name__}, {dtype}")

    # The public adapter's module names are suffixes, so they are the same on
    # the text-only model; only its saved weight names carry the extra
    # ".language_model." segment, which matters when loading weights, not here.
    linear = {n.split(".")[-1] for n, m in base.named_modules() if isinstance(m, torch.nn.Linear)}
    targets = sorted(public.target_modules)
    missing = [t for t in targets if t not in linear]
    if missing:
        log("target modules not on the text-only model, left out:", missing)
        targets = [t for t in targets if t in linear]
    log(f"lora r={public.r} alpha={public.lora_alpha} dropout={public.lora_dropout} targets={targets}")

    instr_tokens = len(tok(system, add_special_tokens=False)["input_ids"])
    eval_rows_text = export.export_rows(eval_boards, args.format)
    eval_prompts = [prompt_ids(r["input"]) for r in eval_rows_text]
    board_tokens = [len(tok(r["input"], add_special_tokens=False)["input_ids"]) for r in eval_rows_text]
    tokens = {
        "instructions": instr_tokens,
        "board_mean": round(sum(board_tokens) / len(board_tokens), 1),
        "board_max": max(board_tokens),
        "prompt_mean": round(sum(map(len, eval_prompts)) / len(eval_prompts), 1),
        "prompt_max": max(map(len, eval_prompts)),
    }
    log("tokens:", json.dumps(tokens))

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    facts = {"rows_trained": rows, "epochs": 0 if args.no_train else args.epochs, "steps": 0,
             "train_seconds": 0.0, "train_rows_per_second": None, "final_loss": None,
             "peak_gpu_mib_train": None}

    model = base
    if not args.no_train:
        cfg = LoraConfig(r=public.r, lora_alpha=public.lora_alpha, lora_dropout=public.lora_dropout,
                         target_modules=targets, bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(base, cfg)  # adapter weights stay float32 over a bf16 base
        if args.grad_checkpoint:
            base.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
            base.enable_input_require_grads()
        model.to(device)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log(f"trainable parameters: {trainable:,}")
        facts.update(train(model, base, tok, train_boards, args, prompt_ids, end_id, device, bf16, log, torch))
        if device == "cuda":
            facts["peak_gpu_mib_train"] = round(torch.cuda.max_memory_allocated() / 2**20)
        if args.save_adapter:
            path = os.path.join(out, "adapter")
            model.save_pretrained(path)
            log(f"adapter saved to {path} (weight names are the text-only model's: model.layers...)")
        if args.grad_checkpoint:
            base.activation_checkpointing_disable()
    else:
        model.to(device)
    model.eval()

    # Constrained decoding. lengths[t] is the letter count of token t when its
    # text is only a-z, else 0; allowed[r] is the set of tokens that may come
    # next when r letters are still needed (r = 0: only the end-of-turn token).
    pieces = tok.convert_ids_to_tokens(list(range(len(tok))))
    letter_len = [len(p) if isinstance(p, str) and LETTERS_ONLY.fullmatch(p) else 0 for p in pieces]
    vocab = model.get_output_embeddings().weight.shape[0]
    letter_len += [0] * (vocab - len(letter_len))
    lengths = torch.tensor(letter_len, device=device)
    allowed = torch.zeros(game.SIZE + 1, vocab, dtype=torch.bool, device=device)
    allowed[0, end_id] = True
    for r in range(1, game.SIZE + 1):
        allowed[r] = (lengths >= 1) & (lengths <= r)
    log("allowed tokens by letters still needed:",
        {r: int(allowed[r].sum()) for r in range(game.SIZE + 1)})

    class FiveLetters(LogitsProcessor):
        def __init__(self, start):
            self.start = start

        def __call__(self, input_ids, scores):
            written = lengths[input_ids[:, self.start:]].sum(dim=1)
            need = (game.SIZE - written).clamp(min=0)
            return scores.masked_fill(~allowed[need], float("-inf"))

    def generate_chunk(chunk):
        width = max(len(eval_prompts[i]) for i in chunk)
        ids = torch.full((len(chunk), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for j, i in enumerate(chunk):  # left padding
            p = eval_prompts[i]
            ids[j, width - len(p):] = torch.tensor(p)
            mask[j, width - len(p):] = 1
        ids, mask = ids.to(device), mask.to(device)
        with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
            gen = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=game.SIZE + 1,
                                 do_sample=False, eos_token_id=end_id, pad_token_id=tok.pad_token_id,
                                 logits_processor=LogitsProcessorList([FiveLetters(width)]))
        for j, i in enumerate(chunk):
            outputs[i] = tok.decode(gen[j, width:], skip_special_tokens=True).strip()

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    # Batches of similar length, each at most --eval-batch boards and about
    # --eval-tokens prompt tokens. A batch that runs out of GPU memory is
    # split in two and tried again.
    order = sorted(range(len(eval_prompts)), key=lambda i: (len(eval_prompts[i]), i))
    chunks, chunk = [], []
    for i in order:
        width = len(eval_prompts[i])  # the longest so far, as order is by length
        if chunk and (len(chunk) == args.eval_batch or width * (len(chunk) + 1) > args.eval_tokens):
            chunks.append(chunk)
            chunk = []
        chunk.append(i)
    chunks.append(chunk)
    outputs = [None] * len(eval_prompts)
    splits = 0
    t0 = time.time()
    while chunks:
        chunk = chunks.pop(0)
        try:
            generate_chunk(chunk)
        except torch.OutOfMemoryError:
            if len(chunk) == 1:
                raise
            torch.cuda.empty_cache()
            splits += 1
            half = len(chunk) // 2
            chunks[:0] = [chunk[:half], chunk[half:]]
    if splits:
        log(f"{splits} scoring batches ran out of GPU memory and were split; lower --eval-tokens next time")
    score_seconds = time.time() - t0
    peak_score = round(torch.cuda.max_memory_allocated() / 2**20) if device == "cuda" else None
    short = sum(1 for o in outputs if not re.fullmatch(r"[a-z]{5}", o))
    log(f"scored {len(outputs)} boards in {score_seconds:.1f} s "
        f"({len(outputs) / score_seconds:.2f} boards/s); {short} outputs not five letters")

    pred_lines = [json.dumps({"id": b["id"], "output": o}, ensure_ascii=False) + "\n"
                  for b, o in zip(eval_boards, outputs)]
    with open(os.path.join(out, "predictions.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(pred_lines)
    result = scoring.score(eval_boards, pred_lines, args.format, scoring.load_grader())
    result["run"] = {
        "model": BASE, "base_revision": base_rev, "trained": not args.no_train,
        **facts,
        "eval_file": args.eval_file, "eval_rows": len(eval_boards),
        "score_seconds": round(score_seconds, 1),
        "boards_per_second": round(len(outputs) / score_seconds, 2),
        "outputs_not_five_letters": short,
        "tokens": tokens,
        "peak_gpu_mib_score": peak_score,
    }
    with open(os.path.join(out, "score.json"), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(result, indent=2) + "\n")

    log(f"share valid: {result['valid']}/{result['rows']} = {result['share']} "
        f"(95% {result['wilson95']}); matches solver {result['matches_solver']}")
    log("failures:", json.dumps({k: v for k, v in result["failures"].items() if v}))
    log("by depth:", json.dumps({k: v["share"] for k, v in result["by_depth"].items()}))
    log("by fit_valid:", json.dumps({k: v["share"] for k, v in result["by_fit_valid"].items()}))
    log("by source:", json.dumps({k: v["share"] for k, v in result["by_source"].items()}))
    log(f"wrote {out}")
    return 0


def train(model, base, tok, boards, args, prompt_ids, end_id, device, bf16, log, torch):
    """Train the LoRA in place; return the run facts."""
    examples = []
    for r in export.export_rows(boards, args.format):
        p = prompt_ids(r["input"])
        a = tok(r["output"], add_special_tokens=False)["input_ids"] + [end_id]
        examples.append((p, a))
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
            ids = torch.full((len(idx), width), tok.pad_token_id, dtype=torch.long)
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
            "final_loss": round(final, 4)}


if __name__ == "__main__":
    sys.exit(main())
