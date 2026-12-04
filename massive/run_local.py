"""Run the public MASSIVE adapter on the test commands, on your own machine.

    python massive/run_local.py                 # all scored test rows
    python massive/run_local.py --limit 50      # a quick look
    python massive/score.py massive/runs/local-predictions.jsonl

Needs torch, transformers and peft, and about 2 GB of GPU memory (it also runs
on a CPU, slowly). It writes one {"id", "output", "seconds"} line per command
and picks up where it stopped if you run it again.

Decoding is greedy with at most 128 new tokens, as the model card shows. The
system prompt is the adapter's own system_prompt.txt, which the model was
trained and scored with.
"""
import argparse
import json
import os
import time

REPO = "halfspacelabs/facet-massive-qwen3.5-0.8b"
BASE = "Qwen/Qwen3.5-0.8B"
HERE = os.path.dirname(os.path.abspath(__file__))


def read_jsonl(path):
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default=os.path.join(HERE, "data", "test.jsonl"))
    ap.add_argument("--dropped", default=os.path.join(HERE, "data", "dropped_test_ids.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "local-predictions.jsonl"))
    ap.add_argument("--limit", type=int, default=0, help="score only the first N rows")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--revision", default=None, help="adapter commit to pin")
    args = ap.parse_args()

    import torch
    from huggingface_hub import hf_hub_download
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = read_jsonl(args.test)
    if os.path.exists(args.dropped):
        with open(args.dropped, encoding="utf-8") as f:
            dropped = json.load(f)
        skip = {str(d["id"]) for d in dropped["dropped"]}
        rows = [r for r in rows if str(r["id"]) not in skip]
    if args.limit:
        rows = rows[: args.limit]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    done = set()
    if os.path.exists(args.out):
        done = {str(r["id"]) for r in read_jsonl(args.out)}
    todo = [r for r in rows if str(r["id"]) not in done]
    print(f"{len(rows)} rows, {len(done)} already done, {len(todo)} to run")
    if not todo:
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = getattr(torch, args.dtype) if device == "cuda" else torch.float32
    system = open(hf_hub_download(REPO, "system_prompt.txt", revision=args.revision), encoding="utf-8").read()
    tok = AutoTokenizer.from_pretrained(REPO, revision=args.revision)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    # Two things in the published adapter need handling before it loads on the
    # public base with transformers:
    # 1. Its config names the base by the path it was trained from, which ends in
    #    the base's commit. We load that commit of Qwen/Qwen3.5-0.8B.
    # 2. Its weights are named for the base's image-and-text wrapper
    #    (model.language_model.layers...). The text-only model has the same layers
    #    one level up (model.layers...), so we drop that one name segment. Without
    #    this the adapter loads without error and changes nothing.
    cfg = LoraConfig.from_pretrained(REPO, revision=args.revision)
    base_rev = cfg.base_model_name_or_path.rstrip("/").split("/")[-1]
    base_rev = base_rev if len(base_rev) == 40 else None
    base = AutoModelForCausalLM.from_pretrained(BASE, revision=base_rev, dtype=dtype)
    cfg.base_model_name_or_path = BASE
    model = get_peft_model(base, cfg)
    weights = load_file(hf_hub_download(REPO, "adapter_model.safetensors", revision=args.revision))
    weights = {k.replace(".language_model.", "."): v for k, v in weights.items()}
    result = set_peft_model_state_dict(model, weights)
    wanted = {n for n, _ in model.named_parameters() if "lora_" in n}
    if result.unexpected_keys or len(wanted) != len(weights):
        raise SystemExit(f"adapter did not fit the base: {len(result.unexpected_keys)} unexpected, "
                         f"{len(weights)} adapter tensors for {len(wanted)} places")
    model = model.to(device).eval()
    print(f"base {BASE} at {base_rev or 'main'}; {len(weights)} adapter tensors applied")
    print(f"loaded {REPO} on {device} as {dtype}")

    start = time.time()
    with open(args.out, "a", encoding="utf-8", newline="\n") as out:
        for i in range(0, len(todo), args.batch):
            chunk = todo[i : i + args.batch]
            prompts = [
                tok.apply_chat_template(
                    [{"role": "system", "content": system}, {"role": "user", "content": r["input"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for r in chunk
            ]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            t0 = time.time()
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=128, do_sample=False, pad_token_id=tok.pad_token_id)
            took = time.time() - t0
            for r, seq in zip(chunk, gen):
                text = tok.decode(seq[enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                out.write(json.dumps({"id": r["id"], "output": text, "seconds": round(took / len(chunk), 4)}, ensure_ascii=False) + "\n")
            out.flush()
            n = i + len(chunk)
            if n % (args.batch * 10) == 0 or n == len(todo):
                rate = n / (time.time() - start)
                print(f"{n}/{len(todo)}  {rate:.1f} rows/s  about {(len(todo) - n) / max(rate, 1e-9) / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
