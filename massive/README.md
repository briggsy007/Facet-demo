# MASSIVE, en-US: data and scorer

The data and the scorer behind
["We gave Facet a dataset and walked away"](https://halfspacelabs.com/writing/we-gave-facet-a-dataset-and-walked-away)
and the model
[halfspacelabs/facet-massive-qwen3.5-0.8b](https://huggingface.co/halfspacelabs/facet-massive-qwen3.5-0.8b),
rebuilt from Amazon's public release so anyone can check the numbers.

## Files

| File | What it is |
|---|---|
| `prepare.py` | Downloads MASSIVE 1.1 from Amazon's official link (named in the [alexa/massive README](https://github.com/alexa/massive)), reads only `en-US.jsonl` from the tarball and writes everything in `data/`. Standard library only. |
| `score.py` | Scores a predictions file against `data/test.jsonl`: fully right, intent right, slots exactly right. Standard library only. |
| `test_score.py` | Unit tests for the scorer (`unittest`). |
| `run_local.py` | Runs the public adapter on the test commands on your own machine and writes a predictions file for `score.py`. Needs `torch`, `transformers` and `peft`. |
| `data/train.jsonl` | The 11,514 training rows. |
| `data/dev.jsonl` | The 2,033 dev rows (MASSIVE's own validation split; the essay does not use it). |
| `data/test.jsonl` | The 2,974 test rows. |
| `data/dropped_test_ids.json` | The 4 test rows set aside before scoring, and the rule that picks them. |
| `data/facet_train_upload.jsonl` | The training rows in the shape a Facet training upload takes. |
| `data/facet_eval_upload.jsonl` | The test rows in the shape a Facet eval upload takes. |

`.cache/` holds the downloaded tarball and is git-ignored.

### Row format

Each line of `train.jsonl`, `dev.jsonl` and `test.jsonl` is

```json
{"id": "0", "input": "wake me up at five am this week", "output": "{\"intent\": \"alarm_set\", \"slots\": [{\"type\": \"time\", \"value\": \"five am\"}, {\"type\": \"date\", \"value\": \"this week\"}]}"}
```

- `id` is MASSIVE's own row id.
- `input` is MASSIVE's `utt`, unchanged.
- `output` is a JSON string in exactly the model card's format: `intent`, then `slots`, each slot
  `{"type", "value"}`, in the order the spans appear in `annot_utt`, values copied word for word.

`prepare.py` checks that every slot value is words of its command; it found none that is not.
Taking the brackets out of every `annot_utt` gives back its `utt` exactly.

### The 4 set-aside test rows

The essay scores 2,970 of 2,974 test commands, "after setting aside 4 commands that appear twice".
In en-US exactly 4 commands appear twice within the test split, each pair with the same intent and slots:

| Kept | Set aside | Command |
|---|---|---|
| 494 | 1372 | what's a good joke |
| 12606 | 12607 | i need to get a ticket via train to orlando from hwood |
| 13740 | 13741 | what's the currency exchange rate for china |
| 15592 | 15593 | tweet complain at comcast |

The rule: a test command whose input is the same as an earlier test row's is set aside, and the first
copy is kept. Comparing case-insensitively or without punctuation finds the same 4. Readings across
splits do not give 4: 21 test commands also appear in train, 26 in train or dev. Which copy of each pair
the essay kept is not published; since both copies have the same input and the same answer, a model
that answers the same input the same way scores the same either way.

## Scoring

```sh
python -I massive/score.py predictions.jsonl          # the 2,970 scored rows
python -I massive/score.py predictions.jsonl --all    # all 2,974
python -I massive/score.py predictions.jsonl --json   # totals as JSON
```

`predictions.jsonl` has one `{"id", "output"}` per line, where `output` is the model's raw answer
(a JSON string) or the parsed object.

- **Intent right**: the intent matches.
- **Slots exactly right**: the same number of slots, and each slot's type and words match the
  reference, ignoring case and spacing (both sides lowercased, trimmed, whitespace runs collapsed;
  punctuation, articles and prepositions all count).
- **Fully right**: intent right and slots exactly right.
- **Slot order counts** in the headline numbers, since the model card and the task description both
  say slots go in the order they appear. The order-free counts are printed beside them.
- An answer that is missing, not valid JSON (code fences and trailing text included), not an object,
  or without a string `intent` is wrong on everything. One with a good intent but bad `slots` can still
  be intent right. Bad prediction lines are counted and skipped, never a crash.
- If an id appears more than once in the predictions, the first line is used and the repeats are counted.
  A missing id is wrong on everything.

Run the tests:

```sh
python -I -m unittest discover -s massive -p "test_*.py" -v
```

## Running the public adapter yourself

```sh
pip install torch transformers peft
python massive/run_local.py                    # writes massive/runs/local-predictions.jsonl
python -I massive/score.py massive/runs/local-predictions.jsonl
```

The script picks up where an earlier run stopped, and this repo already holds a finished run in
`massive/runs/local-predictions.jsonl`. For a run of your own, write to a new file:
`python massive/run_local.py --out my-run.jsonl`, then score that file.

It needs about 2 GB of GPU memory and also runs on a CPU, slowly. Decoding is greedy, at most 128 new
tokens, with the adapter's own `system_prompt.txt`.

### One run, 2026-12-04

`runs/local-predictions.jsonl` is one pass over the 2,970 scored test commands on a laptop GPU
(RTX 3050, 4 GB), with `transformers` and `peft`, bf16 weights, batches of 8, about 31 minutes.

| | This run | Published |
|---|---|---|
| Fully right | 2,073 | 2,081 |
| Intent right | 2,632 | 2,636 |
| Slots exactly right | 2,267 | 2,274 |

The run is 8 commands (0.3 points) under the published count. One standard error on 2,970 rows is
about 25 commands, so the two agree. The published figures came from a different runtime and scorer,
which this repo does not have, so a small gap either way is expected. Ignoring slot order gives 2,074.

Two things in the published adapter need handling, and `run_local.py` does both:

- Its config names the base model by the folder it was trained from, so a plain
  `AutoPeftModelForCausalLM.from_pretrained(...)` fails. The script loads `Qwen/Qwen3.5-0.8B` at the
  commit that folder name ends in.
- Its weights are named for the base's image-and-text wrapper (`model.language_model.layers...`). On the
  text-only model the same layers sit one level up, so the script drops that name segment. Loaded
  without this, the adapter raises no error and changes nothing: you get the base model's answers.

## Rerunning

```sh
python -I massive/prepare.py
```

It downloads about 40 MB once into `massive/.cache/`, checks the tarball's sha256 against the one
pinned in the script (`4cba5faa…0491577`) and stops if it differs, prints the row and intent counts
(train 11,514, dev 2,033, test 2,974, 60 intents), and rewrites `data/`. Rerunning gives the same
files byte for byte.

## Facet upload files

A Facet upload (`create_upload` with kind `training` or `eval`, then `add_upload_rows`) takes rows of
`{"input": "...", "output": "..."}`; there is no id field, so the `facet_*` files leave it out and keep
the same order as `train.jsonl` and `test.jsonl`. Every eval row needs its `output`. Rows go in at most
1,000 per call, passing `after` (the rows already sent). An upload holds at most 20,000 training rows
or 5,000 eval rows, so 11,514 training rows (12 calls) and 2,974 eval rows (3 calls) both fit. The eval
upload holds all 2,974 test rows, as the essay gave them; the 4 repeats are set aside at scoring.

## Licence and attribution

The data in `data/` is derived from **MASSIVE 1.1** by Amazon.com, Inc. or its affiliates
(https://github.com/alexa/massive), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: only the en-US locale is kept,
and each row is rewritten as `{"id", "input", "output"}` with the slots parsed from `annot_utt`.
MASSIVE translates and includes English data from [SLURP](https://github.com/pswietojanski/slurp),
also under CC BY 4.0.

If you use this data, please cite the
[MASSIVE paper](https://arxiv.org/abs/2204.08582) and the
[SLURP paper](https://aclanthology.org/2020.emnlp-main.588/), as MASSIVE asks.
