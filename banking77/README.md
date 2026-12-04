# Banking77

[Banking77](https://huggingface.co/datasets/PolyAI/banking77) is 13,083 online-banking customer messages, each labeled with one of 77 intents. This folder downloads it from PolyAI's own repository, writes it as JSONL and scores predictions against it.

## Files

| File | What it is |
|---|---|
| `prepare.py` | Downloads the two source CSVs (pinned to one commit, checked by SHA-256) and writes `data/`. Standard library only. |
| `score.py` | Scores predictions by exact intent match. |
| `test_score.py` | `unittest` tests for `score.py`. |
| `data/train.jsonl` | 10,003 rows, 77 intents (35 to 187 per intent). |
| `data/test.jsonl` | 3,080 rows, 77 intents (40 each). |

Each row is `{"id", "input", "output"}`. `input` is the message with surrounding whitespace removed (9 train and 3 test messages had some). `output` is the intent name exactly as the dataset spells it, for example `card_arrival`; one intent is `Refund_not_showing_up`, with a capital R.

The public splits repeat a few messages: 4 within train, 1 within test, and 6 that are in both. They are kept as published.

## Rerun

```sh
python -I prepare.py
python -I -m unittest discover -s . -p "test_*.py"
python -I score.py data/test.jsonl predictions.jsonl
```

Each run of `prepare.py` downloads into a new folder under `.cache/` (git-ignored). `--source-dir` reuses a folder that already holds the pinned `train.csv` and `test.csv`.

`predictions.jsonl` holds one `{"id", "output"}` per row, `output` being the model's answer. A prediction is right only when it is a string equal to the reference intent, ignoring case and surrounding whitespace. A missing prediction, an output that is not a string, an unreadable line or an id given twice counts as wrong, and every reference row counts in the denominator. A UTF-8 byte-order mark at the start of either file is ignored. `score.py` prints one JSON line with `scored`, `correct`, `accuracy`, and counts of `missing`, `malformed`, `unreadable_lines` and `extra`.

## How this relates to Facet's earlier Banking77 test

["We gave Facet a dataset and walked away"](https://halfspacelabs.com/writing/we-gave-facet-a-dataset-and-walked-away) mentions an earlier test on "322 hidden messages from Facet's built-in sample". That sample is a 3,000-message subset of Banking77 that Facet offers as a starter dataset, and its 322 hidden rows are picked inside Facet. They can't be picked from this folder.

What that means for a new result:

- **Same 322 test rows.** Only a Model built in Facet on that built-in sample is scored on the same 322 hidden rows. It is still a new build and new frontier model calls, so call it a re-run on the same hidden rows, not a reproduction of the earlier numbers.
- **A comparable test.** Uploading Banking77 rows as your own dataset hides a different 10% of them. Call that a comparable test.
- **The public test split.** Scoring on `data/test.jsonl` (3,080 rows) is the standard Banking77 test and is not comparable row for row with the 322; name it as the Banking77 test set.

With about 300 rows, one answer is 0.3 points of accuracy, and differences of a few percent between models are within noise.

## Attribution

Banking77 by PolyAI, from Casanueva et al., "Efficient Intent Detection with Dual Sentence Encoders" (2020, [arXiv:2003.04807](https://arxiv.org/abs/2003.04807)), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Source: [PolyAI-LDN/task-specific-datasets](https://github.com/PolyAI-LDN/task-specific-datasets/tree/9d081458ff52e53cf7e848f414e6e9344e4e6696/banking_data), commit `9d08145`. Changes: CSV rows written as JSONL with an `id`, and surrounding whitespace removed from each message.
