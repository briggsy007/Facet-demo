# Entry 0: our MASSIVE claim, rerun on a laptop

On 2026-12-04 we ran the public adapter
[halfspacelabs/facet-massive-qwen3.5-0.8b](https://huggingface.co/halfspacelabs/facet-massive-qwen3.5-0.8b)
once over the 2,970 scored MASSIVE 1.1 en-US test commands, on a laptop GPU (RTX 3050, 4 GB) with
`transformers` and `peft` in bf16. It got 2,073 fully right against the 2,081
[published on 2026-11-23](https://halfspacelabs.com/writing/we-gave-facet-a-dataset-and-walked-away):
8 under, inside the tolerance of 25 commands (about one standard error) set before the run.
Only Facet's side was rerun. The Claude numbers in the video are the published ones.

| | This run | Published |
|---|---|---|
| Fully right | 2,073 | 2,081 |
| Intent right | 2,632 | 2,636 |
| Slots exactly right | 2,267 | 2,274 |

## What backs each number

- [`massive/runs/local-predictions.jsonl`](../../massive/runs/local-predictions.jsonl): every answer from this run, one `{"id", "output", "seconds"}` per command, in run order.
- [`massive/data/test.jsonl`](../../massive/data/test.jsonl): the reference answers.
- [`massive/data/dropped_test_ids.json`](../../massive/data/dropped_test_ids.json): the 4 repeated commands set aside (2,974 to 2,970).
- [`massive/score.py`](../../massive/score.py) and [`massive/test_score.py`](../../massive/test_score.py): the scorer and its tests.
- [`massive/run_local.py`](../../massive/run_local.py): the run, with the two fixes the adapter needs to load (see [`massive/README.md`](../../massive/README.md)).

Rescore from the repo root:

```sh
python -I massive/score.py massive/runs/local-predictions.jsonl
```

## Rebuilding the video

The video is drawn from the run log above, so its numbers can be rebuilt. With Python, Pillow and ffmpeg, from the repo root:

```sh
pip install pillow
python video/render.py
```

It writes `video/out/entry0.mp4`, its captions and one still per scene. [`video/README.md`](../../video/README.md) says where each scene's numbers come from.

Not affiliated with or endorsed by Anthropic or Amazon.
