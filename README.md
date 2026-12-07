# Facet demo

Data, scorers and run scripts for checking results published about [Facet](https://halfspacelabs.com), in the open.

| Folder | What it holds |
|---|---|
| [`massive/`](massive/README.md) | MASSIVE 1.1 (en-US) as input and answer rows, an exact-match scorer with tests, and a script that runs the public [facet-massive-qwen3.5-0.8b](https://huggingface.co/halfspacelabs/facet-massive-qwen3.5-0.8b) adapter on the test commands on your own machine. |
| [`banking77/`](banking77/README.md) | Banking77 as input and answer rows, and an exact-match scorer with tests. |
| [`fiveletter/`](fiveletter/README.md) | Our own five-letter word game for a small model, one move per call: word lists, boards, a code grader for the share of valid moves, a scorer with tests, and a local training pilot. |

Everything here can be rebuilt from the public sources with the `prepare.py` in each folder; `fiveletter/` has its own build order, given in its README. The converters and scorers use only the Python standard library.

## Data licences

- MASSIVE 1.1 by Amazon.com, Inc. or its affiliates, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [`massive/README.md`](massive/README.md).
- Banking77 by PolyAI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [`banking77/README.md`](banking77/README.md).
- The ENABLE word list (compiled by Alan Beale, maintained by M\Cooper) and 12dicts by Alan Beale, both public domain. See [`fiveletter/NOTICE.md`](fiveletter/NOTICE.md) and [`fiveletter/words/README.md`](fiveletter/words/README.md).

Not affiliated with or endorsed by Amazon, PolyAI or Anthropic.
