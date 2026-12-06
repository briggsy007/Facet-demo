# Lab Notebook, entry 0: Check our Opus claim on your laptop

A 40.9 second video built from the files in this repo. Scene 2 replays the real laptop run in
`massive/runs/local-predictions.jsonl`, scored command by command with `massive/score.py`. Anyone
can rebuild it.

## Rebuild

You need Python 3 with Pillow, and ffmpeg on your PATH. From the repo root:

```sh
pip install pillow
python video/render.py               # stills, captions and the MP4
python video/render.py --stills-only # stills and captions, no MP4
```

It writes:

| File | What it is |
|---|---|
| `out/entry0.mp4` | 1280x720, 30 fps, H.264 High, yuv420p, with a silent AAC-LC stereo track. Not kept in git. |
| `out/entry0.srt` | The words on screen, as captions, scene by scene. The replay's feed of commands changes every half second, so it is captioned by its label, not row by row. |
| `out/stills/scene*.png` | One frame from the middle of each scene. |

`render.py` uses relative paths only, downloads nothing and runs no code from the fonts folder.
The same inputs give the same frames. With the same ffmpeg build, two runs gave the same MP4 byte
for byte; another ffmpeg or x264 version can encode the same frames to different bytes.

### What render.py checks before it writes anything

- The three font files match the sha256 values pinned in the script.
- `score.py`'s totals for the run log are the numbers `massive/README.md` states (2,073 fully right,
  2,632 intent right, 2,267 slots exactly right, of 2,970). The replay's own count must add up to the
  same total. If either differs, it stops.
- Every piece of text is at least 22 px (font size), at least 40 px from every edge of the frame,
  and inside the panel it belongs to. A layout change that breaks one of these stops the render.

## Where each scene's numbers come from

| Scene | Time | Numbers | Source |
|---|---|---|---|
| 1. The result card | 0 to 6 s | Fully right of 2,970: Facet 2,081, Claude Opus 5.5 1,932, Claude Haiku 5.5 1,522. Per 1,000 fully right: $0.03, $14.94, $0.55. About 10,900 training rows (11,514 less 659 set aside). | The essay of 2026-11-23, [We gave Facet a dataset and walked away](https://halfspacelabs.com/writing/we-gave-facet-a-dataset-and-walked-away). Measured in bf16, before Facet moved this base to FP8 serving. |
| 2. The laptop rerun | 6 to 24.4 s | The count of fully right commands, commands scored, the feed of commands and the clock. | `massive/runs/local-predictions.jsonl`, read in run order. Each line is scored with `score.score_row` against `massive/data/test.jsonl`; the clock is the running sum of each line's `seconds`. The zero state holds for 2.2 seconds, the 31 minutes play in 14 seconds, then the final numbers hold for 2.2 seconds. The captions give the final numbers only while they hold. A feed row is the command being scored at each half second. |
| 3. Rerun beside published | 24.4 to 30.4 s | 2,073 against 2,081, a difference of 8. Intent right 2,632 against 2,636, slots exactly right 2,267 against 2,274. The 25-command tolerance. | Rerun: computed from the run log by `score.py`. Published: the essay. The tolerance was written into the plan before the run (one standard error on 2,970 rows is about 25 commands). |
| 4. Where Claude Opus 5.5 led | 30.4 to 35.4 s | Intent right: Claude Opus 5.5 2,644, Facet 2,636, Claude Haiku 5.5 2,546. The gap of 8. | The essay. |
| 5. End card | 35.4 to 40.9 s | None. | The repo, the waitlist, the price basis, the adapter and data licences. |

Costs are what each call cost: Claude at OpenRouter's prices, Facet at its published rates, calls
only. Every Claude model got the same instructions, JSON schema and intent list, with no training
examples.

## Fonts

The video uses three typefaces, all under the
[SIL Open Font License 1.1](https://openfontlicense.org). Each folder in `fonts/` holds the font file
and its `OFL.txt`, downloaded unchanged from the
[google/fonts](https://github.com/google/fonts) repository at commit `4662aa00aa3c`:

| Folder | File here | File in google/fonts | sha256 |
|---|---|---|---|
| `fonts/fraunces` | `Fraunces-VF.ttf` | `ofl/fraunces/Fraunces[SOFT,WONK,opsz,wght].ttf` | `177ff6c0…958abbb` |
| `fonts/geist` | `Geist-VF.ttf` | `ofl/geist/Geist[wght].ttf` | `73894e04…1de9659` |
| `fonts/geistmono` | `GeistMono-VF.ttf` | `ofl/geistmono/GeistMono[wght].ttf` | `d00e590b…cc7de8196` |

Fraunces is by The Fraunces Project Authors; Geist and Geist Mono are by The Geist Project Authors.
Only the file names were changed. Fraunces sets the headings, Geist the text, Geist Mono the numbers
and labels.

## Licences of what is shown

- The adapter, [halfspacelabs/facet-massive-qwen3.5-0.8b](https://huggingface.co/halfspacelabs/facet-massive-qwen3.5-0.8b), is Apache 2.0.
- MASSIVE is by Amazon, under CC BY 4.0; see `massive/README.md`.

Not affiliated with or endorsed by Anthropic or Amazon.
