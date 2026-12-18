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

# Lab Notebook, entry 1: Three small models, one word game

A 74.2 second video of our five-letter word game, played by a team of three Qwen3.5 0.8B Models (a
Reader, a word finder and a referee) with a small loop in plain code. Nothing was filmed: every
frame is drawn from the run records in `entries/01-five-letter-team/data/` and the code in
`fiveletter/`. The entry's page is [`entries/01-five-letter-team/README.md`](../entries/01-five-letter-team/README.md).

## Rebuild

Python 3 with Pillow, and ffmpeg on your PATH for the MP4. From the repo root:

```sh
pip install pillow
python video/render_entry1.py               # stills, captions and the MP4
python video/render_entry1.py --stills-only # stills and captions, no MP4
```

It writes `out/entry1.mp4` (same format as entry 0, not kept in git), `out/entry1.srt` (the words
on screen, scene by scene) and one still per scene, `out/stills/entry1-scene*.png`. Every cue of
the `.srt` stays up at least 2 seconds, but some hold several hundred characters, so it is a
transcript, not a caption track to read at speed: as with entry 0, the words on screen are the
captions. A run takes
about half a minute, most of it replaying the code yardsticks. It uses relative paths only,
downloads nothing and calls no model. `render_entry1.py` takes its fonts, frame and caption helpers
from `render.py` unchanged.

The board is a vertical log, one guess a line, with a shape and a digit under each letter: a blue
circle for 2 (right letter, right spot), an orange diamond for 1 (in the word, another spot), a
grey dash for 0 (not in the word). Colour is never the only signal.

### What render_entry1.py checks before it writes anything

- The three font files match the sha256 values pinned in `render.py`.
- Each run it reads holds 185 games on the validation secret words, in the order
  `games.secrets_for("valid")` gives; its games won (counted from `games.jsonl`) equal the number
  the entry states; and where the run has a `summary.json`, its wins and its 95% interval agree.
- Every paired count (games only one run won) from `fiveletter/compare_runs.py` equals the one the
  entry states, and so do the code yardsticks from `games.yardstick()`, the 880-board totals
  rescored row by row with `train_local.score_outputs()` (after
  `entries/01-five-letter-team/masking.py` reads the masked strings back), the seed pairs, the word overlap, the replayed game, the
  calls per game, the extra calls that passed, and every fact the gizmo scene states.
- `data/runs.json` and each `facet.json` name the three Facet Models and the day they played.
- Each still scene, the replay's final state, each turn of the replay, the last state of the turn
  it plays slowly, and the full table of scene 3 stay on screen at least 2 seconds after their fade. The whole video is 30 to 75 seconds.
- Every piece of text is at least 22 px, at least 40 px from every edge, inside its panel, and
  overlaps no other piece of text.

If any of these differs, it stops and writes nothing.

## Where each scene's numbers come from

`runs/X` means `entries/01-five-letter-team/data/runs/X/games.jsonl`. "r1, r2, r3" are the three
identical Facet runs `notes-finder-all-fbref-stuck12`, `-r2` and `-r3`.

| Scene | Time | Numbers | Source |
|---|---|---|---|
| 1. The card | 0 to 7.0 s | Games won of 185: the team on Facet with the loop 171, 170, 173; without the extra tries 153; one Model alone 62; code playing a random valid word that fits 174. The 95% intervals. All 185 secret words are answers in the word finder's training rows. | r1, r2, r3, `runs/notes-finder-all-fallback`, `runs/games-player`; `games.yardstick()` (seed 0); Wilson intervals with `fiveletter/score.py`'s z, rounded once from the exact bounds. The overlap: `data/finder_training_answers.json` (counts from the 9,408 rows `fiveletter-finder` trained on), and again on the 10,000 laptop rows `play_rows.mix_rows("games+recover", 10000)` rebuilds, where no validation secret is a training game's secret. |
| 2. One move, three Models | 7.0 to 26.5 s | Game 1 of r1, tepid, chosen by a stated rule: the first won game, in run order, where the referee failed a word. Each turn's notes, word list and checks; won in 4 guesses; 15 Model calls (Reader 4, word finder 4, referee 7); 10.3 seconds; 23.7 Model calls a game over r1. | The game's record in r1: `turns[].notes`, `calls[].words`, `offers[]` (accepted, referee, passed), `guesses`, `calls_by_model`, `seconds`. Calls are calls sent to a Model; answers reused from the run's own cache are not counted. |
| 3. One change at a time | 26.5 to 41.2 s | Ten laptop changes, each with games won before and after, the games gained and lost, and the sign test p. The noise line: one setup on two seeds, 148 and 150, 13 and 15 games won by one only, p 0.85. | `compare_runs.compare()` on the pairs named in `CHANGES` in the script (`runs/games-player` and `-referee`; `games-team-split11k`, `games-gold-split11k`, `games-team-games`, `-drill-strict`, `-fallback`; `loop-base-s1`, `loop-fbref-s1`, `loop-fbref-stuck12-s1` and `-s2`, `loop-base-s2`; `rec-fbref-stuck12-s1` and `-s2`). The split row (79 to 118) changes Models and rows at once, so it shows no pair. |
| 4. The team on Facet, beside code | 41.2 to 50.2 s | 171, 170, 173 with the loop; 153 without; code 185, 181, 174. Identical runs disagree on 17, 22 and 13 games. The loop against no extra tries: gained 22, lost 4, p 0.00053. | r1, r2, r3, `runs/notes-finder-all-fallback`; `games.yardstick()`; `compare_runs.compare()`. The two random code players are one draw each. |
| 5. Same weights, no measurable difference | 50.2 to 59.2 s | The word finder alone on 880 single boards, boards with a valid word: Facet 611, 611, 615; the same weights on a laptop GPU 616; our laptop recipe on our own 10,000 rows, three training seeds, 643, 622, 638; the laptop recipe on the 9,408 rows Facet trained `fiveletter-finder` on, one training run, 641. p 0.58 to 1.00 between the same weights. Of the three seed pairs, one differs (seed 7 against seed 8, p 0.038; the others p 0.69 and 0.13), so the cause of the 616 is not settled. | `data/boards880/*.jsonl`, read back with `masking.unmask()` and rescored against `fiveletter/data`'s validation boards with `train_local.score_outputs()`; p from `compare_runs.sign_test()` on the boards where two arms differ. The row counts: `data/finder_training_answers.json` and `play_rows.mix_rows("games+recover", 10000)`. |
| 6. Where a small model stops | 59.2 to 68.2 s | gizmo, chosen as the secret lost in all three Facet runs, each time after the fallback. Turns 4 to 6: one word in the game's list fits; 18 word finder calls a turn; notes not exact; no word passed the referee. 38 different words in r1, two with 4 of 5 letters in place (gidmo, gimmo). Extra finder calls that gave a word the referee passed: 42 of 1,100 in r1. | gizmo's record in r1, r2 and r3: `turns[].fit_valid`, `calls`, `notes_exact`, `how`, `wrote_secret`. The 42 of 1,100: calls 7 to 18 of a turn in r1 with `passed_word`. |
| 7. End card | 68.2 to 74.2 s | None. | The repo, the waitlist, the word-list licences (see `fiveletter/NOTICE.md`). |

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
- Entry 1's word lists come from ENABLE and 12dicts, both public domain; see `fiveletter/NOTICE.md`.

Entry 0: not affiliated with or endorsed by Anthropic or Amazon.
Entry 1: not affiliated with or endorsed by Alibaba's Qwen team, the compilers of ENABLE or 12dicts,
or Peter Norvig.
