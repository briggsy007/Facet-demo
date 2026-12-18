# Entry 1: three small Models split one word game

On 2026-12-15 a team of three Qwen3.5 0.8B Models served by Facet played our five-letter word game
on the same 185 validation secret words, three times. A Reader turns the board into notes, a word
finder lists candidate words, and a referee checks a word against the board; a small loop in plain
code passes text between them. The team won 171, 170 and 173 of 185. The same three Models without
the loop's extra tries won 153 of 185. Code that plays a random valid word fitting every mark so far
won 174 of the same 185, so the team plays about as well as, and no better than, random fitting
guesses from the game's word list (one draw), which no Model reads. Each Model is one training run. All 185 secret words also appear as answers
in the word finder's training rows: the split keeps games apart, not words. Nothing here was
pre-registered, and the loop was added after the first results.

| Who played | Won of 185 | 95% interval (Wilson) |
|---|---|---|
| Three Models on Facet, with the loop (three runs, 2026-12-15) | 171, 170, 173 | 87.7 to 95.4%; 87.1 to 95.0%; 89.0 to 96.3% |
| The same three, without the loop (one run, 2026-12-15) | 153 | 76.6 to 87.5% |
| One 0.8B Model alone, on a laptop (other training rows; not a matched control) | 62 | 27.1 to 40.6% |
| Code: a random valid word that fits the marks so far (one draw) | 174 | 89.7 to 96.6% |
| Code: a random common word that fits (one draw) | 181 | 94.6 to 99.2% |
| Code: our solver | 185 | 98.0 to 100.0% |

The code players are yardsticks, not Models: they read the word list, and the two random ones are
one draw each (`games.yardstick()` in [`fiveletter/games.py`](../../fiveletter/games.py), seed 0).
This entry is the story of how one task splits across narrow Models and where a small model stops.
It makes no claim against a frontier model.

## The game

Our own five-letter word game, by the standard rules. Six guesses. Any word in the game's list
(`fiveletter/words/valid.txt`, 8,636 words) is a legal guess, even one that ignores earlier marks.
The game refuses a word not in its list without using a guess. Each guess gets five marks, one per
letter: 2 for a letter in the right spot, 1 for a letter in the word but in another spot, 0 for a
letter not in the word. A game is won when the secret is guessed within six. The score is games won.

The 185 validation secret words (`fiveletter/words/answers_v.txt`) are played in the same order,
set by `games.secrets_for("valid")`, in all 39 runs below.
No game has been played on the 439 hidden secret words (`fiveletter/words/answers_b.txt`).

## How the team plays a turn

1. The Reader writes notes from the board: the guesses, the known spots, the letters the word needs,
   where they cannot go, and the letters that are out.
2. The word finder (`proposer` in the code) reads the notes and the words already tried and lists up
   to 8 words, spelled one letter at a time.
3. The game says whether it accepts each word. The referee marks each accepted word against every
   guess on the board, as if it were the secret; a word passes when its marks match the board's. The
   first word that passes is played. If none does, the word finder is asked again with the rejected
   words listed as tried, up to 6 calls a turn.
4. If still no word passes, the basic fallback plays the first word the game accepted this turn, or,
   if it accepted none, a word the team wrote on an earlier turn. Neither is checked.

The loop (`--stuck-fallback --fallback-referee --stuck-calls 12`) adds two things on such a turn: up
to 12 more word-finder calls, and the referee checks the turn's first accepted word and the earlier
words before anything is played unchecked. "Without the loop" in this entry means the basic fallback
alone (`--stuck-fallback`). Code never reads the word list and never works out a mark; only the game
does ([`fiveletter/games.py`](../../fiveletter/games.py) states the rule).

## One change at a time (laptop)

On the laptop each change was played against the run before it on the same 185 secrets, game by
game. The first four rows are unseeded runs, which repeat exactly on the laptop (two reruns of
`games-team-games-fallback` had the same result in all 185 games); the rest share a `--sample-seed`.
p is the exact two-sided sign test on the games only one run won
([`fiveletter/compare_runs.py`](../../fiveletter/compare_runs.py)).

| Change | Runs | Won of 185 | Games only the new run won / only the old run won | p |
|---|---|---|---|---|
| Add the referee to the one Model | [`games-player`](data/runs/games-player/) to [`games-player-referee`](data/runs/games-player-referee/) | 62 to 79 | 21 / 4 | 0.00091 |
| Code writes the notes instead of the Reader | [`games-team-split11k`](data/runs/games-team-split11k/) to [`games-gold-split11k`](data/runs/games-gold-split11k/) | 118 to 118 | 3 / 3 | 1.0 |
| Train the word finder on whole-game rows | [`games-team-split11k`](data/runs/games-team-split11k/) to [`games-team-games`](data/runs/games-team-games/) | 118 to 140 | 39 / 17 | 0.0046 |
| Basic fallback | [`games-team-games`](data/runs/games-team-games/) to [`games-team-games-fallback`](data/runs/games-team-games-fallback/) | 140 to 151 | 11 / 0 | 0.00098 |
| Referee checks the fallback (seed 1) | [`loop-base-s1`](data/runs/loop-base-s1/) to [`loop-fbref-s1`](data/runs/loop-fbref-s1/) | 148 to 150 | 2 / 0 | 0.5 |
| Up to 12 more word-finder calls (seed 1) | [`loop-fbref-s1`](data/runs/loop-fbref-s1/) to [`loop-fbref-stuck12-s1`](data/runs/loop-fbref-stuck12-s1/) | 150 to 164 | 16 / 2 | 0.0013 |
| Both, against the basic fallback (seed 2) | [`loop-base-s2`](data/runs/loop-base-s2/) to [`loop-fbref-stuck12-s2`](data/runs/loop-fbref-stuck12-s2/) | 150 to 163 | 13 / 0 | 0.00024 |
| Recovery rows, with the loop (seed 1) | [`loop-fbref-stuck12-s1`](data/runs/loop-fbref-stuck12-s1/) to [`rec-fbref-stuck12-s1`](data/runs/rec-fbref-stuck12-s1/) | 164 to 174 | 16 / 6 | 0.052 |
| Recovery rows, with the loop (seed 2) | [`loop-fbref-stuck12-s2`](data/runs/loop-fbref-stuck12-s2/) to [`rec-fbref-stuck12-s2`](data/runs/rec-fbref-stuck12-s2/) | 163 to 178 | 18 / 3 | 0.0015 |
| Dead end: a strict drill in the word finder's rows | [`games-team-games`](data/runs/games-team-games/) to [`games-team-games-drill-strict`](data/runs/games-team-games-drill-strict/) | 140 to 126 | 16 / 30 | 0.054 |
| No change: two sampling seeds of one setup | [`loop-base-s1`](data/runs/loop-base-s1/) to [`loop-base-s2`](data/runs/loop-base-s2/) | 148 to 150 | 15 / 13 | 0.85 |

The split itself has no matched pair: the one Model with the referee
won 79, and the first split team won 118, but the two used different Models trained on different rows, so 118 is a score, not a measured gain.
The referee-checked fallback alone did nothing we can measure; the extra calls did. Recovery rows are
training rows on tight boards whose tried list holds the word finder's own wrong words
([`fiveletter/recover_rows.py`](../../fiveletter/recover_rows.py)). On seed 1 they also cut the work,
from 25.8 to 19.2 Model calls a game and from 99 to 40 turns with no passed word. Those are calls
sent to a Model; a further 5.9 and 5.2 answers a game came from each run's cache of repeated greedy
inputs and are not counted. The 10,000-row version of that recipe won 176 with the loop, on seed 1 only.

## On Facet

We built the three Models on Facet from our own rows, one training run each, and played them
through Facet's API. Each Version's Instructions are our rules text word for word; each trained two
passes over its rows on Qwen3.5 0.8B.

| Model | Role | Built | Training rows | Approve to live | Charged (quote) | Facet's Overall eval on its hidden rows |
|---|---|---|---|---|---|---|
| `fiveletter-referee` | referee | 2026-12-10 | 9,111 | 21 min | $1.37 ($1.96) | 200 of 200, at or above its bar |
| `fiveletter-notes` | Reader | 2026-12-15 | 9,942 | 61 min | $1.94 ($2.03) | 95 of 106, below its bar |
| `fiveletter-finder` | word finder | 2026-12-15 | 9,408 | 37 min | $2.09 ($2.09) | 5 of 79, below its bar |

Overall is exact match of the whole answer against our reference, with a bar of 90%. For the word
finder that is the wrong measure: many lists are right for one board and our reference is one
random pick, so we score it by playing games. The three builds were charged $5.40. Each Model's page
also shows its training charges for the month, $7.05 for the three, which we read as the build plus
the planning step before it; the record does not split them.

The loop matters on Facet too:
from 153 to 171 (run 1), with 22 games only the loop won and 4 only the run without it, p 0.00053. Facet's runs do not repeat exactly: between each pair of the three identical runs, 17, 22 and 13 games changed hands (9 / 8, 10 / 12, 5 / 8). Their wins differed by 1 to 3 games, so a gap of 3 games between two
single runs can be noise alone. The loop wins by retrying: 23.7 Model calls and 7,786 input tokens a game in run 1, against 17.0 and 5,434 without the loop.
Those are Model calls sent; a further 5.5 answers a game (run 1) came from the run's cache of
repeated greedy inputs, so they cost nothing and are not counted (5.4 without the loop). At Facet's list price
for Qwen3.5 0.8B ($0.04 in, $0.12 out per million tokens, read 2026-12-18), the runs' own token
counts come to $0.00035, $0.00032 and $0.00031 a game with the loop and $0.00025 without it. That is
calls only, not the builds, and we did not match it to a bill.

## Same weights, no measurable difference

We exported `fiveletter-finder` v1 from Facet and ran the same weights on a laptop GPU (bf16,
`transformers` and `peft`), on 880 single validation boards: our 1,000 single-board validation rows less 120 we set aside (the ids
missing from `data/boards880/` are those 120; that they were the first word-finder build's validation
data is from our private notes, not verified here). A board counts when the list holds
at least one valid word that fits it. Facet's export bundle,
[`data/export/bundle.json`](data/export/bundle.json), says Facet serves these weights in FP8, an 8-bit format. Facet serving it: 611, 611 and 615 boards in three passes.
The same weights on the laptop: 616. Paired board by board with each Facet pass, p from 0.58 to 1.00:
no difference we can measure.

Our laptop recipe on our own 10,000 rows, trained three times changing only the training seed
(seeds 7, 8, 9): 643, 622 and 638. One of the three seed pairs differs. Seed 7 against seed 8: 57 boards only seed 7 got, 36 only seed 8, p 0.038. Seed 7 against seed 9: 54 to 49 (p 0.69); seed 8 against seed 9: 40 to 56 (p 0.13). Facet's one training run of the
finder, at 616, is below all three: against seed 7 it is 32 to 59 (p 0.0061), against seed 8, 48 to 54 (p 0.62). The laptop recipe trained on exactly the 9,408 rows Facet trained the finder on: 641, and 58 boards it got that Facet's weights did not, 33 the other way (p 0.011).
So serving costs nothing we can measure here, and Facet's one training run came in at or below the
low end of the laptop's. With three laptop seeds and one Facet training run, the cause of the 616
is not settled. On 234 of the 880 boards, none of the three Facet passes
listed a valid word. All 184 secret words of the 880 boards are answers in those 9,408 rows (4 to 58 rows each).

## Where it lost

- **Code does as well or better: 174, 181 and 185**, against 170 to 173 for the team. One draw each
  for the random players, and they read the word list.
- **The word finder is the limit.** In run 1 the extra calls (calls 7 to 18 of a turn) passed a word on 42 of 1,100 calls.
  On gizmo, turns 4 to 6 of all three runs had exactly one valid word that fit the board, and the
  finder never wrote it in 18 word-finder calls on each of those turns. The Reader's notes on those
  turns were not exact either.
- **Losses move between runs.** 41 losses over the three runs fell on 28 secret words; only gizmo and might were lost every time, and 17 were lost once.
- **The Reader slips.** The Reader's notes were exact on 701 of 758 turns in run 1. Wrong notes are the cause given for 3, 4 and 4 of the losses in the three runs. Facet's own score for it is 95 of 106 hidden rows, just under its bar.
- **Facet's training run of the word finder came in low** on single boards (above); the cause is not settled.
- **Without the loop the team won 153 of 185 (82.7%).**
- **Dead ends we kept:** the strict drill 126; the retrained Reader 136 and 150; Facet's first word finder 146 and 163, which may read high: by our private notes, that build was
  sent 120 validation boards from these 185 games, and some of them may have trained (not verified
  from Facet's record, which lists 200 validation rows for that build). The full drill's 143 does not count: its rows hold every validation secret as a pinned answer.
- **One Model alone** won 62 alone, 79 with the referee; 109 of its 123 losses were games where it played a word that did not fit
  the board. It was trained on single boards, not game rows, so it is a starting point, not a matched control.
- **Laptop and Facet were never matched.** The best laptop teams with the loop won 174, 178 and 176 (two seeds of one recipe, one of another), but with a different Reader, other training runs and seeded play.

## What this does not show

- **No pre-registration.** The headline measure moved during the work (from single boards to whole
  games) and the loop came after the first results.
- **Training and validation share words.** 185 of the 185 secret words are answers in the laptop word finder's 10,000 rows (4 to 43 rows each), and 0 of them are secrets of training games. On Facet, 185 of the 185 are answers in the 9,408 rows Facet trained the word finder on (4 to 58 rows each).
- **No game on the hidden secrets.** Every result here is on the validation secrets.
- **No matched single-Model control**, so the gain from splitting is not measured.
- **Laptop results are per seed**, and the 10,000-row recipe has one seed. Facet runs are unseeded
  and do not repeat. The training-seed effect is measured on single boards only, not games.
- **No frontier model was compared.** We have no clean, logged run of one on this game.
- **Cost is list price** times the runs' token counts, not a bill.

## Who wrote what

Our code wrote every training answer, from the public-domain word lists in
[`fiveletter/words/`](../../fiveletter/words/README.md); no model wrote one. Each Model's
Instructions are our rules text, word for word (`rules()` in
[`fiveletter/train_local.py`](../../fiveletter/train_local.py)); `check.py` compares them. Facet's
agent planned each build. The record of each of the three final builds shows a step that writes
validation and hidden rows and a charge for Facet's teacher model; every hidden row of those builds
came from our data, so the teacher wrote at most some validation rows, which do not train. The record does not say
how many, or which model the teacher is.
Facet's [privacy page](https://halfspacelabs.com/docs/privacy) says Claude runs Facet's agent and
open-weight models write examples. Facet's hidden-row scores above are on rows from our own data.

## Every whole-game run

Every whole-game run we played for this entry, on the same 185 validation secrets. Seed is
`--sample-seed` ("none": unseeded). Played is the local date the run's `games.jsonl` was last
written. "Test mode" runs had code write the notes, so they are never team results. A run on Facet
lists the tasks Facet answered; every other task ran on the laptop GPU.

| Row | Run | What ran | Loop | Seed | Played | Won of 185 |
|---|---|---|---|---|---|---|
| 1 | [`games-player`](data/runs/games-player/) | one Model alone: a player trained on 5,000 single boards (laptop) | none | none | 2026-12-10 | 62 |
| 2 | [`games-player-referee`](data/runs/games-player-referee/) | the same player plus the referee (laptop) | none | none | 2026-12-10 | 79 |
| 3 | [`games-gold-split11k`](data/runs/games-gold-split11k/) | test mode, code wrote the notes: word finder on 11,000 single-board rows plus referee (laptop) | none | none | 2026-12-09 | 118 |
| 4 | [`games-team-split11k`](data/runs/games-team-split11k/) | first split team: Reader (10,000 rows), word finder on 11,000 single-board rows, referee (laptop) | none | none | 2026-12-09 | 118 |
| 5 | [`games-gold-games`](data/runs/games-gold-games/) | test mode, code wrote the notes: word finder on 11,000 whole-game rows plus referee (laptop) | none | none | 2026-12-09 | 140 |
| 6 | [`games-team-games`](data/runs/games-team-games/) | Reader, word finder on 11,000 whole-game rows, referee (laptop) | none | none | 2026-12-09 | 140 |
| 7 | [`games-gold-games-drill-strict`](data/runs/games-gold-games-drill-strict/) | test mode, code wrote the notes: word finder on game rows plus a strict drill (laptop) | none | none | 2026-12-10 | 127 |
| 8 | [`games-team-games-drill-strict`](data/runs/games-team-games-drill-strict/) | Reader, word finder on game rows plus a strict drill, referee (laptop) | none | none | 2026-12-10 | 126 |
| 9 | [`games-gold-games-drill-full`](data/runs/games-gold-games-drill-full/) | test mode, code wrote the notes: word finder on game rows plus a full drill; its rows hold every validation secret (laptop) | none | none | 2026-12-09 | 140 |
| 10 | [`games-team-games-drill-full`](data/runs/games-team-games-drill-full/) | Reader, word finder on game rows plus a full drill (rows hold every validation secret), referee (laptop) | none | none | 2026-12-09 | 143 |
| 11 | [`games-team-games-reader2`](data/runs/games-team-games-reader2/) | Reader retrained on game boards, word finder on game rows, referee (laptop) | none | none | 2026-12-10 | 136 |
| 12 | [`games-team-split11k-fallback`](data/runs/games-team-split11k-fallback/) | first split team with the basic fallback (laptop) | basic fallback | none | 2026-12-10 | 138 |
| 13 | [`games-gold-games-fallback`](data/runs/games-gold-games-fallback/) | test mode, code wrote the notes: game-rows word finder, referee, basic fallback (laptop) | basic fallback | none | 2026-12-10 | 152 |
| 14 | [`games-team-games-fallback`](data/runs/games-team-games-fallback/) | Reader, game-rows word finder, referee, basic fallback (laptop) | basic fallback | none | 2026-12-10 | 151 |
| 15 | [`games-team-games-fallback-noise1`](data/runs/games-team-games-fallback-noise1/) | an exact rerun of games-team-games-fallback (laptop) | basic fallback | none | 2026-12-11 | 151 |
| 16 | [`games-team-games-fallback-noise2`](data/runs/games-team-games-fallback-noise2/) | a second exact rerun of games-team-games-fallback (laptop) | basic fallback | none | 2026-12-11 | 151 |
| 17 | [`games-team-games-drill-strict-fallback`](data/runs/games-team-games-drill-strict-fallback/) | strict-drill team with the basic fallback (laptop) | basic fallback | none | 2026-12-10 | 138 |
| 18 | [`games-team-games-fallback-reader2`](data/runs/games-team-games-fallback-reader2/) | retrained Reader team with the basic fallback (laptop) | basic fallback | none | 2026-12-10 | 150 |
| 19 | [`loop-base-s1`](data/runs/loop-base-s1/) | game-rows team, basic fallback, sampling seed 1 (laptop) | basic fallback | 1 | 2026-12-11 | 148 |
| 20 | [`loop-base-s2`](data/runs/loop-base-s2/) | game-rows team, basic fallback, sampling seed 2 (laptop) | basic fallback | 2 | 2026-12-11 | 150 |
| 21 | [`loop-fbref-s1`](data/runs/loop-fbref-s1/) | game-rows team, referee-checked fallback, seed 1 (laptop) | checked fallback | 1 | 2026-12-11 | 150 |
| 22 | [`loop-fbref-stuck12-s1`](data/runs/loop-fbref-stuck12-s1/) | game-rows team, the loop (checked fallback and up to 12 more tries), seed 1 (laptop) | loop | 1 | 2026-12-11 | 164 |
| 23 | [`loop-fbref-stuck12-s2`](data/runs/loop-fbref-stuck12-s2/) | game-rows team, the loop, seed 2 (laptop) | loop | 2 | 2026-12-11 | 163 |
| 24 | [`rec-base-s1`](data/runs/rec-base-s1/) | word finder on game rows plus recovery rows (13,500), basic fallback, seed 1 (laptop) | basic fallback | 1 | 2026-12-14 | 161 |
| 25 | [`rec-base-s2`](data/runs/rec-base-s2/) | recovery-rows word finder (13,500), basic fallback, seed 2 (laptop) | basic fallback | 2 | 2026-12-15 | 163 |
| 26 | [`rec-fbref-stuck12-s1`](data/runs/rec-fbref-stuck12-s1/) | recovery-rows word finder (13,500), the loop, seed 1 (laptop) | loop | 1 | 2026-12-14 | 174 |
| 27 | [`rec-fbref-stuck12-s2`](data/runs/rec-fbref-stuck12-s2/) | recovery-rows word finder (13,500), the loop, seed 2 (laptop) | loop | 2 | 2026-12-15 | 178 |
| 28 | [`rec10k-base-s1`](data/runs/rec10k-base-s1/) | recovery-rows word finder (10,000), basic fallback, seed 1 (laptop) | basic fallback | 1 | 2026-12-15 | 170 |
| 29 | [`rec10k-fbref-stuck12-s1`](data/runs/rec10k-fbref-stuck12-s1/) | recovery-rows word finder (10,000), the loop, seed 1 (laptop) | loop | 1 | 2026-12-15 | 176 |
| 30 | [`facet-reader-referee-fallback`](data/runs/facet-reader-referee-fallback/) | fiveletter-reader and fiveletter-referee on Facet, laptop game-rows word finder, basic fallback | basic fallback | none | 2026-12-10 | 150 |
| 31 | [`facet-referee-fallback`](data/runs/facet-referee-fallback/) | fiveletter-referee on Facet, laptop Reader and game-rows word finder, basic fallback | basic fallback | none | 2026-12-10 | 150 |
| 32 | [`facet-all-fallback`](data/runs/facet-all-fallback/) | all on Facet: fiveletter-reader, fiveletter-proposer, fiveletter-referee, basic fallback; by our private notes this word finder's build was sent 120 validation boards from these games, so it may read high | basic fallback | none | 2026-12-10 | 146 |
| 33 | [`facet-all-fbref-stuck12`](data/runs/facet-all-fbref-stuck12/) | all on Facet: fiveletter-reader, fiveletter-proposer, fiveletter-referee, the loop; by our private notes this word finder's build was sent 120 validation boards from these games, so it may read high | loop | none | 2026-12-13 | 163 |
| 34 | [`finder-all-fallback`](data/runs/finder-all-fallback/) | all on Facet: fiveletter-reader, fiveletter-finder, fiveletter-referee, basic fallback | basic fallback | none | 2026-12-15 | 160 |
| 35 | [`finder-all-fbref-stuck12`](data/runs/finder-all-fbref-stuck12/) | all on Facet: fiveletter-reader, fiveletter-finder, fiveletter-referee, the loop | loop | none | 2026-12-15 | 170 |
| 36 | [`notes-finder-all-fallback`](data/runs/notes-finder-all-fallback/) | all on Facet: fiveletter-notes, fiveletter-finder, fiveletter-referee, basic fallback | basic fallback | none | 2026-12-15 | 153 |
| 37 | [`notes-finder-all-fbref-stuck12`](data/runs/notes-finder-all-fbref-stuck12/) | all on Facet: fiveletter-notes, fiveletter-finder, fiveletter-referee, the loop (run 1) | loop | none | 2026-12-15 | 171 |
| 38 | [`notes-finder-all-fbref-stuck12-r2`](data/runs/notes-finder-all-fbref-stuck12-r2/) | the same as run 1, played again (run 2) | loop | none | 2026-12-15 | 170 |
| 39 | [`notes-finder-all-fbref-stuck12-r3`](data/runs/notes-finder-all-fbref-stuck12-r3/) | the same as run 1, played again (run 3) | loop | none | 2026-12-15 | 173 |

`fiveletter-reader` and `fiveletter-proposer` are earlier Facet builds of the Reader and the word
finder; their records are in [`data/builds.json`](data/builds.json). Not listed: two short seed
checks and two smoke tests, which are not results.

## What backs each number

- [`data/runs/<run>/games.jsonl`](data/runs/): every game of a run, one line each: the turns, each
  Model call's input and answer, the words offered, the referee's marks, the word played, the game's
  marks and the cause of a loss. Every games-won count, pair, loss, call and token count above is
  recomputed from these.
- `data/runs/<run>/summary.json` and `run.json`: what `games.py` wrote at the end of the run and its
  settings before it. `check.py` checks each summary against its `games.jsonl`. In runs Facet served,
  both still say `backend: local` and list laptop adapters, because `games.py` records the settings it
  was started with; `facet.json` beside them names the tasks Facet answered instead.
- [`data/runs.json`](data/runs.json): the table of runs above.
- [`data/boards880/`](data/boards880/): each arm's answer on the 880 boards (id and output). The
  boards are rows of [`fiveletter/data/proposer.valid.jsonl`](../../fiveletter/data/proposer.valid.jsonl);
  `check.py` scores them with `score_outputs()` in `fiveletter/train_local.py`.
- [`data/finder_training_answers.json`](data/finder_training_answers.json): how many of the rows
  Facet trained `fiveletter-finder` on list each secret word, counted from Facet's export. The
  export's training rows are not in this repo, so these counts are the one input `check.py` cannot
  rebuild from rows.
- [`data/export/bundle.json`](data/export/bundle.json): the `bundle.json` file of Facet's export of
  `fiveletter-finder` v1, copied unchanged: the base model and its revision, the vLLM version, the
  serve flags and `"quantization": "fp8"`. `check.py` reads the quantization from it.
- [`data/builds.json`](data/builds.json): each build as Facet's record shows it to us as a customer
  (rows, times, charges, quotes, hidden-row scores, Instructions).
- [`data/prices.json`](data/prices.json): Facet's list price for Qwen3.5 0.8B, its pages and the date
  we read it.

What we took out before copying: the laptop file paths of the adapters in each `run.json` (each is
now the adapter's folder name, with its digest kept); in the 880-board files, every field but id and
output (the scorer recomputes the rest); from Facet's record, who asked for each build, the
record's ids and two fields this page does not use. In the run records and the 880-board files, every held word, and every made-up string
that is one letter from a held word or holds a blocked run, is masked as a token made from its sha256
(`#` and its first 12 hex digits), the rule `fiveletter/` keeps for every committed file;
[`masking.py`](masking.py) gives the rule, reads the tokens back before the 880 boards are scored,
and fails if a file still spells one out. Nothing else was changed.

## Check it yourself

From the repo root, with Python 3 and nothing else installed:

```sh
python -I entries/01-five-letter-team/check.py
python -I fiveletter/compare_runs.py entries/01-five-letter-team/data/runs/notes-finder-all-fallback entries/01-five-letter-team/data/runs/notes-finder-all-fbref-stuck12
python -I fiveletter/games.py --yardstick --secrets valid
```

`check.py` runs `masking.py`'s check, recomputes every number on this page from `data/` and the repo's own code, checks that
each appears here as written, and stops if the page holds a number it did not recompute. It prints
`check.py: all N numbers match` when they agree.

## Rebuilding the video

The video is drawn from the files in `data/`, so its numbers can be rebuilt. With Python, Pillow and
ffmpeg, from the repo root:

```sh
pip install pillow
python video/render_entry1.py
```

[`video/README.md`](../../video/README.md) says where each scene's numbers come from.

Join the waitlist today: https://halfspacelabs.com/waitlist

Not affiliated with or endorsed by Anthropic, Alibaba's Qwen team, the compilers of ENABLE or
12dicts, or Peter Norvig.
