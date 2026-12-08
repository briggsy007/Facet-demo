# Five-letter word game: boards, grader and scorer

Our own five-letter word-guessing game, built to test a small language model. One model call is
one move. The model reads the board (every guess so far, each with its marks) and replies with one
lowercase five-letter word. The headline measure is the share of valid moves.

Everything here is rebuilt from public-domain word lists by the scripts in this folder. The
scripts use only the Python standard library, except the local pilot.

## The game

A secret five-letter word is picked. Each guess gets one mark per letter:

| Mark | `pairs` and `split` | `rows` | Meaning |
|---|---|---|---|
| 2 | `2` | `+` | The letter is in that spot. |
| 1 | `1` | `*` | The letter is in the word, in another spot. |
| 0 | `0` | `.` | The letter is not in the word, or the word has no more copies of it than the copies marked 2 or 1. |

The marks are given in two passes. First, every letter in the right spot gets 2 and uses up that
copy of the secret word's letter. Then, left to right, a letter gets 1 if an unused copy of it is
left in the secret word (and uses it up), else 0.

A word **fits** the board when it would get the marks shown for every guess on it. Every move must
fit every mark so far. There is no limit on guesses: a game runs until the word is found.

### Example

The secret word is globe. lunar gets 1 0 0 0 0 (only the l is in the word, in another spot). olive
gets 1 2 0 0 2 (the o is in another spot; l and e are in the right spots). After those two guesses,
close, slope and globe fit the board. whole, probe, alone and olive do not: whole has h where l must
be, probe and alone have letters marked 0 (r and n), and olive has its o in spot 1, where the
board says the o is not.

### The three board formats

The same board can be written three ways. A model is trained and scored in one of them.

`pairs` is one line. Each guess is ten characters, each letter followed by its mark. Guesses are
separated by one space, oldest first:

```
l1u0n0a0r0 o1l2i0v0e2
```

`split` is one line too. Each guess is written whole, then its five marks, oldest first:

```
lunar 10000 olive 12002
```

`rows` is two lines per guess: the numbered guess with its letters spaced, then its marks under them
as `+`, `*` and `.`:

```
1. l u n a r
   * . . . .
2. o l i v e
   * + . . +
```

An empty board reads `(no guesses yet)` in every format. In `rows`, from guess 10 on, the marks line is indented
by one more space, so the marks stay under the letters.

Every model gets the same rules text before the board, word for word: `game.INSTRUCTIONS` for the
board format it reads. It explains the marks, shows the example board and asks for the word only.
`python -I fiveletter/export.py --instructions --format pairs` prints it.

## What a valid move is

A move is **valid** when all of these hold:

1. The output is exactly five lowercase letters a-z. Nothing else is allowed around them: no spaces,
   no newline, no quotes, no capitals.
2. The word is in `words/valid.txt`, the five-letter words of the public-domain ENABLE list (8,636
   words).
3. The word fits every mark on the board.

A valid move does not have to be the secret word or our solver's move. The measure is whether the
model plays by the rules, not whether it plays well.

`grader.py` is the code grader that checks this. Facet's code graders define `check(trace)` and read
`trace["input"]` and `trace["output"]`. Here the input is the board text and the output is the move.
`check` returns `(True, "fits")` or `(False, reason)`, where the reason says what went wrong in plain
words: "not five lowercase letters", "not a word in the list", "board not readable", or the mark the
move breaks, such as "l must be in spot 2 (guess 2)". The reasons name no mark symbol, so they read
the same in every format. Anything unexpected inside `check` raises, so a grader bug shows as an
error and is never counted as a failed move. `grader.py` is generated: it carries a copy of the rules
from `game.py` and the whole word list, so it needs no other file.

### How the share is measured

`score.py` renders each board in the chosen format and grades each prediction with `grader.py`'s own
`check`. Every board counts in the denominator. A missing prediction, an id predicted twice, or a
grader error counts as not valid. It prints one JSON object with:

- `rows`, `valid`, `share` and `wilson95`, the 95% Wilson interval of the share;
- `failures`, the failing rows by kind;
- `matches_solver`, how many moves equal our solver's move exactly;
- `missing`, `duplicate_ids`, `unreadable_lines` and `extra`;
- `by_source`, `by_depth` and `by_fit_valid`: rows, valid and share by the policy that played the
  board, by the number of guesses on it, and by how many words of `valid.txt` fit it.

## Files

| File | What it is |
|---|---|
| `game.py` | The rules: the marks, the fit check, the reason a word breaks a board, the two board formats and the rules text. The single source of truth. |
| `solver.py` | Our solver: one move for any board. Prints its own statistics with `--stats`. |
| `make_rows.py` | Plays games and writes the boards files and `data/manifest.json`. |
| `build_grader.py` | Writes `grader.py` from `game.py` and `words/valid.txt`. |
| `grader.py` | The code grader (generated; do not edit by hand). |
| `export.py` | Turns a boards, referee or word-check file (`--task board`, `referee` or `wordcheck`) into upload rows `{"id", "input", "output"}` in one format, or prints the rules text with `--instructions`. |
| `score.py` | Scores a predictions file with `grader.py`. |
| `pilot_local.py` | Fine-tunes a small open model on the training boards on your own GPU and scores it. Needs `torch`, `transformers` and `peft`. |
| `team_rows.py` | Writes the referee and word-check rows and `data/team_manifest.json`. See [A team of Models](#a-team-of-models). |
| `train_local.py` | Trains one Model of the team (player, referee or word check) on your own GPU and scores it. Needs `torch`, `transformers` and `peft`. |
| `team.py` | The team's loop: a player proposes, a referee and a word check check. Runs on local adapters, an OpenAI-compatible endpoint, or fake Models. |
| `test_*.py` | Unit tests (`unittest`) for each script and for the committed data. |
| `words/` | The word lists and `prepare.py`, which rebuilds them. See [`words/README.md`](words/README.md). |
| `data/train.boards.jsonl` | 20,000 training boards. |
| `data/valid.boards.jsonl` | 1,000 boards for local validation. |
| `data/hidden.boards.jsonl` | 300 boards for the hidden test. |
| `data/manifest.json` | The seeds, the counts, the sha256 of every data file and word list, and the solver's statistics. |
| `data/referee.*.jsonl`, `data/wordcheck.*.jsonl` | The referee's and the word check's rows: train, valid and hidden. See [Rows](#rows). |
| `data/team_manifest.json` | The seeds, the counts by kind, the mark patterns and the sha256 of every team data file and its inputs. |
| `NOTICE.md` | Credits for the word lists. |

`runs/`, where the pilot, `train_local.py` and `team.py` write, is git-ignored.

### Board rows

Each line of a boards file is one board:

```json
{"id": "t00001", "history": [["lunar", "10000"], ["olive", "12002"]], "move": "slope", "answer": "globe", "source": "common", "depth": 2, "fit_valid": 8, "fit_pool": 4}
```

This is the example board as a row would hold it; it is not a row of the files. 8 words of
`valid.txt` fit it (bloke, close, cloze, elope, globe, gloze, slope, zlote), 4 of them in `pool.txt`,
and our solver plays slope.

- `history`: every guess on the board with its marks as digits, oldest first.
- `move`: our solver's move for the board. It is always valid.
- `answer`: the secret word.
- `source`: the policy that played the guesses on the board.
- `depth`: the number of guesses on the board.
- `fit_valid` and `fit_pool`: how many words of `words/valid.txt` and of `words/pool.txt` fit the board.

## The word lists

| List | Words | Use |
|---|---|---|
| `valid.txt` | 8,636 | Every five-letter a-z word of ENABLE. The grader's "real English word" list. Nothing is removed from it. |
| `pool.txt` | 2,023 | Common five-letter words from 12dicts' `3esl` list: the secret words, and the only words our solver guesses. |
| `answers_a.txt` | 1,399 | Secret words for the training boards. |
| `answers_v.txt` | 185 | Secret words for the validation boards. |
| `answers_b.txt` | 439 | Secret words for the hidden boards. |
| `hold.sha256` | 119 | Digests of words kept out of the pool and out of every guess our code plays: slurs, obscenities and words unfit for a video. They stay in `valid.txt`, so a model that plays one has still played a real word. |

The three answer lists split `pool.txt` by a fixed hash of each word, so no secret word is in two of
them. Both sources are in the public domain: ENABLE, compiled by Alan Beale and maintained by
M\Cooper, and 12dicts by Alan Beale. [`words/README.md`](words/README.md) gives every rule, source,
licence quote and sha256, and [`NOTICE.md`](NOTICE.md) gives the credits. No other word list is used.

## How the boards were made

One game gives one board. `make_rows.py` picks a secret word and a policy, plays until the word is
found, then cuts the game at a random depth. The board is the guesses before the cut, with their
marks. Its `move` is our solver's move for that board.

The three policies (`source`):

- `solver`: our solver plays. Its first guess is one of its 20 best first guesses, drawn at random.
- `common`: every guess is a random word of `pool.txt` that fits the board so far.
- `wide`: every guess is a random word of `valid.txt` that fits the board so far, never a held word.
  These games use rare words too.

The files are built in this order: hidden, then valid, then train. A board already used is skipped,
so no board is in two files. The one exception is the empty board, which starts every game: it is
once in valid and once in train, and never in hidden.

| File | Secret words | Boards | Sources | Depths |
|---|---|---|---|---|
| hidden | `answers_b.txt`, a different one per board | 300 | 100 solver, 100 common, 100 wide | 1 to 5 guesses |
| valid | `answers_v.txt` | 1,000 | 363 solver, 336 common, 301 wide | 0 to 7 guesses |
| train | `answers_a.txt` | 20,000 | 5,684 solver, 6,994 common, 7,322 wide | 0 to 9 guesses |

Train and valid draw each game's policy 40% solver, 30% common, 30% wide. The solver plays the same
way more often, so more of its boards are skipped as repeats, and its share of the kept boards is
lower. The cut always comes before the guess that found the word, so no board shows its secret word.
Hidden boards always have at least one guess.

Boards by depth (number of guesses):

| File | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| hidden | 0 | 115 | 100 | 62 | 16 | 7 | 0 | 0 | 0 | 0 |
| valid | 1 | 372 | 330 | 203 | 72 | 17 | 4 | 1 | 0 | 0 |
| train | 1 | 5,850 | 7,409 | 4,494 | 1,643 | 460 | 108 | 28 | 5 | 2 |

Boards by how many words of `valid.txt` fit them (`fit_valid`). A board where one word fits leaves
the model one valid move; a board where hundreds fit is easy to get right:

| File | 1 | 2-5 | 6-20 | 21-100 | over 100 |
|---|---|---|---|---|---|
| hidden | 41 | 55 | 58 | 56 | 90 |
| valid | 139 | 212 | 198 | 174 | 277 |
| train | 3,026 | 5,158 | 3,868 | 3,495 | 4,453 |

18 train boards share their first two guesses, with the same marks, with a hidden board.
`data/manifest.json` holds all these counts and the sha256 of every file.

### Our solver

The solver guesses only words of `pool.txt` that fit the board. With one or two such words left it
plays the first in alphabetical order. Otherwise it plays the word that splits the words left into
the most groups by the marks they would give; ties go to the smaller sum of squared group sizes, then
to alphabetical order. Its first guess is always trace.

Playing every word of `pool.txt` as the secret word (`python -I fiveletter/solver.py --stats`), it
finds the word in 3.48 guesses on average and never needs more than 8:

| Guesses | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Games | 1 | 147 | 950 | 761 | 133 | 26 | 4 | 1 |

## Rebuilding and testing

Run from the repo root, in this order. Each step reads what the one before wrote.

```sh
python -I fiveletter/words/prepare.py     # the word lists (downloads about 3.7 MB once, into words/.cache/)
python -I fiveletter/build_grader.py      # grader.py
python -I fiveletter/make_rows.py         # data/*.boards.jsonl and data/manifest.json (about 2 minutes)
python -I fiveletter/team_rows.py         # data/referee.*.jsonl, data/wordcheck.*.jsonl, data/team_manifest.json (about 40 seconds)
```

The seeds are fixed in the code, so a rebuild gives the same bytes. To check that the committed files
match a rebuild without writing anything:

```sh
python -I fiveletter/words/prepare.py --check
python -I fiveletter/build_grader.py --check
python -I fiveletter/make_rows.py --check
python -I fiveletter/team_rows.py --check
```

Run the tests (about 30 seconds):

```sh
python -I -m unittest discover -s fiveletter -p "test_*.py"
```

## Scoring a predictions file

`predictions.jsonl` has one `{"id", "output"}` per line, where `output` is the model's raw move for
the board with that id.

```sh
python -I fiveletter/score.py fiveletter/data/hidden.boards.jsonl predictions.jsonl --format pairs
python -I fiveletter/score.py fiveletter/data/hidden.boards.jsonl predictions.jsonl --format rows --wrong 20
```

`--format` must be the format the model read. `--wrong N` adds up to N failing rows with their reasons.

To make upload rows for a model, in one format:

```sh
python -I fiveletter/export.py fiveletter/data/train.boards.jsonl --format pairs --out train-pairs.jsonl
python -I fiveletter/export.py --instructions --format pairs --out rules-pairs.txt
```

The rows hold the board only. Give the model the rules text for the same format as its system prompt
or task description, so every model reads the same rules. In Windows PowerShell 5, `>` rewrites the
output as UTF-16, so use `--out` there.

## The local pilot

`pilot_local.py` fine-tunes Qwen/Qwen3.5-0.8B with LoRA on the first N training boards (after a
shuffle with a fixed seed), then scores it on the validation boards with `score.py`. The system
message is the rules text and the user message is the board, the same text `export.py` writes.
Decoding is greedy and held to five lowercase letters, so every move has the right shape and the
score measures only whether it is a real word that fits. It uses the tokenizer, chat template and LoRA
settings of the public adapter
[halfspacelabs/facet-massive-qwen3.5-0.8b](https://huggingface.co/halfspacelabs/facet-massive-qwen3.5-0.8b).

Run it with the Python that has `torch`, `transformers` and `peft`, and without `-I`:

```sh
python fiveletter/pilot_local.py --format pairs --no-train --eval-rows 100   # the untrained base
python fiveletter/pilot_local.py --format pairs --rows 2000                  # train on 2,000 boards, 2 epochs
python fiveletter/pilot_local.py --format rows --rows 5000 --save-adapter
```

It writes `predictions.jsonl`, `score.json` and `log.txt` to `fiveletter/runs/<format>-<rows>/`. In a
short smoke test with the defaults, training and scoring each peaked at about 2.4 GB of GPU memory on
a 4 GB laptop card.
`--eval-file hidden` scores the hidden boards, into a folder ending in `-hidden`.

## A team of Models

So far one Model plays alone: board in, one word out. Here the same use case is split across three
small Models, each with one narrow job:

| Model | Reads | Writes |
|---|---|---|
| player | the board | one five-letter word (asked again, it proposes other candidates) |
| referee | one guess and one candidate word | the five marks the guess would get if the candidate were the secret word |
| word check | five letters | `yes` or `no`: is this a real English word |

The player proposes candidates. For each one, the **word check** says whether it is a real word, and
the **referee** gives, once per guess on the board, the marks that guess would get if the candidate
were the secret word. The loop compares the referee's marks with the board's (a plain string
comparison) and plays the first candidate that passes. The Models do the checking: the loop never
computes a mark or looks a word up.

Why split it: a small model reads a word as one or two tokens and never sees its letters. A checker
gets the candidate spelled out in its input, one letter per token.

**No results are measured yet.** The rows, the training script and the loop are built and tested on
the CPU with fake Models; no referee, word check or team has been trained or run on a GPU.

### Inputs and rules text

| Model | Input (`spaced`) | Input (`hyphen`) | Input (`plain`) | Output |
|---|---|---|---|---|
| referee | `guess c r a n e word g l o b e` | `guess c-r-a-n-e word g-l-o-b-e` | `guess crane word globe` | `00002`, the marks of the guess if the word were the secret |
| word check | `w o r d s` | `w-o-r-d-s` | `words` | `yes` or `no`: is it in `words/valid.txt` |

`plain` writes ordinary words, with no letter-by-letter spelling. It is there to compare: a model
knows a real word as a whole, which may help the word check, while the referee needs the letters.

Each model gets its rules text, `game.TEAM_INSTRUCTIONS[task][format]`
(`python -I fiveletter/export.py --instructions --task referee --format spaced`).

With the Qwen3.5 tokenizer, `spaced` gives one token per letter, and every letter has the same token
wherever it stands. `hyphen` also gives one token per letter, but the first letter of each word is a
different token from the other four. The five marks always come out as five one-digit tokens;
`yes` and `no` are one token each. In the word check, the first letter opens the message, so it is a
bare letter token rather than the spaced one.

### Rows

`team_rows.py` writes the rows, format-neutral like the boards:

    {"id": "rt00003", "guess": "sleet", "word": "inept", "marks": "00202", "kind": "game"}
    {"id": "wt00005", "letters": "stome", "answer": "no", "kind": "one_change"}

| File | Rows | | File | Rows |
|---|---|---|---|---|
| `referee.train.jsonl` | 20,000 | | `wordcheck.train.jsonl` | 12,000 |
| `referee.valid.jsonl` | 1,000 | | `wordcheck.valid.jsonl` | 1,000 |
| `referee.hidden.jsonl` | 500 | | `wordcheck.hidden.jsonl` | 500 |

The split goes by the candidate (the referee's word, the word check's letters), with the rule the
answer lists use: `int(sha256("fiveletter-split-v1:" + candidate)) % 10`, 0 or 1 hidden, 2 valid,
3 to 9 train. No candidate in the validation or hidden rows is ever a candidate in training. The
guess is not restricted. No (guess, word) pair is in two rows.

Referee rows, in every file:

- `game` (50%): a guess from a board of the same split, and a word the player might propose there:
  the board's move, its secret word, another word that fits, or a near miss, a word that breaks one
  guess of the board in at most two spots (that guess is the one asked). A near miss is sometimes
  that guess itself, played again.
- `random` (25%): two words of `valid.txt` drawn at random. An all-zero pair is kept half the time.
- `repeat` (15%): one word has a letter twice and the other word has it too, where the marking rule
  is hardest.
- `nonword` (10%): the word is a one-letter change of a word that fits a board, not in `valid.txt`.

All-zero marks are 7% to 10% of each file. The training rows show 224 of the 238 mark patterns two
strings can give.

Word-check rows are half `yes` and half `no`. `yes` is a word of `valid.txt`: in train and hidden,
half of the yes rows are common words of `pool.txt` (in train each is used two or three times); in
valid, only 185 pool words fall in the split, so they are 37%. `no` is a word with one letter changed
(70%), two letters changed (15%), or its letters shuffled (15%). A change swaps a vowel for a vowel
or a consonant for a consonant. Every `no` string has a vowel, and its letter pairs and triples occur
in the same spots in real words, so it looks like a word a model might propose. No row holds a held
word, and no `no` string is one letter away from one. No made-up string (a `no` string or a referee
`nonword`) holds a slur, an obscenity or a crude term as a run of three to five letters; the runs
are kept in `team_rows.py` as sha256 digests, like `words/hold.sha256`, so the code never spells
them out.

A word check trained on some words and tested on others measures how well the base model knows
English spelling, not a memorised list. `valid.txt` has 8,636 words, many of them rare, and ENABLE
lacks some dialect forms, so a few `no` strings may look real to a reader.

`data/team_manifest.json` holds the seeds, the counts by kind, the mark patterns and the sha256 of
every file.

```sh
python -I fiveletter/team_rows.py            # write the files (about 40 seconds)
python -I fiveletter/team_rows.py --check    # fail if a committed file differs from a rebuild
python -I fiveletter/export.py fiveletter/data/referee.train.jsonl --task referee --format spaced --out referee-spaced.jsonl
python -I fiveletter/export.py fiveletter/data/wordcheck.train.jsonl --task wordcheck --format spaced --out wordcheck-spaced.jsonl
```

### Training each Model locally

`train_local.py` is the local pilot made generic: the same base, tokenizer, LoRA settings and
training loop, for any of the three tasks. The system message is the task's rules text, the user
message is the row's input and the assistant message its output; loss is on the output only.
Decoding is greedy and held to the task's output shape, the way a server with schema-constrained
output does it: `^[a-z]{5}$` for the player, `^[012]{5}$` for the referee, exactly `yes` or `no` for
the word check. Each shape is a small automaton over characters, and one table per task, built once
from the vocabulary, lists the tokens allowed next in each state.

Like the pilot, run it with the Python that has `torch`, `transformers` and `peft`, and without `-I`:

```sh
python fiveletter/train_local.py --task referee --format spaced --no-train --eval-rows 100   # the untrained base
python fiveletter/train_local.py --task referee --format spaced --rows 8000
python fiveletter/train_local.py --task wordcheck --format spaced --rows 6000
python fiveletter/train_local.py --task player --format pairs --rows 2000
```

It writes `predictions.jsonl`, `score.json`, `log.txt` and the trained LoRA in `adapter/` to
`fiveletter/runs/<task>-<format>-<rows>/` (`--no-save-adapter` skips the adapter). The player is
scored by `score.py`. The referee's `score.json` has the share of rows exactly right with its 95%
Wilson interval, the accuracy per spot and over all marks, a table of each true mark against the mark
written, how many spots the wrong answers miss, and the share right by kind and by the number of
non-zero marks. The word check's has its accuracy, the table of true answer against answer given,
and by kind how many rows were answered yes and no.

### The loop

`team.py` plays one move per board and scores the moves with `score.py`. For each board it asks the
player for up to `--k` different candidates. The first is greedy; the others are sampled at
`--temperature` with seeds 1, 2, and so on, repeats dropped, at most `--tries` calls per candidate
wanted. For each candidate in order: the word check (when in the team) must say `yes`; then the
referee is asked once per guess on the board, and the loop stops the candidate at the first answer
that differs from the board's marks. The first candidate that passes is the move. If none passes,
the move is the player's first candidate, and the fallback is recorded. The checkers' answers are
kept by input, so the same question is not sent twice (`--no-cache` turns that off).

`--team player`, `player+referee` or `player+referee+wordcheck` switches Models off and on, so each
one's share of the result can be measured. Backends:

- `--backend local`: the base on this machine with one saved adapter per Model, switched per call.
- `--backend endpoint`: an OpenAI-compatible chat-completions endpoint, one model name per Model. It
  sends one user message (the input) with `model`, `max_tokens`, `temperature`, and a `seed` when
  sampling; one answer per call. The API key is read from the environment variable `--api-key-env`.
  A call answered 429 or 503 is tried again after its `Retry-After` time; a call that gets no answer
  (a timeout, a dropped connection) is tried again after 1, 2, 4, ... seconds.
- `--backend fake`: answers from the real rules with set error rates, for tests.

```sh
python fiveletter/team.py --backend local --boards valid --limit 200 --k 8 \
    --player-adapter fiveletter/runs/player-pairs-2000/adapter \
    --referee-adapter fiveletter/runs/referee-spaced-8000/adapter \
    --wordcheck-adapter fiveletter/runs/wordcheck-spaced-6000/adapter
python -I fiveletter/team.py --backend endpoint --base-url https://api.example.com/v1 \
    --player-model five-player --referee-model five-referee --wordcheck-model five-wordcheck
```

It writes to `--out` (default `fiveletter/runs/team-<team>-<backend>-<boards>/`):

- `predictions.jsonl`, one `{"id", "output"}` per board;
- `moves.jsonl`, per board the candidates, each one's checks and the move;
- `trace.jsonl`, one line per Model call in order (board, candidate, task, input, output, seconds,
  tokens when known), so a move can be replayed call by call and its cost worked out from the tokens;
- `summary.json`: the share of valid moves with its Wilson interval, how often the first candidate
  was already valid, how often the loop changed the move or fell back, calls and tokens per move by
  Model, and why each failed move failed: no valid candidate was proposed, the referee passed a word
  that breaks a mark, the word check passed a non-word, or the checks rejected every valid candidate.

`predictions.jsonl` and `moves.jsonl` get one line per board as it is played, so a run that stops
early keeps the boards it finished; `summary.json` is written only when every board is played.

### What accuracy each Model needs: a simulation

`--simulate` plays the 1,000 validation boards with fake Models. The fake player's candidate is, with
chance `--player-valid`, a random word that fits the board; otherwise a real word that fits every
guess but one (80%) or a non-word one letter from a word that fits (20%). The fake referee is right
with chance `--referee-acc`, else one mark is off; the fake word check is right with chance
`--wordcheck-acc`. These are fake Models, not measurements.

```sh
python -I fiveletter/team.py --simulate --player-valid 0.3 --referee-acc 0.98 --wordcheck-acc 0.95 --k 8
python -I fiveletter/team.py --simulate --grid
```

Share of valid moves, k = 8 (one seed):

| Player valid | Player alone | Referee 0.9 | 0.95 | 0.98 | 0.995 |
|---|---|---|---|---|---|
| 0.1 | 0.090 | 0.429 | 0.460 | 0.476 | 0.485 |
| 0.3 | 0.298 | 0.776 | 0.805 | 0.815 | 0.824 |
| 0.5 | 0.497 | 0.884 | 0.898 | 0.910 | 0.920 |
| 0.7 | 0.700 | 0.941 | 0.946 | 0.949 | 0.953 |

With the word check at 0.95 as well:

| Player valid | Player alone | Referee 0.9 | 0.95 | 0.98 | 0.995 |
|---|---|---|---|---|---|
| 0.1 | 0.090 | 0.508 | 0.550 | 0.572 | 0.582 |
| 0.3 | 0.298 | 0.877 | 0.910 | 0.925 | 0.934 |
| 0.5 | 0.497 | 0.952 | 0.971 | 0.982 | 0.989 |
| 0.7 | 0.700 | 0.982 | 0.989 | 0.991 | 0.995 |

In this simulation the player's candidates are drawn independently. A real player's mistakes are
likely to repeat across its candidates on a hard board, so a real team would gain less.

Not affiliated with or endorsed by the compilers of ENABLE or 12dicts, Peter Norvig, Alibaba's Qwen
team or Anthropic.
