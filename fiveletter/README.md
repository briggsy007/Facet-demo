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
| `export.py` | Turns a boards file into upload rows `{"id", "input", "output"}` in one format, or prints the rules text with `--instructions`. |
| `score.py` | Scores a predictions file with `grader.py`. |
| `pilot_local.py` | Fine-tunes a small open model on the training boards on your own GPU and scores it. Needs `torch`, `transformers` and `peft`. |
| `test_*.py` | Unit tests (`unittest`) for each script and for the committed data. |
| `words/` | The word lists and `prepare.py`, which rebuilds them. See [`words/README.md`](words/README.md). |
| `data/train.boards.jsonl` | 20,000 training boards. |
| `data/valid.boards.jsonl` | 1,000 boards for local validation. |
| `data/hidden.boards.jsonl` | 300 boards for the hidden test. |
| `data/manifest.json` | The seeds, the counts, the sha256 of every data file and word list, and the solver's statistics. |
| `NOTICE.md` | Credits for the word lists. |

`runs/`, where the pilot writes, is git-ignored.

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
```

The seeds are fixed in the code, so a rebuild gives the same bytes. To check that the committed files
match a rebuild without writing anything:

```sh
python -I fiveletter/words/prepare.py --check
python -I fiveletter/build_grader.py --check
python -I fiveletter/make_rows.py --check
```

Run the tests (about 15 seconds):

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

Not affiliated with or endorsed by the compilers of ENABLE or 12dicts, Peter Norvig, Alibaba's Qwen
team or Anthropic.
