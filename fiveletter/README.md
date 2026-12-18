# Five-letter word game: whole games, boards, grader and scorer

Our own five-letter word-guessing game, built to test small language models. It follows the
standard five-letter game rules: the player has six guesses to find a secret word, every guess must
be a real word, and each guess gets five marks. A model, or a team of small models, reads the board
(every guess so far, each with its marks) and names the next word. The headline measure is **games
won within six guesses**, with the count of guesses, over whole games played from the empty board.

An earlier measure is kept beside it: the share of valid moves on single boards, where every move
must fit every mark so far. It is how single boards are scored and how the earlier work here was
measured. See [Two measures](#two-measures).

Everything here is rebuilt from public-domain word lists by the scripts in this folder. The
scripts use only the Python standard library, except the local training code.

## The game

The game follows the standard rules:

1. The secret is a common five-letter word, one of `words/pool.txt`.
2. The player has six guesses.
3. A guess must be a word of the game's list, `words/valid.txt`. The game itself refuses any other
   string, and a refused string does not use up a guess.
4. A guess does not have to fit the marks of the earlier guesses. Fitting them is good play, not a
   rule.
5. Each accepted guess gets its five marks. The player wins when a guess is the secret, within six
   guesses.

Each guess gets one mark per letter:

| Mark | `pairs` and `split` | `rows` | Meaning |
|---|---|---|---|
| 2 | `2` | `+` | The letter is in that spot. |
| 1 | `1` | `*` | The letter is in the word, in another spot. |
| 0 | `0` | `.` | The letter is not in the word, or the word has no more copies of it than the copies marked 2 or 1. |

The marks are given in two passes. First, every letter in the right spot gets 2 and uses up that
copy of the secret word's letter. Then, left to right, a letter gets 1 if an unused copy of it is
left in the secret word (and uses it up), else 0.

A word **fits** the board when it would get the marks shown for every guess on it. Under the
standard rules a word that does not fit may still be played; it simply cannot be the secret. In the
single-board measure below, fitting is the rule.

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

## The playable page

`play/index.html` is the game as one page a person can play. Open the file in a browser; it needs
no server and no network. It follows the standard rules: a secret drawn from `pool.txt`, six
guesses, a word not in `valid.txt` refused without using a guess, and any listed word played,
fitting or not. The secret is shown at the end, won or lost, or when you give up.

The log lists the guesses one under another, with each letter's mark as a digit under it. There
are two options, both off by default. "Tell me when a guess does not fit the marks so far" adds a
note naming the first mark a guess breaks; the guess is still played. "Show how many words still
fit" counts the words that fit the board and lists the letters ruled out. A panel shows the same
board as a Model reads it, in `pairs`.

`build_play.py` writes the page from the word lists, with the rules ported to JavaScript.
`test_play.py` checks the port against `game.py` with Node (the marks, the fit check, the reason a
word breaks a board and the standard-rules step), then plays 300 whole games through the page's own
handlers and checks every message, mark and ending. Without Node, those tests are skipped and say
so.

```sh
python -I fiveletter/build_play.py           # write play/index.html
python -I fiveletter/build_play.py --check   # fail if the committed page differs from a rebuild
```

## Two measures

| Measure | Played on | Rule for a move | Script |
|---|---|---|---|
| Games won within six guesses | whole games from the empty board, one secret each | any word of `valid.txt`; the game refuses the rest | `games.py`; see [Whole games](#whole-games-under-the-standard-rules) |
| Share of valid moves | single boards from `data/*.boards.jsonl`, one move each | the word must be in `valid.txt` and fit every mark | `score.py`, `team.py`; see below |

The single-board measure came first. Its code, data, formats and tests are unchanged, and every
section from here to [Spelled answers](#spelled-answers-one-letter-per-token) uses it. It asks a
narrower question, whether a model reads every mark right on one board, so it is still how single
boards and the earlier Models are scored.

## What a valid move is (the single-board measure)

In the single-board measure, every move must fit every mark so far, and there is no limit on
guesses. A move is **valid** when all of these hold:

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
| `export.py` | Turns a boards, referee, word-check, Reader or Proposer file (`--task board`, `referee`, `wordcheck`, `reader` or `proposer`) into upload rows `{"id", "input", "output"}` in one format, or prints the rules text with `--instructions`. |
| `score.py` | Scores a predictions file with `grader.py`. |
| `pilot_local.py` | Fine-tunes a small open model on the training boards on your own GPU and scores it. Needs `torch`, `transformers` and `peft`. |
| `team_rows.py` | Writes the referee and word-check rows and `data/team_manifest.json`. See [A team of Models](#a-team-of-models). |
| `split_rows.py` | Writes the Reader and Proposer rows and `data/split_manifest.json`. See [Splitting the player](#splitting-the-player-a-reader-and-a-proposer). |
| `train_local.py` | Trains one Model (player, referee, word check, Reader or Proposer) on your own GPU and scores it. Needs `torch`, `transformers` and `peft`. |
| `team.py` | The team's loop for single boards: a player proposes, a referee and a word check check; or, in the split teams, a Reader writes notes, a Proposer lists words and the referee and word check pick the move. Runs on local adapters, an OpenAI-compatible endpoint, or fake Models. |
| `games.py` | Whole games under the standard rules: the game object, a team's loop over six guesses, the scoring afterwards and the code yardstick. See [Whole games](#whole-games-under-the-standard-rules). |
| `play_rows.py` | Writes the rows for whole games (Proposer game rows, the two drills, Reader game rows) and `data/play_manifest.json`, and builds the named mixes. See [Rows for whole games](#rows-for-whole-games). |
| `build_play.py` | Writes `play/index.html` from the word lists. |
| `play/index.html` | The game as one page a person can play, by the standard rules. See [The playable page](#the-playable-page). |
| `test_*.py` | Unit tests (`unittest`) for each script and for the committed data. |
| `words/` | The word lists and `prepare.py`, which rebuilds them. See [`words/README.md`](words/README.md). |
| `data/train.boards.jsonl` | 20,000 training boards. |
| `data/valid.boards.jsonl` | 1,000 boards for local validation. |
| `data/hidden.boards.jsonl` | 300 boards for the hidden test. |
| `data/manifest.json` | The seeds, the counts, the sha256 of every data file and word list, and the solver's statistics. |
| `data/referee.*.jsonl`, `data/wordcheck.*.jsonl` | The referee's and the word check's rows: train, valid and hidden. See [Rows](#rows). |
| `data/team_manifest.json` | The seeds, the counts by kind, the mark patterns and the sha256 of every team data file and its inputs. |
| `data/reader.*.jsonl`, `data/proposer.*.jsonl` | The Reader's and the Proposer's rows: train, valid and hidden. See [The split rows](#the-split-rows). |
| `data/split_manifest.json` | The seeds, the counts by kind, depth and fit, how often each pool word is a target, and the sha256 of every split data file and its inputs. |
| `data/proposer.games.jsonl` | 12,000 Proposer rows from whole games under the standard rules. See [Rows for whole games](#rows-for-whole-games). |
| `data/proposer.drill-strict.jsonl`, `data/proposer.drill-full.jsonl` | Drill rows: boards that only one common word fits, for the training secrets (strict) or for every common word (full). |
| `data/reader.games.jsonl` | 4,000 Reader rows from whole-game boards, most of them with a guess that did not fit. |
| `data/play_manifest.json` | The seeds, settings and counts of the whole-game rows and mixes, and the sha256 of every file and input. |
| `NOTICE.md` | Credits for the word lists. |

`runs/`, where the pilot, `train_local.py`, `team.py` and `games.py` write, is git-ignored.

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
| `valid.txt` | 8,636 | Every five-letter a-z word of ENABLE. The game's list of accepted guesses and the grader's "real English word" list. Nothing is removed from it. |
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

So under the standard rules it would lose the 5 games that need 7 or 8 guesses.

## Rebuilding and testing

Run from the repo root, in this order. Each step reads what the one before wrote.

```sh
python -I fiveletter/words/prepare.py     # the word lists (downloads about 3.7 MB once, into words/.cache/)
python -I fiveletter/build_grader.py      # grader.py
python -I fiveletter/make_rows.py         # data/*.boards.jsonl and data/manifest.json (about 2 minutes)
python -I fiveletter/team_rows.py         # data/referee.*.jsonl, data/wordcheck.*.jsonl, data/team_manifest.json (about 40 seconds)
python -I fiveletter/split_rows.py        # data/reader.*.jsonl, data/proposer.*.jsonl, data/split_manifest.json (about 3 minutes)
python -I fiveletter/play_rows.py         # data/proposer.games.jsonl, the two drill files, data/reader.games.jsonl, data/play_manifest.json (about 9 minutes)
python -I fiveletter/build_play.py        # play/index.html
```

The seeds are fixed in the code, so a rebuild gives the same bytes. To check that the committed files
match a rebuild without writing anything:

```sh
python -I fiveletter/words/prepare.py --check
python -I fiveletter/build_grader.py --check
python -I fiveletter/make_rows.py --check
python -I fiveletter/team_rows.py --check
python -I fiveletter/split_rows.py --check   # about 3 minutes
python -I fiveletter/play_rows.py --check    # about 3 to 9 minutes
python -I fiveletter/build_play.py --check
```

Run the tests (about 8 to 10 minutes; `test_play.py` needs Node for its JavaScript checks):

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
For a model that wrote its moves spelled (`g l o b e`, see "Spelled answers" below), add `-spelled`
to the format, as in `--format pairs-spelled`.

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
small Models, each with one narrow task:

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

**This README reports no measured result for this single-board team.** The rows, the training
script and the loop are built and tested on the CPU with fake Models. A referee was later trained and
played whole games in the split teams below; their games won are under [Recovery rows](#recovery-rows).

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

A run survives a crash or a restart. Every `--checkpoint-minutes` (default 15; `0` saves none), at
the end of an optimizer step, and once more after the last step, it writes `checkpoint.pt` in the run
folder: the LoRA weights, the optimizer and scheduler, the counters, the shuffle's and torch's random
state and the training seconds so far, all copied to the CPU, written to a temporary name and then
renamed over the last one. Run the same command again and it goes on from there: `log.txt` is added
to and says which step it resumed from, `score.json`'s `run` says how many times it was resumed
(`resumed`; a resume saves the checkpoint again at once, so one that stops before its next save still
counts), and `train_seconds` adds up the sessions (the minutes lost since the last checkpoint are not
counted). A checkpoint after the last step means a restart while scoring does not train again.
The checkpoint is resumed only when it is for the same run (task, format, mix, rows, epochs, batch,
lr, activation checkpointing, base revision, a hash of the tokenised rows, and the recipe
`train_local.py` sets: its seed, effective batch, warmup share and the LoRA's r, alpha, dropout and
targets); one for another run, or one that cannot be read, is reported in the log and training starts
from the beginning. A change to the training code itself is not part of that check: after one, start
a stopped run again with `--no-resume`. `score.json` is written to a temporary name and renamed into
place, so it is never there half written.
`--no-resume` always starts from the beginning. A save that fails is a warning in the log, and
training goes on. Saving draws no random numbers and changes nothing, so a run that is never stopped
trains exactly as it did before there were checkpoints. `checkpoint.pt` is removed once `score.json`
is written.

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

## Splitting the player: a Reader and a Proposer

The player has to do two things in one call: read every mark on the board, and know a common word
that fits all of them. The split teams give each of those jobs its own Model and keep the two
checkers:

| Model | Reads | Writes |
|---|---|---|
| Reader | the board | short notes that hold everything the board says |
| Proposer | the notes and the words already rejected | up to 8 common words that fit the notes, or one word |
| referee | one guess and one word | the five marks, as before: the final check of each word against the original board |
| word check | five letters | `yes` or `no`, as before: it only orders the words that passed the referee |

**Measured since, in whole games.** Readers and Proposers have been trained on the laptop and on
Facet, and split teams (Reader, Proposer, referee) have played whole games on the 185 validation
secrets. The laptop runs under [Recovery rows](#recovery-rows) won 148 to 178, and the three Models
served by Facet won 171, 170 and 173 with the loop. That section also gives the Readers' notes on 800
validation boards: right on 767 for the second Facet Reader, 712 for the first and 770 for the
laptop Reader. This README reports no single-board result for a split team.

### The Reader: board in, notes out

The Reader reads the board in `pairs` (or `split`) and writes the notes. For the example board:

```
l1u0n0a0r0 o1l2i0v0e2
```

it writes:

```
lunar olive | _ l _ _ e | has o | spot 1 not l o | out u n a r i v
```

The notes are parts joined by ` | `, in this order:

- the guesses, oldest first;
- the five spots: the letter marked 2 there, or `_`;
- `has`, then each letter the word needs that is not in a spot yet, once per copy (`has -` for none);
- `spot N not`, then the letters of the word that cannot be in open spot N (only spots that have some);
- `only N x`, for each letter marked 0 beside copies of it marked 2 or 1: the word has exactly N
  copies of x;
- `out`, then the letters not in the word (`out -` for none).

Inside a part, letters go in the order they first appear on the board. An empty board gives
`_ _ _ _ _ | has - | out -`. A word fits the notes exactly when it fits the board: the notes lose
nothing. `game.notes(history)` writes them, and the tests check, on every board in `data/`, that
the words of `valid.txt` that fit the notes are the words that fit the board.

The notes come in four forms. `notes` is the one above; `notes-bare` leaves out the guesses at the
front. `regex` writes the same facts as one pattern per spot, letters in a to z order:

```
lunar olive | ^[^ailnoruv]l[^ainruv][^ainruv]e$ has o
```

and `regex-bare` leaves out the guesses. The Reader's format names the board format and the form:
`pairs-notes` (the default), `pairs-regex-bare`, `split-notes` and so on, 8 in all
(`game.READER_FORMATS`).

### The Proposer: notes in, words out

The Proposer reads the notes and the words already rejected:

```
lunar olive | _ l _ _ e | has o | spot 1 not l o | out u n a r i v | tried -
```

and lists common words that fit, one space between them:

```
globe slope close elope
```

When the words it listed were all rejected, it is asked again with them after `tried`. It can also
be asked to repair one rejected word: `fix` gives that word whole and spelled out, and the Proposer
keeps its letters that the notes still need, in the spots where the word has them:

```
lunar olive | _ l _ _ e | has o | spot 1 not l o | out u n a r i v | fix whole w h o l e | tried alone whole
```

A tried word is never a right answer. The Proposer's format names the notes form it reads and what
it writes, 16 formats in all (`game.PROPOSER_FORMATS`):

| Target | Writes |
|---|---|
| `list-random` | up to 8 words that fit, in a random order |
| `list-az` | the first 8 words that fit, in a to z order |
| `one-random` | one word that fits, drawn at random |
| `one-solver` | our solver's move (on a repair row, the solver's choice among the words that keep the fix letters) |

So `notes-list-random` (the default) reads `notes` and writes a random list, and
`regex-bare-one-solver` reads `regex-bare` and writes one word. The words are always words of
`pool.txt`, never held words.

Each new format has its own rules text, `game.READER_INSTRUCTIONS[format]` or
`game.PROPOSER_INSTRUCTIONS[format]`, which explains the parts and shows the example board:

```sh
python -I fiveletter/export.py --instructions --task reader --format pairs-notes --out rules-reader.txt
python -I fiveletter/export.py --instructions --task proposer --format notes-list-random --out rules-proposer.txt
```

### The split loop

`--team reader+proposer+referee` or `reader+proposer+referee+wordcheck`. For each board:

1. The Reader writes the notes, once (greedy).
2. The Proposer is asked once, greedily, with `tried -`.
3. Its words are checked in order. The referee is asked once per guess on the original board,
   newest guess first, and its answer is compared with the board's marks as text. A word stops at
   the first answer that differs.
4. Without the word check, the first word that passes is the move. With it, each passing word is
   put to the word check at once, and the first `yes` is the move; if it says `no` to every passing
   word of that answer, the first passing word is the move. The word check orders, and never vetoes.
5. If no word passed: one retry (`--retries 1`), with every rejected word after `tried`, sampled at
   `--temperature` with seed 1, 2, ...; then up to 4 repairs (`--repairs 4`), each with the next
   rejected word as `fix`, greedy by default (`--repair-temperature 0`). Each answer is checked as
   in steps 3 and 4.
6. At most `--max-proposer-calls 6` Proposer calls a board. If nothing passed, the move falls back
   to the first word of the first answer, and the fallback is recorded.

On the example board, say the Proposer first lists `whole probe alone`. The referee rejects whole
(olive against whole gives `11002`, the board shows `12002`), then probe and alone. The retry asks
with `tried whole probe alone` and gets `slope globe`; slope passes both guesses and is the move.

The fix word is whichever word was rejected next, real or not: the loop cannot tell a real word
from a made-up one without looking it up.

### The core rule

While a split team plays a move, code may join Model text with fixed separators, add the words
already rejected, spell a word with spaces, write a spelled word without its spaces, compare two
strings, split a list on spaces, drop repeats, count, and keep Model answers by input. It may not work out a mark or the notes, look a
word up in any list, filter or rank words by their letters, or edit a Model's answer. The Models do
all of that. The scoring afterwards uses the real rules.

`test_split_team.py` checks this: it records a fake run, then plays it again with every rule
function, `score.load_grader` and every word list made to fail, and it pins the exact set of names
the playing code uses, so a rule reached by another name fails the test too.

### Gold-notes test mode

`--gold-notes` breaks the core rule on purpose: code writes the notes in place of the Reader, so the
Proposer can be tested alone, on notes that are always right. Its `summary.json` says so in
`test_mode`, and the run folder ends in `-gold`. **A gold-notes result is not a team result.** The
Proposer's training and validation rows also hold gold notes, the notes code writes from the board.

### The split rows

`split_rows.py` writes the rows from the boards files. It makes no new boards, and every row keeps
the split of its board.

| File | Rows | What |
|---|---|---|
| `reader.train.jsonl` | 12,000 | every training board with 3 guesses or more (6,740), the empty board, and shallower boards drawn at random |
| `reader.valid.jsonl`, `reader.hidden.jsonl` | 1,000 and 300 | every validation and hidden board, in file order |
| `proposer.train.jsonl` | 20,000 | 8,000 `first`, 8,000 `tried` and 4,000 `repair` rows |
| `proposer.valid.jsonl`, `proposer.hidden.jsonl` | 1,000 and 300 | every validation and hidden board, `first`, in file order |

A Proposer row holds the board and the targets of every variant at once; `export.py` writes the
input and the output for one format:

    {"id": "pt00152", "board": "t16753", "kind": "tried", "history": [["trade", "10201"], ["least", "02202"]], "tried": ["react", "meats"], "tried_kinds": ["near", "near"], "fix": null, "fix_kind": null, "fix_adds": 0, "random": ["meant"], "az": ["meant"], "solver": "meant", "targets": 1, "depth": 2, "fit_valid": 2, "fit_pool": 1}

`random`, `az` and `solver` are the targets of the four variants (`one-random` takes the first word
of `random`), and `targets` is how many pool words were right answers. In `notes-list-random`,
`export.py` writes it as:

    {"id": "pt00152", "input": "trade least | _ e a _ t | has - | spot 1 not t | out r d l s | tried react meats", "output": "meant"}

The three kinds of Proposer row (training boards are drawn more often when few words fit them or
they have 3 guesses or more):

- `first`: nothing tried yet.
- `tried`: 1 to 16 words already rejected. A rejected word is a `near` word (a real word that fits
  every guess but one), a `keep` word (a real word that keeps every letter marked 2 and does not
  fit), a `nonword` (a one-letter change of a pool word that fits, not in `valid.txt`), or, when
  none of the kind drawn is left, a `random` real word that does not fit.
- `repair`: a word to fix, plus up to 15 other rejected words. The targets are the pool words that
  fit the board and keep the fix word's letters that the notes still need, in its spots. On a board
  with nothing in `has`, the fix word adds no letter and the targets are every pool word that fits.

No tried word fits the board. No target, tried word or fix word is a held word. The made-up
strings follow the rules of the team rows: not in `valid.txt`, never one letter from a held word,
shaped like a word, and free of the blocked letter runs: those of `team_rows.py`, and more kept in
`split_rows.py`, also as digests.

The empty board is in both `reader.train` and `reader.valid`, and its Proposer input is in both
`proposer.train` and `proposer.valid`, as the boards files allow. It is 1 of the 1,000 validation
rows, and every pool word fits it. The scores give it its own line (`by_depth` and
`recall_by_depth`, depth 0).

```sh
python -I fiveletter/split_rows.py            # write the files (about 3 minutes)
python -I fiveletter/split_rows.py --check    # fail if a committed file differs from a rebuild
python -I fiveletter/export.py fiveletter/data/reader.train.jsonl --task reader --format pairs-notes --out reader.jsonl
python -I fiveletter/export.py fiveletter/data/proposer.train.jsonl --task proposer --format notes-list-random --out proposer.jsonl
```

### Training the Reader and the Proposer

`train_local.py` takes `--task reader` and `--task proposer`, with the same base, LoRA settings and
training loop as the other tasks. The Reader trains 4 rows a pass by default, as its rows are
longer (`--batch`); the effective batch stays 16. Decoding is held to each output shape: the
Reader writes only the characters of `game.READER_CHARS`, never a space first, last or twice in a
row, at most 128 new tokens; the Proposer writes `^[a-z]{5}( [a-z]{5}){0,7}$` for a list and
`^[a-z]{5}$` for one word. These two shapes read each token's decoded text, so they can write
spaces.

```sh
python fiveletter/train_local.py --task reader --format pairs-notes --no-train --eval-rows 50   # the untrained base
python fiveletter/train_local.py --task reader --format pairs-notes --rows 2000
python fiveletter/train_local.py --task proposer --format notes-list-random --rows 2000
python fiveletter/train_local.py --task proposer --format notes-one-solver --rows 2000
```

Each run writes to `fiveletter/runs/<task>-<format>-<rows>/`, the adapter in `adapter/`.
Without `--rows`, the Reader trains on 10,000 rows and the Proposer on 11,000.

The Reader's `score.json` has the share of notes exactly right with its Wilson interval, and, by
the words of `valid.txt` each side lets through, how often the notes were too strict (they rule out
a word that fits the board), too loose (they let one through that does not), or unreadable; by
depth and by `fit_valid`. The Proposer's has recall (some listed word is a real word that fits the
board), overall and on tight boards (at most 5 words of `valid.txt` fit), by depth and by
`fit_valid`; whether the first word is valid; and, for the first word and all words, how often they
are real, pool words, made up, or obey the fixed letters, the needed letters and the banned spots.

### Running the split team

Run without `-I`, with the referee's and the word check's adapters from the team above:

```sh
# Gold-notes test mode: the Proposer alone, on notes code writes. Not a team result.
python fiveletter/team.py --backend local --team reader+proposer+referee+wordcheck --gold-notes \
    --boards valid --limit 300 --proposer-format notes-list-random \
    --proposer-adapter fiveletter/runs/proposer-notes-list-random-2000/adapter \
    --referee-adapter fiveletter/runs/referee-spaced-8000/adapter \
    --wordcheck-adapter fiveletter/runs/wordcheck-spaced-6000/adapter

# The whole split team.
python fiveletter/team.py --backend local --team reader+proposer+referee+wordcheck \
    --boards valid --limit 300 --reader-format pairs-notes --proposer-format notes-list-random \
    --reader-adapter fiveletter/runs/reader-pairs-notes-10000/adapter \
    --proposer-adapter fiveletter/runs/proposer-notes-list-random-2000/adapter \
    --referee-adapter fiveletter/runs/referee-spaced-8000/adapter \
    --wordcheck-adapter fiveletter/runs/wordcheck-spaced-6000/adapter

# Fake Models, no GPU.
python -I fiveletter/team.py --simulate --team reader+proposer+referee --limit 300
```

The Reader and the Proposer must use the same notes form (`pairs-notes` with `notes-...`,
`split-regex-bare` with `regex-bare-...`). `--backend endpoint` takes `--reader-model` and
`--proposer-model` as well. The run folder holds the same four files as the player's team. The
summary adds recall (some listed word was valid) within the call budget, how many words were
checked and how many Proposer calls were used per move, the Reader's notes against the gold notes,
and why each failed move failed: the notes were wrong, no valid word was proposed, the referee
rejected every valid word or passed a bad one, or the move was a non-word.

### When no word gets a yes

By default the word check only orders the words that passed the referee: if it said yes to none of
them, the loop plays the first one at once. With `--no-yes ask-again` the loop keeps those words as
a last resort, tells the Proposer they were tried, and asks it again while Proposer calls remain
(`--retries` sets how many times). It plays a word the word check refused only when the calls run
out. This README reports no result for `--no-yes ask-again`.

## Spelled answers: one letter per token

A model writes a plain word as one or two whole tokens: with the Qwen3.5 tokenizer, globe is `g`
and `lobe`. So it cannot see the letters it is writing. Knowing that spot 2 must be l does not help
it pick a token whose second letter is l. A spelled answer puts one space between the letters, so
each letter is its own token, one it wrote and can line up with the board or the notes:

| Answer | Plain | Spelled |
|---|---|---|
| one word | `globe` | `g l o b e` |
| a list | `globe slope close` | `g l o b e, s l o p e, c l o s e` |

A spelled format is a player or Proposer format with `-spelled` after its name: `pairs-spelled`,
`notes-list-random-spelled`, `notes-one-random-spelled` and so on (`game.PLAYER_SPELLED_FORMATS`,
`game.PROPOSER_SPELLED_FORMATS`). The input and the target words are the plain format's; only the
answer is written differently. The rules text is the plain format's too, with the reply asking for
the spelled form and the example answers written that way (`game.PLAYER_SPELLED_INSTRUCTIONS`,
`game.PROPOSER_SPELLED_INSTRUCTIONS`). The old formats, rows and adapters are unchanged.

With the Qwen3.5 tokenizer, the first letter of a spelled answer is a bare letter token, every other
letter is a token of a space and that letter (` l`), and the comma is a token of its own. So
`g l o b e, s l o p e` is 11 tokens: `g`, ` l`, ` o`, ` b`, ` e`, `,`, ` s`, ` l`, ` o`, ` p`,
` e`. `train_local.py` holds decoding to exactly that: at each step only those kinds of token are
allowed, never a whole word, a lone space or `, ` in one token. One word is at most 6 new tokens with
the end-of-turn token, a list of 8 words at most 48.

Scoring turns each spelled answer back into plain words, taking the spaces out of each word, then
runs exactly the plain format's scoring, so the numbers compare with the plain runs. An answer that
is not in the spelled shape counts as off shape. `score.py` does the same for a player's spelled
`predictions.jsonl` with `--format pairs-spelled`. In `team.py`, the loop writes each spelled word
without its spaces, then goes on as before; that is a fixed text step with no game knowledge.

**Measured since, in whole games.** The Proposers trained on the `games` and `games+recover` mixes
write spelled lists (`notes-list-random-spelled`), and so does the Facet Proposer built from the
10,000-row recipe; their games won are under [Recovery rows](#recovery-rows). This README reports no
comparison of spelled and plain answers.

```sh
python -I fiveletter/export.py fiveletter/data/proposer.train.jsonl --task proposer --format notes-list-random-spelled --out proposer-spelled.jsonl
python -I fiveletter/export.py --instructions --task proposer --format notes-one-random-spelled --out rules-proposer-spelled.txt
python -I fiveletter/export.py fiveletter/data/train.boards.jsonl --format pairs-spelled --out train-pairs-spelled.jsonl

python fiveletter/train_local.py --task proposer --format notes-one-random-spelled --rows 2000
python fiveletter/train_local.py --task proposer --format notes-list-random-spelled --rows 2000
python fiveletter/train_local.py --task player --format pairs-spelled --rows 2000
python -I fiveletter/score.py fiveletter/data/valid.boards.jsonl fiveletter/runs/player-pairs-spelled-2000/predictions.jsonl --format pairs-spelled

python -I fiveletter/team.py --simulate --team reader+proposer+referee --proposer-format notes-list-random-spelled --limit 300
python fiveletter/team.py --backend local --team reader+proposer+referee+wordcheck --gold-notes \
    --boards valid --limit 300 --proposer-format notes-list-random-spelled \
    --proposer-adapter fiveletter/runs/proposer-notes-list-random-spelled-2000/adapter \
    --referee-adapter fiveletter/runs/referee-spaced-8000/adapter \
    --wordcheck-adapter fiveletter/runs/wordcheck-spaced-6000/adapter
```

## Whole games under the standard rules

Everything above scores one move on one board. `games.py` plays whole games by the standard rules:
one secret, the empty board, six guesses. The measure is games won within six guesses, with the
count of guesses.

**Measured since.** The game, the loop, the scoring and the rows are built and tested on the CPU
with fake and scripted Models, and split teams have since played whole games on the laptop GPU and
on Facet. On the 185 validation secrets, the laptop runs under [Recovery rows](#recovery-rows) won
148 to 178, and the three Models served by Facet won 171, 170 and 173 with the loop; that section
gives the runs and their pairs.

### The game object

`games.Game` is the only thing that knows the secret and the word list. The team reaches it through
four doors:

- `accepts(word)`: whether the game takes the word as a guess. A refusal is counted and uses no
  guess.
- `guess(word)`: plays an accepted word and gives its five marks as digits, such as `12002`.
- `history()`: the board, every guess with its marks, oldest first.
- `over`: the game is won, or every guess is used.

The same word may be guessed twice; that is legal and wastes a guess.

### The teams

| `--team` | Models | What happens |
|---|---|---|
| `player` | player | the player reads the board and writes one word; the first word the game accepts is played |
| `player+referee` | player, referee | the referee checks each accepted word against every guess on the board; the first that passes is played |
| `proposer+referee` | Proposer, referee | gold-notes test mode: code writes the notes (see below) |
| `reader+proposer+referee` | Reader, Proposer, referee | the Reader writes the notes, the Proposer lists words, the referee checks them |

There is no word check in this mode: the game answers "is this a word" itself, as the real game
does. The referee stays as the team's own check. Before playing a word, the team asks the referee
whether the word fits every mark so far, because only a word that fits could be the secret. That is
strategy, not a rule: a word that fails the referee may still be played.

### One turn

For the split teams:

1. The Reader writes the notes for the board, once per board (the answer is kept by input).
2. The Proposer is asked with `tried -`, greedily. If no word passes, it is asked again, sampled at
   `--temperature` with seed 1, 2, ..., with the words tried this turn after `tried` (the last
   `--tried-show 16` of them), up to `--proposer-calls 6` calls a turn.
3. Each word it lists, in order: a word already on the board or already tried this turn is skipped;
   the game is asked whether it accepts the word; an accepted word goes to the referee once per
   guess on the board, newest guess first, and each answer is compared with the board's marks as
   text. On the empty board there is nothing to check, so the first accepted word passes.
4. The first word that passes is played. If none passes within the calls, the first word the game
   accepted is played. If the game accepted no word at all, the turn is stuck and the game ends,
   lost.

The player teams work the same way with one word per player call, up to `--player-calls 8` calls a
turn. There is no repair step in this mode.

#### The stuck fallback

`--stuck-fallback`, off by default. A stuck turn ends the game with guesses left. A person in that
spot would not stop: they would play any real word they know, even one that does not fit the board,
to stay in the game and learn more. With the flag the team does the same with the words it knows,
the ones its own Models wrote:

1. On a turn that would be stuck, the words the Models wrote on earlier turns of this game (each
   call's words, then the turn's offers) are taken newest turn first, in the order written. A word
   on the board, or one the game has refused in this game, is left out.
2. Each is offered to the game like any other word, and recorded as an offer of this turn with the
   turn it came from (`from_turn`; its `call` is empty). The first word the game accepts is played,
   with how `fallback`.
3. No Model is asked and the referee is not asked: a fallback word makes no Model call.
4. If the game accepts none, the turn is stuck and the game ends, as without the flag.

**A fallback word usually does not fit the board, so it buys guesses, not answers.** It was written
for an earlier board, so it seldom fits this one and is seldom the secret; it gives the team new
marks and another turn. Most often a game that falls back is won, if at all, on a later turn; when
the fallback word is the secret, the game is won on the fallback turn itself. A game that falls
back and then loses ends `lost` after six guesses, or `stuck` if a later turn again has no word the
game accepts.

The player alone has nothing to fall back on: it plays the first word the game accepts, so every word
it wrote on an earlier turn was either refused or played. The flag changes nothing for that team.
Without the flag, the games, the trace and the summary are exactly as before the fallback existed,
apart from the fields that say it was off.

#### The referee-checked fallback

`--fallback-referee`, off by default; it needs `--stuck-fallback` and a team with a referee. On a
turn where no word passed, the team plays a word unchecked: the turn's first accepted word, or a
fallback word. With the flag, it asks the referee first:

1. The words are the ones the stuck fallback reads: the words the Models wrote on earlier turns of
   this game, newest turn first, in the order written (the Proposer's own order within a list).
   Left out: words on the board, words the game has refused, and words the referee has already
   failed in this game. The board only grows, so a word the referee failed on an earlier turn would
   fail again on the same guess. So the words left are mostly ones never offered: they came after
   a word that passed.
2. Each is offered to the game and recorded as an offer of this turn with `known_from_turn`. An
   accepted word goes to the referee on this board, newest guess first, as on any turn. The first
   that passes is played, with how `fallback_passed`.
3. The referee calls it adds are capped at 16 a turn (`FALLBACK_REFEREE_CAP`) and counted. A word
   whose check the cap cuts short does not pass.
4. If none passes, the turn goes on as without the flag: the first accepted word, or the stuck
   fallback. The stuck fallback does not read the referee's answers, so it may play a word the
   referee has failed, even when another word's check was cut short by the cap.

The turn records what was checked in `fallback_referee`: the words put to the referee, its calls,
the cap, whether the cap was reached, and the word that passed. No Model is asked. The words are the
Models' own, and the game alone says which are words.

#### Stuck calls

`--stuck-calls N`, 0 (off) by default, for a team with a Proposer. On a turn where nothing passed
after the `--proposer-calls` calls, the Proposer is asked up to N more times, sampled like the
other calls with the seeds that follow. The turn stops at the first call that yields a passed word. As
on any turn, only the first call is greedy (and only it may be answered from the cache); every later
call is sampled with a seed no other call of the turn has, so an input sent again this turn is never
sent the same way twice. With the flag, every Proposer call records
`new_word` (it wrote a word no earlier call wrote this turn), `accepted_word` (the game accepted a
word it offered), `passed_word` (the referee passed one) and, added by the scoring after the game,
`wrote_secret`. The summary's `stuck_calls.by_call` counts these by call number, from 1 to
`--proposer-calls` plus N. That table shows whether the later calls are worth making.

Without `--sample-seed`, the sampled calls of every turn use seeds 1, 2, ..., so a turn whose
question repeats an earlier turn's gets the same answers. Run `--stuck-calls` with `--sample-seed`.

#### Sampling seeds and paired runs

`--sample-seed S`, none by default. With it, each sampled call's seed comes from S, the game's place
in the run, the turn and the call number, by fixed arithmetic (from 1 to 2,147,483,647). The local
backend seeds torch with it, the endpoint sends it as `seed`, the fake Proposer draws by it, and the
fake player's generator starts again from it at each game. Two runs with the same S and settings
make the same sampled calls for as long as their games stay on the same boards. So a change can be
compared with its baseline game by game:

```sh
python -I fiveletter/compare_runs.py fiveletter/runs/BASELINE fiveletter/runs/CHANGE
```

It prints the wins of each run, the games only one won, the games both or neither won, the exact
two-sided sign test on the games only one won, the mean guesses in games both won, and each run's
`--sample-seed`. It refuses runs whose secrets differ in order or number, and warns when a run has
no `summary.json` (it stopped before its last game) or when the two seeds differ. One run of 185 games carries about plus or minus 11
games of chance, so a gain of a few games shows only this way.

Without any of the three flags, a run plays, writes and prints what it did before they existed:
they enter `run.json` and the summary only when on.

A scripted game, from the tests. The secret is globe, and the Reader writes the right notes.

| Turn | Proposer lists | What happens | Played |
|---|---|---|---|
| 1 | `lunar crane` | lunar is accepted; the board is empty, so it passes | lunar `10000` |
| 2 | `olxve crane olive` | the game refuses olxve; the referee says lunar against crane gives `00111`, not `10000`; olive passes | olive `12002` |
| 3 | `whole probe` | the referee fails both on olive (`11002` and `10002`, the board shows `12002`) | |
| 3 | `globz slope globe` (asked again with `tried whole probe`) | the game refuses globz; slope passes both guesses | slope `02202` |
| 4 | `globe` | passes | globe `22222` |

Won in 4 guesses, with 2 words refused: 4 Reader calls, 5 Proposer calls and 9 referee calls. In
turn 3 the secret was listed, but after slope; the score records that.

### The core rule, for this mode

While a team plays a game, code may pass text between Models, join the notes with the tried words,
write a spelled word without its spaces, split a list, compare two strings, count, keep Model
answers by input, ask the game whether it accepts a word, and submit a guess to the game to get its
marks. Code may not work out a mark for a candidate, read a word list, filter or rank words by their
letters, or edit a Model's answer. The game object is the only thing that knows the secret and the
word list. Scoring, after the game, uses the real rules.

`test_games.py` checks this. It records 30 noisy fake games per team, then plays them again with
every rule function made to fail, every word list closed, and each game behind a guard that opens
only its four doors; it does the same again with the stuck fallback on, which offers only words the
Models wrote and lets the game alone say which it takes. It also pins the exact set of names the
playing code uses, so a rule reached by another name fails the test too.

### Gold-notes test mode

`--team proposer+referee` breaks the core rule on purpose in one place: code writes the notes in
place of the Reader, so the Proposer and the referee can be tested on notes that are always right.
Its `summary.json` says so in `test_mode`, it prints `TEST MODE` first, and its run folder ends in
`-gold`. **A gold-notes result is not a team result.**

### Running games

Run without `-I`, with the Python that has `torch`, `transformers` and `peft`, for the local
backend:

```sh
# Gold-notes test mode: the Proposer and the referee. Not a team result.
python fiveletter/games.py --backend local --team proposer+referee --secrets valid \
    --proposer-format notes-list-random-spelled \
    --proposer-adapter fiveletter/runs/proposer-notes-list-random-spelled-11000/adapter \
    --referee-adapter fiveletter/runs/referee-spaced-8000/adapter

# The whole split team.
python fiveletter/games.py --backend local --team reader+proposer+referee --secrets valid \
    --reader-format pairs-notes --proposer-format notes-list-random-spelled \
    --reader-adapter fiveletter/runs/reader-pairs-notes-10000/adapter \
    --proposer-adapter fiveletter/runs/proposer-notes-list-random-spelled-11000/adapter \
    --referee-adapter fiveletter/runs/referee-spaced-8000/adapter

# The single player, alone and with the referee.
python fiveletter/games.py --backend local --team player --secrets valid \
    --player-format pairs --player-adapter fiveletter/runs/player-pairs-5000/adapter
python fiveletter/games.py --backend local --team player+referee --secrets valid \
    --player-format pairs --player-adapter fiveletter/runs/player-pairs-5000/adapter \
    --referee-adapter fiveletter/runs/referee-spaced-8000/adapter

# Fake Models, no GPU; and the code yardstick alone.
python -I fiveletter/games.py --simulate --team reader+proposer+referee --secrets valid
python -I fiveletter/games.py --yardstick --secrets hidden
```

`--secrets` picks the secret list: `valid` (`answers_v.txt`, 185 words, the default), `hidden`
(`answers_b.txt`, 439) or `train` (`answers_a.txt`, 1,399), in a fixed shuffled order; `--limit N`
plays the first N. `--max-guesses` changes the six, and the summary then says it is not the standard
six. `--backend endpoint` takes `--base-url` and a `--<task>-model` for each Model, as in `team.py`;
`--backend fake` plays fake Models and writes files like a real run. `--proposer-mix` records which
rows the Proposer was trained on (see [the mixes](#the-mixes)). `--stuck-fallback` turns on
[the stuck fallback](#the-stuck-fallback); add it to any of the
commands above. `--fallback-referee`, `--stuck-calls N` and `--sample-seed S` turn on
[the referee-checked fallback](#the-referee-checked-fallback), [stuck calls](#stuck-calls) and
[sampling seeds](#sampling-seeds-and-paired-runs).

It writes to `--out` (default `fiveletter/runs/games-<team>-<backend>-<secrets>`, with `+` written
as `-`):

- `games.jsonl`, one line per game, written as each game ends: the secret, the guesses with their
  marks, the refusals, and per turn the notes, every call, every word offered with the game's and
  the referee's answers, the word played and how (`passed`, `accepted`, `first_accepted`,
  `fallback`, `fallback_passed` or `stuck`; `fallback` only with `--stuck-fallback`, whose offers
  also carry `from_turn`; `fallback_passed` only with `--fallback-referee`, whose turns carry
  `fallback_referee` and whose offers carry `known_from_turn`; with `--stuck-calls`, each Proposer
  call carries `new_word`, `accepted_word`, `passed_word` and `wrote_secret`). The scoring adds, per turn, whether the played word fit the board, how many common and
  valid words fit it, whether the secret was listed and whether the Reader's notes were exact;
- `trace.jsonl`, one line per Model call with its game and turn, so a game can be replayed call by
  call and its cost worked out from the tokens;
- `summary.json`, written once every game is played;
- `run.json`, the run's settings, written before the first game: the team, backend, secrets and
  their order, formats, the loop options (`stuck_fallback` among them, so a run with the flag never
  resumes into one without it, nor the other way round; `fallback_referee`, `stuck_calls` and
  `sample_seed` only when on), each adapter's path with a digest of its
  files, and
  digests of the code that plays and scores (`games.py`, `game.py`, `team.py`, `score.py`,
  `solver.py`, `make_rows.py`, `team_rows.py` whole; of `train_local.py` and `export.py` only the
  part play reaches from what `team.py` calls: the system prompt, the output shapes and the
  decoding, not training or row export) and of `valid.txt` and `pool.txt`.

A run that stops part way (a restart, a power cut) is started again with the same command. When
`run.json` matches the new command, the games already in `games.jsonl` are kept and only the
other secrets are played, appended to the same files. A torn last line, or a game whose trace
lines did not all reach the disk, is dropped and played again; each game's trace lines and then
its game line are written to the disk before the next game starts. When `run.json` is missing or
differs (it prints which settings), or with `--no-resume`, the run starts fresh and the earlier
files are moved into `old-<time>/` in the same folder, so an old `summary.json` never stands for
the new run. A run whose games are all played writes its summary again and plays nothing; when its
`summary.json` was already written, that is not counted as a resume and its timings stay. On
Windows a file another program holds open cannot be moved: a held `games.jsonl`, `trace.jsonl`
or `run.json` is copied into `old-<time>/` and emptied in place, and a held `summary.json` stops
the run before a Model is loaded (an emptied one would still look done to the queue); the same
command carries on once it is let go.

A run started again gives the same games as one that never stopped: the greedy answers kept by
input are rebuilt from `trace.jsonl`, and each game's draws depend only on its place in the run.
For the local backend this was already so (torch is seeded on every sampled call). The fake
player drew from one generator for the whole run; it now starts again from `--seed` and the game
id at each game, which changed the fake player teams' numbers from before this change, and only
those. `summary.json` is worked out from every game, old and new; `run.resumed` says how many
times the run was started again, and in a run that was, `run.seconds` covers the last session
only, as `run.seconds_covers` says (`seconds_per_game` adds each game's own time, over every
session).

### Reading the summary

- `wins`, `win_share` and `wilson95` (the 95% Wilson interval of the share), out of `games`.
- `guesses_won`: won games by the guess that found the secret, `"1"` to `"6"`, and
  `mean_guesses_won`.
- `lost_after_max` (all six guesses used) and `stuck` (no accepted word in a turn). Wins, losses
  and stuck games add up to `games`.
- `stuck_fallback`: `null` without `--stuck-fallback`. With it: `turns` played with a fallback word
  and `turns_fit`, those whose word fit the board; `offers` and `refused`, the fallback words offered
  to the game and those it refused; and `games`, the games with a fallback turn, split into `won`,
  `lost_after_max` and `stuck` (stuck again later, with nothing left the game accepts).
- `fallback_referee`, only with `--fallback-referee`: `turns` where the referee was asked about
  earlier words, `turns_passed` where one passed and was played, and `turns_passed_fit`, those
  whose word fit the board; `referee_calls` it added and `cap_reached`, the turns it stopped at the
  cap; `offers` and `refused`, the earlier words it offered to the game and those the game refused;
  and `games` with a turn played this way, split into `won`, `lost_after_max` and `stuck`.
- `stuck_calls`, only with `--stuck-calls`: the `proposer_calls` and `stuck_calls` set, the `turns`
  that made a stuck call, the stuck `calls` made, the `turns_passed` that a stuck call ended with a
  passed word, and `by_call`: per call number, `calls` made and how many (and what share) had
  `new_word`, `accepted_word`, `passed_word` and `wrote_secret`.
- `turns`: how many turns, how many played words fit the board, how words were played
  (`played_by_how`, with `fallback` and `fallback_passed` only in a run with their flag), refusals
  (fallback words the game refused among them) and generator calls per turn, turns where no word of
  the turn's own calls passed the referee (fallback and `fallback_passed` turns among them), turns where the secret was listed, and how often the referee passed a word
  that does not fit (`fallback_passed` words among them) or failed one that does.
- `calls_per_game`, `kept_per_game` (answered from the cache), `tokens_per_game`,
  `seconds_per_game` and `reader_notes` (how often the Reader's notes were exact).
- `failures`: why each lost game was lost, the first that holds, in this order:

| Key | Meaning |
|---|---|
| `stuck_after_fallback` | with `--stuck-fallback` only: a turn had no word the game accepts, so the team played a word its Models wrote on an earlier turn; later a turn had none left that the game accepts, so the game ended |
| `lost_after_fallback` | with `--stuck-fallback` only: a turn had no word the game accepts, so the team played a word its Models wrote on an earlier turn, and every guess was used |
| `stuck` | a turn had no word the game accepts, so the game ended |
| `referee_rejected_secret` | the secret was offered and accepted, and the referee failed it |
| `secret_listed_late` | the secret was listed in a turn, but a word before it was played |
| `notes_wrong` | the secret was never listed, and the Reader's notes were wrong on some turn |
| `unfit_guesses` | the secret was never listed, and at least one played word did not fit the board |
| `never_listed_tight` | every played word fit, the secret was never listed, and on some turn at most 5 common words fit |
| `never_listed_wide` | every played word fit and the secret was never listed; more than 5 common words fit on every turn |

- `test_mode` (gold notes) and `caveat` (why a result does not count as a validation or hidden result; see [the mixes](#the-mixes)).
- `yardstick`: how code players do on the same secrets (below), unless `--no-yardstick`.
- `run`: the settings (`stuck_fallback` says whether the flag was on), `seconds` (wall clock), and
  `resumed`: how many times the run was started
  again after a stop (0 for a run that never stopped). A resumed run also has
  `games_from_earlier_sessions` (the games kept from before the last start) and `seconds_covers`
  (`seconds` is the last session only).

### The code yardstick

Every summary holds the same games played by three code players, labelled as code players, not
Models. They give a Model's wins a fixed comparison.

- `solver`: our solver's own game, cut at six guesses.
- `random_fit_pool`: each guess a random word of `pool.txt` that fits the board.
- `random_fit_valid`: each guess a random word of `valid.txt` that fits the board, never a held
  word.

These are code facts, like the solver's statistics above. On the 185 validation secrets our solver
wins all 185 within six guesses: 11 in 2, 92 in 3, 67 in 4, 13 in 5 and 2 in 6, 3.476 guesses on
average. `python -I fiveletter/games.py --yardstick --secrets valid` prints all three (about 15
seconds).

### Fake Models

`--simulate` plays with the fake Models of `team.py` (`--referee-acc`, `--reader-acc`,
`--player-valid` and the `--proposer-...` settings) and prints the summary; it writes nothing. These
are fake Models, not measurements. They show what the loop does with a given error rate, such as
how a weaker referee leads to more unfit guesses.

## Rows for whole games

The Proposer rows of `split_rows.py` come from the boards files, where every guess fits the board.
In a whole game under the standard rules, a team sometimes plays a word that does not fit, and the
next board holds it. `play_rows.py` writes rows from whole games played by the standard rules, so
the boards look like the ones a team faces. It writes:

| File | Rows | What |
|---|---|---|
| `proposer.games.jsonl` | 12,000 | 11,900 Proposer rows from the walk's boards (6,824 `first`, 5,076 `tried`) and 100 opener rows |
| `proposer.drill-strict.jsonl` | 2,798 | 2 drill rows for each of the 1,399 training secrets of `answers_a.txt` |
| `proposer.drill-full.jsonl` | 4,046 | 2 drill rows for each of the 2,023 words of `pool.txt`, the validation and hidden secrets included |
| `reader.games.jsonl` | 4,000 | Reader rows from the walk's boards, those with a guess that did not fit first |
| `play_manifest.json` | | the seeds, settings and counts, and the sha256 of every file and input |

### The walk

`play_rows.py` plays 3,941 games one after another, each with a secret from `answers_a.txt` and a
policy drawn at random:

- `solver` (35%): one of our solver's 20 best first guesses, then its move.
- `common` (25%): a random word of `pool.txt` that fits the board.
- `wide` (15%): a random word of `valid.txt` that fits the board, never a held word.
- `loose` (25%): on the empty board a random common or valid word; then half the time a random
  common word that fits; else, half the time, a near word (a real word that fits every guess but
  one); else a random real word that does not fit. Never a word already on the board.

A game stops at the secret or after six guesses. Before each guess at turns 2 to 6, the board
becomes a Proposer row, unless it is a board of `valid.boards.jsonl` or `hidden.boards.jsonl`, so the
single-board validation and hidden scores stay clean. A row's kind is `first` (60%, nothing tried
yet) or `tried` (40%, 1 to 16 words already rejected, drawn as in `split_rows.py` but never a word on
the board, since the loop skips those). The targets are the common words that fit the board. In the
games file, 2,154 of the 12,000 rows hold a guess that did not fit.

The empty board gets 100 opener rows. Every common word fits it, so a random list would teach
nothing; their target is 8 of the solver's 20 best first guesses, in a random order.

A row has the fields of the split Proposer rows, plus `source` (the policy), `secret`, `unfit` (how
many guesses on the board did not fit the board before them), `target_set` (`fit_pool`, `openers` or
`pin`) and `game`. In `notes-list-random-spelled`, `export.py` writes a games row as:

    {"id": "pg00002", "input": "stamp | _ _ _ _ _ | has - | out s t a m p | tried -", "output": "h i k e r, e v o k e, f e i g n, j u i c y, b e i g e, b r e e d, f l o c k, g u i d e"}

### The drills

A drill row is a board that exactly one common word fits; the target is that word. For each word,
games with it as the secret are played in which the player never guesses it, and each game is cut
at the first board where it is the only common word that fits, within 5 guesses. Each word gets two
such boards.

    {"id": "ps00001", "input": "upper gleam cease inane awake | a _ a _ e | has - | spot 2 not e | spot 4 not e a | only 1 e | out u p r g l m c s i n w k | tried -", "output": "a b a t e"}

- **drill-strict** holds only the training secrets, the words of `answers_a.txt`. No validation or
  hidden secret is a target or a secret in it.
- **drill-full** teaches every common word of the game, the validation and hidden secrets included,
  each as the only answer to two boards. A Proposer trained on it has seen every test secret as a
  word, so its games won on the validation or hidden secrets **do not count as a validation or
  hidden result**.
  `games.py --proposer-mix games+drill-full` writes that caveat into the summary.

The games rows take their secrets from `answers_a.txt` too, but their targets are all the common
words that fit a board, so validation and hidden words appear in the target lists as words that fit,
as they do in `proposer.train.jsonl`. No games or drill-strict row has a validation or hidden word as
its secret or as the one word that fits.

### Reader game rows

`reader.games.jsonl` holds 4,000 walk boards for the Reader, those with a guess that did not fit
first (2,154 of the 4,000 rows have one). The rows of `reader.train.jsonl` come from the boards files, where
no board has a guess that does not fit. The notes stay exact on such boards: the tests check, for
every row, that the words of `valid.txt` the notes let through are the words that fit the board.

### Recovery rows

In whole games the team gets stuck on tight boards: the Proposer writes a word the game refuses or
the referee fails, the loop lists it as tried, and the Proposer writes it again. The games rows
cannot teach it otherwise, because their tried words are drawn by code and never fit the board, so
"tried" never held a word the Proposer itself wanted to write. `recover_rows.py` builds rows where
it does.

1. **Boards.** A second walk (the same four policies, secrets from `answers_a.txt`, its own seed)
   collects 4,400 different boards that at most 10 common words fit.
2. **Harvest** (GPU, about 55 minutes). Each board is put to the trained Proposer
   (`proposer-notes-list-random-spelled-games-11000`), decoded greedily, in up to 4 rounds. After
   each round the wrong words it wrote (not in `valid.txt`, or a real word that does not fit; a
   word already on the board is not counted) go into the board's tried list, and the board goes on
   only if it wrote a new wrong word. Every call is kept in `data/proposer.harvest.jsonl`, which is
   committed, so the rows rebuild from it with no GPU. The file leaves out held words and made-up
   strings that are one letter from a held word or hold a blocked run (506 written words; each
   call's `left_out` counts its own).
3. **Rows.** A board's tried list is the first k of the Proposer's own wrong words for it, in the
   order written; the answer is the common words that fit, as in a games row. The first 2,500 boards
   with a usable wrong word give `data/proposer.recover.jsonl`.

What the harvest measured, on those 4,400 boards: the first answer held no new wrong word on 1,321
boards and at least one on 3,079. Shown its own wrong words as tried, the Proposer wrote one of
them again on 2,829 of those 3,079 boards, and on 2,020 of the 2,829 it wrote no common word that
fits. (Counted in the committed file. With the words that file leaves out, it repeated on 2,909
boards.) That is one Proposer on its own training-side boards, not a team result.

The harvest is close to the team's loop, not the same. The loop ends a turn at the first word the
game accepts and the referee passes, so it never lists the wrong words an answer holds after such a
word; the harvest lists every wrong word of an answer. On 1,322 of the 2,829 boards the first
answer also held a real word that fits, which would have ended the turn in a game, and 1,016 of
the 2,500 rows (2,025 of their 5,018 tried words) list a word the loop would not have reached from
the same answers. The loop also samples its later calls, where the harvest's rounds are greedy.

A tried word in these rows has one of three kinds. `own-nonword-fit` is the one kind of tried word
that may fit the board: the marks alone do not rule it out, the game does. `export.py` refuses a
fitting tried word of any other kind.

| Kind | What it is | Tried words in the 2,500 rows |
|---|---|---|
| `own-nonword-fit` | not in `valid.txt`, fits the board | 2,465 |
| `own-nonword` | not in `valid.txt`, does not fit | 876 |
| `own-unfit` | a real word that does not fit | 1,677 |

    {"id": "pr00005", "input": "pearl deign hence | _ e n c e | has - | out p a r l d i g h | tried bence", "output": "f e n c e"}

The Proposer's strings are kept as written, word-like or not: it wrote an odd string again about as
often as a word-like one (61% against 68% of those shown as tried), and the odd ones are 43% of the
non-words it repeated. A held word, and a string one letter away from a held word or with a blocked
run, is in no row and is not spelled out in the harvest file. 860 of the 2,500 rows are boards that
one common word fits.

Results: games won of the 185 validation secrets, by the whole team (Reader, Proposer, referee),
with `--stuck-fallback`. Each number is one run. The game runs are in `runs/`, which is not
committed. "Loop" is `--fallback-referee --stuck-calls 12`.

On the laptop, with `--sample-seed`, so a row's runs play the same sampled calls:

| Proposer trained on | Plain, seed 1 | Plain, seed 2 | Loop, seed 1 | Loop, seed 2 |
|---|---|---|---|---|
| `games` at 11,000 (the baseline) | 148 | 150 | 164 | 163 |
| `games+recover` at 13,500 | 161 | 163 | 174 | 178 |
| `games+recover` at 10,000 | 170 | | 176 | |

Paired by secret against the baseline on the same seed, as games gained and lost (two-sided sign
test): at 13,500 rows, plain 21 and 8 (p = 0.024) on seed 1 and 27 and 14 (p = 0.060) on seed 2;
loop 16 and 6 (p = 0.052) and 18 and 3 (p = 0.0015). At 10,000 rows, plain 31 and 9 (p = 0.0007),
loop 18 and 6 (p = 0.023). The 10,000-row mix has fewer rows than the baseline (7,500 games rows
with the 2,500 recovery rows), so the gain is not from more rows. Every validation secret is also a
target word somewhere in the training rows of every Proposer here: the split keeps the validation
boards, and the validation secrets as secrets, out of training, but not the words.

With all three Models served by Facet (unseeded; Facet does not repeat a run exactly, so its pairs
are noisier): the first Facet Proposer won 146 plain and 163 with the loop; a Facet Proposer built
from the 10,000-row recipe (9,408 rows trained after Facet's hidden split and leak screen) won 160
and 170. Paired: 32 gained and 18 lost plain (p = 0.065), 17 and 10 with the loop (p = 0.25).

A second Facet Reader was then built to close the Reader's gap to the laptop. Facet's leak screen
drops deep boards far more often than short ones (board strings look alike to its embedding), so
the first Facet Reader trained on 7,006 shallow-leaning rows; the second was sent a set weighted
toward boards of 3 or more guesses and trained on 9,942. On our 800 validation boards it is right
on 767 (the first Facet Reader 712, the laptop Reader 770). In whole games its notes were exactly
right on 92.5% of turns against 85.9%, and the wins did not move: 171 with the loop (170 before)
and 153 plain (160 before; 12 games gained and 19 lost, p = 0.28).

Facet's run-to-run noise, measured afterwards: the same three Facet Models with the loop, played
three times, won 171, 170 and 173, and between any two of those runs 13 to 22 games changed hands.
So a Facet total is good to about 3 games, a paired difference of ten games either way between two
Facet runs is ordinary, and the Reader swap above changed nothing measurable in wins.

```sh
python fiveletter/recover_rows.py harvest      # ask the trained Proposer (GPU); writes the harvest file
python -I fiveletter/recover_rows.py           # the rows and recover_manifest.json, from the harvest file
python -I fiveletter/recover_rows.py --check   # fail if a committed file differs from a rebuild
python fiveletter/train_local.py --task proposer --format notes-list-random-spelled --mix games+recover --rows 13500 --batch 4
```

A new harvest is not the same bytes as the committed one: the answers depend on the adapter, and a
little on how the boards fall into batches.

### The mixes

A mix is a named training set built from the committed files by `play_rows.mix_rows`. `export.py
--mix` and `train_local.py --mix` both call it, so the rows for an upload and for local training are
the same, byte for byte.

| Mix | Task | Rows at 11,000 | Rows at 5,000 |
|---|---|---|---|
| `games` | Proposer | 11,000 games rows | 5,000 games rows |
| `games+drill-strict` | Proposer | 2,798 drill + 8,202 games | 1,399 drill + 3,601 games |
| `games+drill-full` | Proposer | 4,046 drill + 6,954 games | 2,023 drill + 2,977 games |
| `reader-games` | Reader | (default 10,000) 4,000 Reader game rows + 6,000 `reader.train` rows | |
| `games+recover` | Proposer | (at 13,500) 2,500 recovery rows + 11,000 games rows | |

`games+recover` takes every recovery row, then games rows up to its size. At 13,500 it is the
`games` mix at 11,000 with the recovery rows added, so the two differ only by those rows.

A Proposer drill mix of 8,000 rows or more takes every drill row of its file; a smaller one takes one
board per word. The rows are shuffled with a fixed seed per mix and size.

```sh
python -I fiveletter/play_rows.py            # write the five files (about 9 minutes)
python -I fiveletter/play_rows.py --check    # fail if a committed file differs from a rebuild
python -I fiveletter/export.py --task proposer --mix games+drill-strict --size 11000 --format notes-list-random-spelled --out proposer-games-strict.jsonl
python -I fiveletter/export.py --task reader --mix reader-games --size 10000 --format pairs-notes --out reader-games.jsonl
python -I fiveletter/export.py fiveletter/data/proposer.games.jsonl --task proposer --format notes-list-random-spelled --out proposer-games.jsonl

python fiveletter/train_local.py --task proposer --format notes-list-random-spelled --mix games --rows 11000 --batch 4
python fiveletter/train_local.py --task proposer --format notes-list-random-spelled --mix games+drill-strict --rows 11000 --batch 4
python fiveletter/train_local.py --task proposer --format notes-list-random-spelled --mix games+drill-full --rows 11000 --batch 4
python fiveletter/train_local.py --task reader --format pairs-notes --mix reader-games --rows 10000
```

With `--mix`, `--rows` is the mix's size, and the run folder is
`fiveletter/runs/<task>-<format>-<mix>-<rows>`, with `+` written as `-`. The model is still scored
on the single-board validation rows, as before. Pass the same mix to `games.py --proposer-mix` when
the Proposer plays whole games (`games+recover` too).

Not affiliated with or endorsed by the compilers of ENABLE or 12dicts, Peter Norvig, Alibaba's Qwen
team or Anthropic.
