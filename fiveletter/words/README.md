# Word lists

The word lists behind the five-letter word game, rebuilt from two public-domain sources by
`prepare.py`. Every list is one lowercase word per line, sorted, with LF line endings.

## Files

| File | Words | What it is |
|---|---|---|
| `valid.txt` | 8,636 | Every five-letter a-z word of ENABLE. A move is a real English word when it is in this list. Nothing is ever removed from it. |
| `pool.txt` | 2,023 | Common five-letter words: the secret words, and the only words our solver guesses. |
| `answers_a.txt` | 1,399 | Split A of `pool.txt` (69%): secret words for training games. |
| `answers_v.txt` | 185 | Split V of `pool.txt` (9%): secret words for local validation. |
| `answers_b.txt` | 439 | Split B of `pool.txt` (22%): secret words for the hidden test. |
| `hold.sha256` | 119 digests | sha256 digests of words held out of `pool.txt` and out of every guess our own code plays. |
| `keep.txt` | 5 | Words the inflection rules below would wrongly take out of the pool, each with its reason. |
| `drop.txt` | 1 | Clean words taken out of the pool by hand, each with its reason. |
| `prepare.py` | | Downloads the sources, checks them and rebuilds the five lists above. Standard library only. |

`.cache/` holds the two downloads and is git-ignored.

## Sources and licences

### ENABLE

[`https://norvig.com/ngrams/enable1.txt`](https://norvig.com/ngrams/enable1.txt), Peter Norvig's
copy of the ENABLE word list (172,819 words, sha256 `61ba1392…e755697f`). Norvig's
[page](https://norvig.com/ngrams/) names it "The ENABLE word list" but states no licence, so the
licence comes from ENABLE's own README, as kept in Debian's `scowl` source package
([README](https://sources.debian.org/src/scowl/6-2/r/enable/README),
[README.1ST](https://sources.debian.org/src/scowl/6-2/r/enable/README.1ST)):

> The ENABLE master word list, WORD.LST, is herewith formally released into the Public Domain.
> Anyone is free to use it or distribute it in any manner they see fit. No fee or registration is
> required for its use nor are "contributions" solicited

> The ENABLE list has been placed in the Public Domain. This means it is free and freely
> distributable. No fees, registrations, or "contributions" are required for its use.

The README asks users to "mention the source and credit us as originators of the list"; see
[`../NOTICE.md`](../NOTICE.md).

### 12dicts

[`http://downloads.sourceforge.net/wordlist/12dicts-6.0.2.zip`](http://downloads.sourceforge.net/wordlist/12dicts-6.0.2.zip),
12dicts version 6.0.2 by Alan Beale (sha256 `64ac1d35…48780e52`), linked from the
[12dicts page](http://wordlist.aspell.net/12dicts/). Only `American/3esl.txt` is read
(sha256 `eb70e616…a9df253b`): a list of about 22,000 words compiled from three small dictionaries
for learners of English. The `ReadMe.html` inside the zip says:

> The 12dicts lists were compiled by Alan Beale. I explicitly release them to the public domain,
> but request acknowledgment of their use.

The same ReadMe names the lists that depend on AGID (`2of12inf` and the `2+2+3` lists) as the
ones it cannot release into the public domain. `3esl` is not one of them.

No frequency data and no other word list is used.

## How the lists are built

1. **`valid.txt`**: every line of `enable1.txt` that matches `^[a-z]{5}$`, sorted. 8,636 words.
2. **Candidates**: every line of `3esl.txt` that matches `^[a-z]{5}$` (2,112 words; this skips
   capitalized names and abbreviations), kept only if it is also in `valid.txt`. 2,109 words; the
   3 not in ENABLE are gonna, gotta and wanna.
3. **Plain inflections out** (63 words). Each rule asks for the shorter form to be a word of
   ENABLE, of any length:
   - `s`: the word ends in s but not ss, and the word without the s is a word (60 words:
     books, needs);
   - `es`: ends in es, and the word without the es is a word (1 word: ashes);
   - `ies`: ends in ies, and the word with y for ies is a word (1 word: fries);
   - `ves`: ends in ves, and the word with f or fe for ves is a word (1 word: elves).

   The rules check every candidate, in this order; `keep.txt` exempts 5 words that are not
   plural or verb forms (chaos, genus, kudos, mumps, yours). Words ending in ed are never taken
   out: every rule tried took out base words too (greed, tweed, moped), and most of the -ed
   candidates are also adjectives (naked, jaded, tired).

   30 of the 63 words the rules took out: balls bangs bases blues books cards chaps clubs coals
   craps darts dregs drops eaves folks fumes funds games goods grits heads heels hives hoops hours
   jeans jowls lines lives loads.

   Every candidate the rules leave that ends in s (there are fewer than 30 that do not end in
   ss; two held words are left out here): alias atlas basis bogus bonus chaos corps fetus focus
   genus kudos minus mucus mumps oases oasis pious sinus virus yours; and ending in ss: abyss
   amass amiss bless bliss brass chess class crass cross dress floss glass gloss grass gross
   guess press.
4. **Held words out** (22 words). `hold.sha256` holds the sha256 hex digest of each held word
   (the lowercase word, no newline). The words were picked by reading every word of `valid.txt`
   and of the candidates: slurs (with their plurals), obscenities, crude sexual or body terms,
   and words that would embarrass a company if shown large in a video. Ordinary words that can be
   used rudely stay (slave, vomit, idiot, moron, loser, gross, spade). 119 words of `valid.txt` are
   held; 22 of them were candidates. Held words stay in `valid.txt`: a model that plays one has
   still played a real word. The list is stored as digests so the repo does not print the words;
   hashing each word of `valid.txt` finds them again, so anyone can check the list.
5. **Hand drops out** (1 word). `drop.txt` lists clean words that are fine as guesses but not
   wanted as a secret word, each with its reason. Today it holds only facet, the product's name,
   so no game looks staged. A word unfit to show on screen is held instead, since a held word is
   also never guessed.
6. **The split**: for each word of `pool.txt`, take
   `int(sha256(("fiveletter-split-v1:" + word).encode()).hexdigest(), 16) % 10`.
   0 or 1 goes to B, 2 to V, 3 to 9 to A. The three files partition `pool.txt`.

2,109 candidates - 63 inflections - 22 held - 1 dropped = 2,023 words in `pool.txt`.

`prepare.py` stops with an error if a `keep.txt` word is not one a rule takes out, if a
`drop.txt` word is not in the pool before the hand drops, or if a hand-kept list is not sorted.

## Rebuilding

```sh
python -I fiveletter/words/prepare.py           # rewrite the five lists
python -I fiveletter/words/prepare.py --check   # rebuild in memory; exit 1 if a list differs
```

The first run downloads about 3.7 MB into `fiveletter/words/.cache/`. Each download, and
`3esl.txt` inside the zip, is checked against the sha256 pinned in the script; a file that
differs stops the run. When the cache already holds the pinned files nothing is downloaded, so
the script works offline. Rerunning gives the same files byte for byte.

| File | sha256 |
|---|---|
| `valid.txt` | `7e61927ebc2212faf51e8b050cf9d852dea3cfeb46d20a36fa3f46c9cd31e29d` |
| `pool.txt` | `18de1557cb8eb96ab95e83bbe8fae21b32974ff030ba71b9c37cc3a054f97d58` |
| `answers_a.txt` | `798337728312d9e3dbd78b7f69cdd6ecb69318f9702248aac39b326a090d6ac3` |
| `answers_v.txt` | `2c2330790f3b96ab7ff7a4ef9b8eddcb6fd4f2e5c1bc5e54413d861f8c60c64b` |
| `answers_b.txt` | `468a0a2d4de9b64a399178e2e508647994922bb7c9ac5ebdc6aa33ad8b4bf4bd` |
