"""The rules of the five-letter word game: marks, fit, and the board text.

One model call is one move. The model reads the board (every guess so far,
each with its marks) and replies with one lowercase five-letter word. A move
is valid when it is a real English word that fits every mark on the board.

Marks, one per letter of a guess:
  2  the letter is in that spot.
  1  the letter is in the word, in another spot.
  0  the letter is not in the word, or the word has no more copies of it
     than the copies marked 1 or 2.

clue() gives the marks in two passes. First, every letter in the right spot
gets 2 and uses up that copy of the answer's letter. Then, left to right, a
letter gets 1 if an unused copy of it is left in the answer (and uses it up),
else 0.

A word fits the board when, for every guess on the board, clue(guess, word)
gives the marks shown. A history is a sequence of (guess, marks) pairs, oldest
first. Marks may be a tuple of ints or a string of digits such as "12002".

Standard library only.
"""

import re
from collections import Counter

SIZE = 5
LETTERS = "abcdefghijklmnopqrstuvwxyz"


def clue(guess, answer):
    """The marks guess gets when the secret word is answer."""
    if len(guess) != SIZE or len(answer) != SIZE:
        raise ValueError(f"both words must have {SIZE} letters: {guess!r}, {answer!r}")
    marks = [0] * SIZE
    unused = Counter()
    for i in range(SIZE):
        if guess[i] == answer[i]:
            marks[i] = 2
        else:
            unused[answer[i]] += 1
    for i in range(SIZE):
        if marks[i] != 2 and unused[guess[i]] > 0:
            marks[i] = 1
            unused[guess[i]] -= 1
    return tuple(marks)


def _marks(marks):
    """marks as a tuple of five ints in 0..2; ValueError otherwise."""
    out = tuple(int(m) for m in marks)
    if len(out) != SIZE or any(m not in (0, 1, 2) for m in out):
        raise ValueError(f"marks must be {SIZE} values of 0, 1 or 2: {marks!r}")
    return out


def fits(word, history):
    """True when word gets the marks shown for every guess on the board."""
    return all(clue(guess, word) == _marks(marks) for guess, marks in history)


def first_break(word, history):
    """None if word fits the board, else (index, reason) for the first guess it breaks.

    index counts from 0; the reason counts guesses and spots from 1, the way
    a person reads the board. The reason never names a mark symbol, so it
    reads the same in both board formats.
    """
    for k, (guess, marks) in enumerate(history):
        marks = _marks(marks)
        if clue(guess, word) != marks:
            return k, _reason(word, guess, marks, k + 1)
    return None


def _reason(word, guess, marks, n):
    """Why word does not get these marks for guess number n."""
    letters = list(dict.fromkeys(guess))
    # Marks no word can get: the 1s for a letter go to its leftmost copies
    # that are not 2, so a 1 never comes after a 0 for the same letter.
    for c in letters:
        seen_zero = None
        for i in range(SIZE):
            if guess[i] == c and marks[i] == 0 and seen_zero is None:
                seen_zero = i
            elif guess[i] == c and marks[i] == 1 and seen_zero is not None:
                return (f"no word fits guess {n}: its marks put the {c} of spot {i + 1} "
                        f"in the word but not the {c} of spot {seen_zero + 1}, and the "
                        f"earlier copy always counts first")
    for i in range(SIZE):
        if marks[i] == 2 and word[i] != guess[i]:
            return f"{guess[i]} must be in spot {i + 1} (guess {n})"
    for c in letters:
        found = sum(1 for g, m in zip(guess, marks) if g == c and m > 0)
        if found == 0 and c in word:
            return f"the word has no {c} (guess {n})"
    for i in range(SIZE):
        if marks[i] != 2 and word[i] == guess[i]:
            return f"{guess[i]} cannot be in spot {i + 1} (guess {n})"
    for c in letters:
        found = sum(1 for g, m in zip(guess, marks) if g == c and m > 0)
        zero = any(g == c and m == 0 for g, m in zip(guess, marks))
        have = word.count(c)
        if have < found:
            if found == 1:
                return f"the word must contain {c} (guess {n})"
            return f"the word needs at least {found} copies of {c} (guess {n})"
        if zero and have > found:
            copies = "copy" if found == 1 else "copies"
            return f"the word has exactly {found} {copies} of {c} (guess {n})"
    # Not reached: the checks above cover every way the marks can differ.
    return f"guess {n} would get the marks {''.join(map(str, clue(guess, word)))}"


# The board text a model reads.

FORMATS = ("pairs", "split", "rows")
EMPTY_BOARD = "(no guesses yet)"
SYMBOLS = {"pairs": "210", "split": "210", "rows": "+*."}  # the marks 2, 1, 0 in each format


def _check_guess(guess):
    if len(guess) != SIZE or any(c not in LETTERS for c in guess):
        raise ValueError(f"a guess must be {SIZE} lowercase letters a-z: {guess!r}")
    return guess


def render(history, fmt):
    """The board as text, in format "pairs", "split" or "rows"."""
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}; use one of {FORMATS}")
    history = [(_check_guess(g), _marks(m)) for g, m in history]
    if not history:
        return EMPTY_BOARD
    if fmt == "pairs":
        # l1u0n0a0r0 o1l2i0v0e2: each letter, then its mark.
        return " ".join("".join(f"{c}{m}" for c, m in zip(g, ms)) for g, ms in history)
    if fmt == "split":
        # lunar 10000 olive 12002: each guess, then its five marks.
        return " ".join(f"{g} {''.join(map(str, ms))}" for g, ms in history)
    lines = []
    for k, (g, ms) in enumerate(history, 1):
        head = f"{k}. "
        lines.append(head + " ".join(g))
        lines.append(" " * len(head) + " ".join(SYMBOLS["rows"][2 - m] for m in ms))
    return "\n".join(lines)


_PAIRS = re.compile(r"(?:[a-z][012]){5}(?: (?:[a-z][012]){5})*")
_SPLIT = re.compile(r"[a-z]{5} [012]{5}(?: [a-z]{5} [012]{5})*")
_GUESS_ROW = re.compile(r"(\d+)\. ([a-z](?: [a-z]){4})")
_MARK_ROW = re.compile(r"( +)([+*.](?: [+*.]){4})")


def parse(text):
    """The history a board text shows, in any format; ValueError for anything else."""
    text = text.strip()
    if text == EMPTY_BOARD:
        return []
    if _PAIRS.fullmatch(text):
        return [(run[0::2], tuple(int(m) for m in run[1::2])) for run in text.split(" ")]
    if _SPLIT.fullmatch(text):
        parts = text.split(" ")
        return [(g, tuple(int(m) for m in ms)) for g, ms in zip(parts[0::2], parts[1::2])]
    lines = text.split("\n")
    if len(lines) % 2:
        raise ValueError(f"not a board: {text!r}")
    history = []
    for k in range(1, len(lines) // 2 + 1):
        g = _GUESS_ROW.fullmatch(lines[2 * k - 2])
        m = _MARK_ROW.fullmatch(lines[2 * k - 1])
        if not g or not m or g.group(1) != str(k) or len(m.group(1)) != len(f"{k}. "):
            raise ValueError(f"not a board: line {2 * k - 1} or {2 * k} of {text!r}")
        marks = tuple(2 - SYMBOLS["rows"].index(s) for s in m.group(2)[::2])
        history.append((g.group(2)[::2], marks))
    return history


# The rules every model gets, word for word, before the board. The texts
# differ only in the mark symbols, the board description and the example.

EXAMPLE = [("lunar", "10000"), ("olive", "12002")]  # the secret word was globe

_BOARD_TEXT = {
    "pairs": ("Board: one line, oldest guess first, one space between guesses; "
              "each letter is followed by its mark."),
    "split": ("Board: one line, oldest guess first; after each guess come its "
              "five marks, in letter order."),
    "rows": ("Board: two lines per guess, oldest first: the numbered guess, then "
             "its marks under its letters."),
}


def _instructions(fmt):
    two, one, zero = SYMBOLS[fmt]
    return (
        "Five-letter word game: the secret is an English word. Each letter of "
        "each guess so far has a mark:\n"
        f"{two} means the letter is in that spot.\n"
        f"{one} means the letter is in the word, in another spot.\n"
        f"{zero} means the letter is not in the word, or the word has no more "
        f"copies of it than the copies marked {two} or {one}.\n"
        f"{_BOARD_TEXT[fmt]} An empty board reads {EMPTY_BOARD}.\n"
        "Example:\n"
        f"{render(EXAMPLE, fmt)}\n"
        f"Here close fits; whole does not, since guess 2 marks l {two} in spot 2 "
        "and whole has h there.\n"
        "Reply with one move: a real English word of five lowercase letters that "
        "fits every mark. Write the word only."
    )


INSTRUCTIONS = {fmt: _instructions(fmt) for fmt in FORMATS}


# The team: two narrow checkers beside the player.
#
# The referee reads one guess and one candidate word and replies with the
# five marks the guess would get if the candidate were the secret word:
# referee_answer(guess, word). The word check reads five letters and replies
# yes or no: is this a real English word. "spaced" and "hyphen" spell the
# letters out one at a time, so a model sees single letters rather than
# whole-word tokens. "plain" writes ordinary words, the way a model knows them.
#
#   spaced  guess c r a n e word g l o b e     w o r d s
#   hyphen  guess c-r-a-n-e word g-l-o-b-e     w-o-r-d-s
#   plain   guess crane word globe             words

TEAM_TASKS = ("referee", "wordcheck")
TEAM_FORMATS = ("spaced", "hyphen", "plain")
_TEAM_SEP = {"spaced": " ", "hyphen": "-", "plain": ""}
WORDCHECK_ANSWERS = ("yes", "no")


def _check_team_format(fmt):
    if fmt not in TEAM_FORMATS:
        raise ValueError(f"unknown format {fmt!r}; use one of {TEAM_FORMATS}")
    return fmt


def spell(letters, fmt):
    """Five letters a-z in a team format: "c r a n e", "c-r-a-n-e" or "crane"."""
    return _TEAM_SEP[_check_team_format(fmt)].join(_check_guess(letters))


def render_referee(guess, word, fmt):
    """The referee's input: "guess c r a n e word g l o b e" in format "spaced"."""
    return f"guess {spell(guess, fmt)} word {spell(word, fmt)}"


def render_wordcheck(letters, fmt):
    """The word check's input: "w o r d s" in format "spaced"."""
    return spell(letters, fmt)


def referee_answer(guess, word):
    """The referee's output: the marks of guess if word were the secret, as five digits."""
    return "".join(str(m) for m in clue(_check_guess(guess), _check_guess(word)))


_SPELLED = {fmt: r"[a-z](?:" + re.escape(sep) + r"[a-z]){4}" for fmt, sep in _TEAM_SEP.items()}
_REFEREE = {fmt: re.compile(f"guess ({s}) word ({s})") for fmt, s in _SPELLED.items()}
_WORDCHECK = {fmt: re.compile(s) for fmt, s in _SPELLED.items()}


def parse_referee(text):
    """(guess, word) from a referee input in any team format; ValueError for anything else."""
    text = text.strip()
    for fmt in TEAM_FORMATS:
        m = _REFEREE[fmt].fullmatch(text)
        if m:
            step = len(_TEAM_SEP[fmt]) + 1
            return m.group(1)[::step], m.group(2)[::step]
    raise ValueError(f"not a referee input: {text!r}")


def parse_wordcheck(text):
    """The five letters of a word-check input in any team format; ValueError for anything else."""
    text = text.strip()
    for fmt in TEAM_FORMATS:
        if _WORDCHECK[fmt].fullmatch(text):
            return text[::len(_TEAM_SEP[fmt]) + 1]
    raise ValueError(f"not a word-check input: {text!r}")


def parse_referee_answer(text):
    """The marks tuple a referee output names: exactly five digits 0-2; ValueError otherwise."""
    if not isinstance(text, str) or not re.fullmatch(r"[012]{5}", text):
        raise ValueError(f"not five marks: {text!r}")
    return tuple(int(m) for m in text)


_TEAM_SPELLING = {"spaced": "spelled out with a space between letters",
                  "hyphen": "spelled out with a hyphen between letters",
                  "plain": "written as plain text"}


def _referee_instructions(fmt):
    return (
        "Five-letter word game referee. The input is a guess and a word, each "
        f"{_TEAM_SPELLING[fmt]}. Mark each letter of the guess as "
        "if the word were the secret:\n"
        "2 means the letter is in that spot.\n"
        "1 means the letter is in the word, in another spot.\n"
        "0 means the letter is not in the word, or no copy of it is left.\n"
        "Mark every 2 first. Then, left to right, a letter gets 1 if the word "
        "has an unused copy of it, else 0. The word may not be real; mark it "
        "the same way.\n"
        "Examples:\n"
        f"{render_referee('crane', 'globe', fmt)} gives {referee_answer('crane', 'globe')}\n"
        f"{render_referee('llama', 'label', fmt)} gives {referee_answer('llama', 'label')}\n"
        "Reply with the five marks only."
    )


def _wordcheck_instructions(fmt):
    return (
        f"Spelling check. The input is five lowercase letters, {_TEAM_SPELLING[fmt]}. "
        "Reply yes if the letters, in that order, spell a real English word, "
        "and no if they do not. Plurals, verb forms and rare words count as words.\n"
        "Examples:\n"
        f"{render_wordcheck('crane', fmt)} gives yes\n"
        f"{render_wordcheck('crant', fmt)} gives no\n"
        "Reply with yes or no only."
    )


TEAM_INSTRUCTIONS = {
    "referee": {fmt: _referee_instructions(fmt) for fmt in TEAM_FORMATS},
    "wordcheck": {fmt: _wordcheck_instructions(fmt) for fmt in TEAM_FORMATS},
}
