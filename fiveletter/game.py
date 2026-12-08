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

The split team divides the player's move in two. A Reader Model writes short
notes about the board (notes()), and a Proposer Model reads the notes and lists
common words that fit them (render_proposer(), split_words()).

The player and the Proposer can also write their answers spelled, one letter
per token: "g l o b e" (spell_words(), unspell()).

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


def _instructions(fmt, spelled=False):
    two, one, zero = SYMBOLS[fmt]
    # A spelled move is the same word with one space between its letters (spell_words, below).
    reply = ("fits every mark, written with one space between its letters: close is written "
             "c l o s e. " if spelled else "fits every mark. ")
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
        + reply + "Write the word only."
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


# The split: a Reader writes notes about the board, a Proposer lists words that fit the notes.
#
# Notes are a fixed function of the board. Code computes them only to make
# training labels, for scoring, and in team.py's gold-notes test mode; while a
# team plays, the Reader Model writes them.

NOTE_WORDINGS = ("notes", "regex")
NOTE_FORMS = ("notes", "notes-bare", "regex", "regex-bare")  # "-bare": no guess words at the front
READER_BOARDS = ("pairs", "split")
READER_FORMATS = tuple(f"{b}-{f}" for b in READER_BOARDS for f in NOTE_FORMS)
PROPOSER_TARGETS = ("list-random", "list-az", "one-random", "one-solver")
PROPOSER_FORMATS = tuple(f"{f}-{t}" for f in NOTE_FORMS for t in PROPOSER_TARGETS)
SPLIT_TASKS = ("reader", "proposer")
PROPOSER_LIST = 8            # the most words in one Proposer answer
PROPOSER_MAX_TOKENS = 48     # 8 words and 7 spaces is 47 characters
READER_CHARS = "abcdefghijklmnopqrstuvwxyz0123456789 _-|^$[]."
# Room for the notes of every board in data/ (at most 9 guesses). With the guess words at
# the front, the notes of a board with more than about 12 guesses can be longer than this.
READER_MAX_CHARS = 256
READER_MAX_TOKENS = 128


def notes_form(wording, words):
    if wording not in NOTE_WORDINGS:
        raise ValueError(f"unknown wording {wording!r}; use one of {NOTE_WORDINGS}")
    return wording if words else f"{wording}-bare"


def _form_parts(form):
    if form not in NOTE_FORMS:
        raise ValueError(f"unknown notes form {form!r}; use one of {NOTE_FORMS}")
    return form.split("-")[0], not form.endswith("-bare")


def reader_format_parts(fmt):
    """(board format, wording, words) of a Reader format such as "pairs-notes"."""
    if fmt not in READER_FORMATS:
        raise ValueError(f"unknown reader format {fmt!r}; use one of {READER_FORMATS}")
    board, form = fmt.split("-", 1)
    return (board,) + _form_parts(form)


def proposer_format_parts(fmt):
    """(wording, words, target) of a Proposer format such as "notes-list-random".

    A spelled format ("notes-list-random-spelled") has the parts of the
    format it is built on; spelled_base tells the two apart.
    """
    base, _ = spelled_base(fmt)
    if base not in PROPOSER_FORMATS:
        raise ValueError(f"unknown proposer format {fmt!r}; use one of {PROPOSER_FORMATS}")
    for t in PROPOSER_TARGETS:
        if base.endswith("-" + t):
            return _form_parts(base[: -len(t) - 1]) + (t,)
    raise AssertionError("not reached")


def facts(history):
    """What the board says about the secret word, as the parts the notes show.

    Letters keep the order they first appear on the board (oldest guess
    first, left to right). fixed: the letter marked 2 in each spot, or None.
    has: each letter the word needs beyond its fixed copies, once per copy.
    bans: per spot, the letters of the word that cannot be there (never a
    fixed spot, never an out letter). only: (letter, n) when a guess marks a
    copy of the letter 0 beside n copies marked 1 or 2, n >= 1: the word has
    exactly n. out: letters marked 0 with no copy marked 1 or 2 in that guess.
    """
    history = [(_check_guess(g), _marks(m)) for g, m in history]
    order = list(dict.fromkeys("".join(g for g, _ in history)))
    fixed = [None] * SIZE
    banned = [set() for _ in range(SIZE)]
    least = Counter()
    exact = {}
    for g, ms in history:
        pos = Counter()
        zero = set()
        for i, (c, m) in enumerate(zip(g, ms)):
            if m == 2:
                fixed[i] = c
                pos[c] += 1
            else:
                banned[i].add(c)
                if m == 1:
                    pos[c] += 1
                else:
                    zero.add(c)
        for c, n in pos.items():
            least[c] = max(least[c], n)
        for c in zero:
            exact[c] = pos[c]
    out = tuple(c for c in order if exact.get(c) == 0)
    fixed_count = Counter(c for c in fixed if c)
    has = []
    for c in order:
        has += [c] * max(0, least[c] - fixed_count[c])
    bans = tuple(() if fixed[i] else tuple(c for c in order if c in banned[i] and c not in out)
                 for i in range(SIZE))
    only = tuple((c, exact[c]) for c in order if exact.get(c, 0) > 0)
    return {"words": tuple(g for g, _ in history), "fixed": tuple(fixed), "has": tuple(has),
            "bans": bans, "only": only, "out": out}


def render_notes(parsed, wording):
    """The notes text for facts() or parse_notes() output; words lead when parsed["words"] is not empty."""
    words = parsed["words"]
    head = (" ".join(words) + " | ") if words else ""
    if wording == "notes":
        parts = [" ".join(c or "_" for c in parsed["fixed"]),
                 "has " + (" ".join(parsed["has"]) or "-")]
        for i, b in enumerate(parsed["bans"]):
            if b:
                parts.append(f"spot {i + 1} not " + " ".join(b))
        for c, n in parsed["only"]:
            parts.append(f"only {n} {c}")
        parts.append("out " + (" ".join(parsed["out"]) or "-"))
        return head + " | ".join(parts)
    if wording == "regex":
        out = set(parsed["out"])
        spots = []
        for i in range(SIZE):
            if parsed["fixed"][i]:
                spots.append(parsed["fixed"][i])
            else:
                cls = sorted(out | set(parsed["bans"][i]))
                spots.append("[^" + "".join(cls) + "]" if cls else ".")
        text = "^" + "".join(spots) + "$"
        if parsed["has"]:
            text += " has " + " ".join(sorted(parsed["has"]))
        for c, n in sorted(parsed["only"]):
            text += f" only {n} {c}"
        return head + text
    raise ValueError(f"unknown wording {wording!r}; use one of {NOTE_WORDINGS}")


def notes(history, wording="notes", words=True):
    """The notes for a board: a word fits the notes exactly when it fits the board."""
    f = facts(history)
    if not words:
        f["words"] = None
    return render_notes(f, wording)


_WORDS = r"[a-z]{5}(?: [a-z]{5})*"
_NOTES_TEXT = re.compile(
    r"(?:(?P<words>" + _WORDS + r") \| )?"
    r"(?P<fixed>[a-z_](?: [a-z_]){4})"
    r" \| has (?P<has>-|[a-z](?: [a-z])*)"
    r"(?P<bans>(?: \| spot [1-5] not [a-z](?: [a-z])*)*)"
    r"(?P<only>(?: \| only [1-9] [a-z])*)"
    r" \| out (?P<out>-|[a-z](?: [a-z])*)")
_REGEX_TEXT = re.compile(
    r"(?:(?P<words>" + _WORDS + r") \| )?"
    r"\^(?P<spots>(?:[a-z]|\.|\[\^[a-z]+\]){5})\$"
    r"(?: has (?P<has>[a-z](?: [a-z])*))?"
    r"(?P<only>(?: only [1-9] [a-z])*)")
_REGEX_SPOT = re.compile(r"[a-z]|\.|\[\^([a-z]+)\]")


def _not_notes(text):
    return ValueError(f"not notes: {text!r}")


def parse_notes(text):
    """The parts of a notes text in either wording, as facts() gives them, plus "wording".

    words is None when the text has no guess words. Regex wording: out is
    every letter banned in all open spots that the word does not need, and
    bans are the rest. ValueError for any other text.
    """
    if not isinstance(text, str):
        raise _not_notes(text)
    m = _NOTES_TEXT.fullmatch(text)
    if m:
        words = tuple(m["words"].split(" ")) if m["words"] else None
        fixed = tuple(None if c == "_" else c for c in m["fixed"].split(" "))
        has = () if m["has"] == "-" else tuple(m["has"].split(" "))
        bans = [()] * SIZE
        nxt = 0
        for b in re.finditer(r" \| spot ([1-5]) not ([a-z](?: [a-z])*)", m["bans"]):
            i = int(b[1]) - 1
            letters = tuple(b[2].split(" "))
            if i < nxt or fixed[i] or len(set(letters)) != len(letters):
                raise _not_notes(text)
            nxt = i + 1
            bans[i] = letters
        only = tuple((o[2], int(o[1])) for o in re.finditer(r" \| only ([1-9]) ([a-z])", m["only"]))
        out = () if m["out"] == "-" else tuple(m["out"].split(" "))
        if len(set(out)) != len(out) or len({c for c, _ in only}) != len(only):
            raise _not_notes(text)
        return {"wording": "notes", "words": words, "fixed": fixed, "has": has, "bans": tuple(bans),
                "only": only, "out": out}
    m = _REGEX_TEXT.fullmatch(text)
    if m:
        words = tuple(m["words"].split(" ")) if m["words"] else None
        spots = list(_REGEX_SPOT.finditer(m["spots"]))
        fixed = tuple(s[0] if s[0] != "." and not s[1] else None for s in spots)
        classes = []
        for s in spots:
            letters = s[1] or ""
            if list(letters) != sorted(set(letters)):
                raise _not_notes(text)
            classes.append(set(letters))
        has = tuple(m["has"].split(" ")) if m["has"] else ()
        only = tuple((o[2], int(o[1])) for o in re.finditer(r" only ([1-9]) ([a-z])", m["only"]))
        if len({c for c, _ in only}) != len(only):
            raise _not_notes(text)
        opens = [i for i in range(SIZE) if fixed[i] is None]
        common = set.intersection(*[classes[i] for i in opens]) if opens else set()
        needed = {c for c in fixed if c} | set(has) | {c for c, _ in only}
        out = tuple(sorted(common - needed))
        bans = tuple(tuple(sorted(classes[i] - set(out))) for i in range(SIZE))
        return {"wording": "regex", "words": words, "fixed": fixed, "has": has, "bans": bans,
                "only": only, "out": out}
    raise _not_notes(text)


def _needed(parsed):
    need = Counter(c for c in parsed["fixed"] if c)
    need.update(parsed["has"])
    return need


def _fits_notes(word, parsed, need):
    fixed, bans = parsed["fixed"], parsed["bans"]
    for i in range(SIZE):
        if (fixed[i] and word[i] != fixed[i]) or word[i] in bans[i]:
            return False
    for c in parsed["out"]:
        if c in word:
            return False
    for c, n in need.items():
        if word.count(c) < n:
            return False
    for c, n in parsed["only"]:
        if word.count(c) != n:
            return False
    return True


def fits_notes(word, parsed):
    """True when word fits the parsed notes. For training labels, scoring and tests only."""
    if not (isinstance(word, str) and len(word) == SIZE and all(c in LETTERS for c in word)):
        return False
    return _fits_notes(word, parsed, _needed(parsed))


def obeys_notes(word, parsed):
    """The three rules a Proposer answer is scored on: {"fixed", "has", "bans"}, each True or False."""
    return {
        "fixed": all(not c or word[i] == c for i, c in enumerate(parsed["fixed"])),
        "has": all(word.count(c) >= n for c, n in _needed(parsed).items()),
        "bans": all(word[i] not in parsed["bans"][i] for i in range(SIZE)),
    }


def fitting_by_notes(parsed, lexicon):
    """The words of a make_rows.Lexicon (or any object with words, at, has) that fit the notes, in list order.

    The letter indexes only narrow the search; fits_notes makes the call.
    """
    musts = [lexicon.at[i][c] for i, c in enumerate(parsed["fixed"]) if c]
    musts += [lexicon.has[c] for c in sorted(set(parsed["has"]) | {c for c, _ in parsed["only"]})]
    keep = set.intersection(*sorted(musts, key=len)) if musts else set(range(len(lexicon.words)))
    for i in range(SIZE):
        for b in parsed["bans"][i]:
            keep = keep - lexicon.at[i][b]
    for c in parsed["out"]:
        keep = keep - lexicon.has[c]
    need = _needed(parsed)
    return [w for w in (lexicon.words[n] for n in sorted(keep))
            if isinstance(w, str) and len(w) == SIZE and all(c in LETTERS for c in w)
            and _fits_notes(w, parsed, need)]


def repair_pattern(parsed, word):
    """The fixed letters, plus each needed letter where word has it in an allowed open spot.

    Left to right: an open spot takes word's letter when the notes still need
    a copy of it (in has) and do not ban it there. A tuple of five letters or None.
    """
    pattern = list(parsed["fixed"])
    need = Counter(parsed["has"])
    for i, c in enumerate(word):
        if not pattern[i] and need[c] > 0 and c not in parsed["bans"][i] and c not in parsed["out"]:
            pattern[i] = c
            need[c] -= 1
    return tuple(pattern)


def render_proposer(notes_text, tried, fix=None):
    """The Proposer's input: the notes, then " | fix <w> <w spelled>" on a repair, then " | tried ..." or " | tried -"."""
    text = notes_text
    if fix is not None:
        text += f" | fix {fix} {spell(fix, 'spaced')}"
    return text + " | tried " + (" ".join(tried) if tried else "-")


_PROPOSER_TEXT = re.compile(r"(?P<notes>.+?)(?: \| fix (?P<fix>[a-z]{5}) (?P<spelled>[a-z](?: [a-z]){4}))?"
                            r" \| tried (?P<tried>-|" + _WORDS + r")")


def parse_proposer(text):
    """(notes text, fix word or None, tried list) from a Proposer input; ValueError otherwise."""
    m = _PROPOSER_TEXT.fullmatch(text) if isinstance(text, str) else None
    if not m or (m["fix"] and spell(m["fix"], "spaced") != m["spelled"]):
        raise ValueError(f"not a proposer input: {text!r}")
    return m["notes"], m["fix"], ([] if m["tried"] == "-" else m["tried"].split(" "))


def split_words(text):
    """The five-letter words of an answer, in order, repeats dropped: split on spaces, keep [a-z]{5} pieces."""
    if not isinstance(text, str):
        return []
    return list(dict.fromkeys(w for w in text.split(" ") if re.fullmatch(r"[a-z]{5}", w)))


# Spelled answers: the player or the Proposer writes each word one letter at a time.
#
# A model writes a plain word as one or two whole tokens, so it cannot see the
# letters it is writing. A spelled answer puts one space between the letters,
# so each letter is its own token: one word is "g l o b e", a list is
# "g l o b e, s l o p e" (a comma and a space between words). A spelled format
# is a player or Proposer format with "-spelled" after its name: the same
# input and the same target words, written this way. Code turns a spelled
# answer back into plain words by taking the spaces out of each word
# (unspell), then goes on as with the plain answer.

SPELLED = "spelled"
PLAYER_SPELLED_FORMATS = tuple(f"{f}-{SPELLED}" for f in FORMATS)
PROPOSER_SPELLED_FORMATS = tuple(f"{f}-{SPELLED}" for f in PROPOSER_FORMATS)
SPELLED_WORD = r"[a-z](?: [a-z]){4}"
_SPELLED_WORD = re.compile(SPELLED_WORD)
_SPELLED_TEXT = re.compile(SPELLED_WORD + r"(?:, " + SPELLED_WORD + r")*")


def spelled_base(fmt):
    """(the format a spelled format is built on, True) for a name ending in -spelled; else (fmt, False).

    Only the name is read: "notes-list-random-spelled" gives
    ("notes-list-random", True). Whether the base is a known format is for
    the caller to check.
    """
    suffix = "-" + SPELLED
    if isinstance(fmt, str) and fmt.endswith(suffix):
        return fmt[: -len(suffix)], True
    return fmt, False


def spell_words(words):
    """Words written spelled: "g l o b e" for one word, "g l o b e, s l o p e" for two."""
    if not words:
        raise ValueError("a spelled answer has at least one word")
    return ", ".join(spell(w, "spaced") for w in words)


def parse_spelled(text):
    """The words of a spelled answer, in order; ValueError for any text not exactly in the spelled shape."""
    if not isinstance(text, str) or not _SPELLED_TEXT.fullmatch(text):
        raise ValueError(f"not a spelled answer: {text!r}")
    return [w.replace(" ", "") for w in text.split(", ")]


def unspell(text):
    """A spelled answer as plain words, one space between them: "g l o b e, s l o p e" gives "globe slope".

    A fixed text step with no game knowledge: split on ", ", and write each
    piece that is one spelled word (five letters a-z, one space between them)
    without its spaces. Other pieces are dropped, as split_words drops the
    pieces of a plain answer that are not five letters. Anything that is not
    a string is given back as it is.
    """
    if not isinstance(text, str):
        return text
    return " ".join(p.replace(" ", "") for p in text.split(", ") if _SPELLED_WORD.fullmatch(p))


# The rules text each split Model gets.

_EXAMPLE_TRIED = ["alone", "whole"]
_EXAMPLE_ANSWER = {"list-random": "globe slope close elope", "list-az": "close elope globe slope",
                   "one-random": "globe", "one-solver": "slope"}


def _how_notes(wording, words):
    if wording == "notes":
        return [
            "Notes are parts joined by \" | \", in this order:",
            *(["the guesses, oldest first;"] if words else []),
            "the five spots: the letter marked 2 there, or _;",
            "has, then each letter the word needs that is not in a spot yet, once per copy (has - for none);",
            "spot N not, then the letters of the word that cannot be in open spot N (only spots that have some);",
            "only N x, for each letter marked 0 beside copies marked 2 or 1: the word has exactly N copies of x;",
            "out, then the letters not in the word (out - for none).",
            "Inside a part, letters go in the order they first appear on the board.",
        ]
    return [
        ("Notes: the guesses, oldest first, then \" | \", then ^, one item per spot, and $." if words
         else "Notes: ^, one item per spot, and $.")
        + " An item is the letter marked 2 there; else [^...] with every "
        "letter that cannot be there (letters not in the word, and letters of the word ruled out of that spot); "
        "else . when any letter can be there.",
        "Then has and each letter the word needs that is not in a spot yet, once per copy, if any.",
        "Then only N x for each letter marked 0 beside copies marked 2 or 1: the word has exactly N copies of x.",
        "Letters go in a to z order.",
    ]


def _reader_instructions(fmt):
    board, wording, words = reader_format_parts(fmt)
    two, one, zero = SYMBOLS[board]
    return "\n".join([
        "Five-letter word game note taker. The input is a board: every guess so far, each letter with a mark:",
        f"{two} means the letter is in that spot.",
        f"{one} means the letter is in the word, in another spot.",
        f"{zero} means the letter is not in the word, or the word has no more copies of it than the copies "
        f"marked {two} or {one}.",
        f"{_BOARD_TEXT[board]} An empty board reads {EMPTY_BOARD}.",
        "Write notes that hold everything the board says: a word fits the notes exactly when it fits the board.",
        *_how_notes(wording, words),
        "Examples:",
        f"{render(EXAMPLE, board)} gives {notes(EXAMPLE, wording, words)}",
        f"{EMPTY_BOARD} gives {notes([], wording, words)}",
        "Write the notes only.",
    ])


def _proposer_instructions(fmt):
    wording, words, target = proposer_format_parts(fmt)
    spelled = spelled_base(fmt)[1]
    if wording == "notes":
        about = ("The notes are parts joined by \" | \": "
                 + ("the guesses so far; " if words else "")
                 + "the five spots, a known letter or _; has: letters the word also needs, once per copy; "
                 "spot N not: letters that cannot be in spot N; only N x: the word has exactly N copies of x; "
                 "out: letters not in the word. - means none.")
    else:
        about = ("The notes are "
                 + ("the guesses so far, \" | \", then " if words else "")
                 + "a pattern from ^ to $, one item per spot: a known letter, [^...] for letters that cannot "
                 "be there, or . for any letter; then has and letters the word also needs, once per copy; "
                 "then only N x when the word has exactly N copies of x.")
    if target.startswith("list"):
        between = ("each written with one space between its letters, a comma and a space between words"
                   if spelled else "one space between words")
        reply = (f"Reply with up to {PROPOSER_LIST} different common English words of five lowercase letters "
                 f"that fit the notes and were not tried, {between}"
                 + (", in a to z order: the first ones that fit." if target == "list-az" else "."))
    else:
        reply = ("Reply with one common English word of five lowercase letters that fits the notes and was not tried"
                 + (", written with one space between its letters." if spelled else "."))
    answer = _EXAMPLE_ANSWER[target]
    if spelled:
        answer = spell_words(answer.split(" "))
    first = notes(EXAMPLE, wording, words)
    return "\n".join([
        "Five-letter word game word finder. The input is notes about the secret word, then the words already tried.",
        about,
        "On a repair, fix comes next, with a rejected word written whole and spelled out: keep its letters that "
        "the notes still need, in the spots where it has them, and find words that fit with them there.",
        "Last comes tried and every word already rejected, or tried -. Never write a tried word.",
        reply,
        "Examples:",
        f"{render_proposer(first, [])} gives {answer}",
        f"{render_proposer(first, _EXAMPLE_TRIED, 'whole')} gives {answer}",
        "Write the words only." if target.startswith("list") else "Write the word only.",
    ])


READER_INSTRUCTIONS = {fmt: _reader_instructions(fmt) for fmt in READER_FORMATS}
PROPOSER_INSTRUCTIONS = {fmt: _proposer_instructions(fmt) for fmt in PROPOSER_FORMATS}

# The rules text of the spelled formats: the plain format's text, with the reply
# asking for the spelled answer and the example answers written that way.
PLAYER_SPELLED_INSTRUCTIONS = {f"{fmt}-{SPELLED}": _instructions(fmt, spelled=True) for fmt in FORMATS}
PROPOSER_SPELLED_INSTRUCTIONS = {fmt: _proposer_instructions(fmt) for fmt in PROPOSER_SPELLED_FORMATS}
