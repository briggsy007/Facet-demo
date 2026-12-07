"""Rebuild the five-letter word lists from their two public-domain sources.

    python -I fiveletter/words/prepare.py           # rewrite the lists
    python -I fiveletter/words/prepare.py --check   # fail if a list differs

Sources, each pinned by sha256:

- ENABLE (public domain), as Peter Norvig's copy enable1.txt.
  valid.txt is every line of it that is five letters a to z.
- 12dicts 6.0.2 by Alan Beale (public domain), the file American/3esl.txt
  inside the zip. Its five-letter a-z words that are also in valid.txt
  are the pool candidates.

pool.txt is the candidates minus plain inflections (the rules are in
inflected() below), minus every word whose sha256 is in hold.sha256, minus
the words in drop.txt. keep.txt lists the few words the inflection rules
would wrongly take out. answers_a.txt, answers_v.txt and answers_b.txt split
pool.txt by a fixed hash of each word.

Downloads go to .cache/ next to this file and are read as data only. When
the cache holds files with the pinned sha256, nothing is downloaded, so the
script works offline. Only the Python standard library is used.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import pathlib
import re
import sys
import urllib.request
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
CACHE = HERE / ".cache"

ENABLE_URL = "https://norvig.com/ngrams/enable1.txt"
ENABLE_FILE = "enable1.txt"
ENABLE_SHA256 = "61ba1392a5b6199dd161fae7b483cd262fb8a88c0d49bd2c9ecb6753e755697f"

DICTS_URL = "http://downloads.sourceforge.net/wordlist/12dicts-6.0.2.zip"
DICTS_FILE = "12dicts-6.0.2.zip"
DICTS_SHA256 = "64ac1d35acb66b550c7ebc56e080b62e0bad8f5984d72059dc2e05ac48780e52"
ESL_MEMBER = "American/3esl.txt"
ESL_SHA256 = "eb70e6169534511caff9e06971b3fa71981a83f0355b29532b710ea5a9df253b"

SPLIT_SALT = "fiveletter-split-v1:"
EXPECTED_VALID = 8636

USER_AGENT = "fiveletter-prepare/1.0"
FIVE = re.compile(r"[a-z]{5}")
DIGEST = re.compile(r"[0-9a-f]{64}")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch(url: str, name: str, want: str) -> bytes:
    """Return the pinned file, from the cache if it is there, else downloaded."""
    path = CACHE / name
    if path.exists():
        data = path.read_bytes()
        if sha256(data) == want:
            return data
        print(f"{path}: sha256 does not match the pin; downloading again")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    got = sha256(data)
    if got != want:
        raise SystemExit(f"{url}: sha256 {got}, expected {want}; upstream changed")
    CACHE.mkdir(exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)
    print(f"downloaded {name}: {len(data)} bytes, sha256 {got}")
    return data


def lines(data: bytes) -> list[str]:
    return data.decode("ascii").splitlines()


def read_listed(name: str) -> dict[str, str]:
    """Read a hand-kept list: one word per line, then '#' and the reason."""
    out: dict[str, str] = {}
    words = []
    for n, raw in enumerate((HERE / name).read_text("utf-8").split("\n"), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        word, sep, reason = line.partition("#")
        word = word.strip()
        if not FIVE.fullmatch(word) or not sep or not reason.strip():
            raise SystemExit(f"{name}:{n}: want 'word  # reason', got {raw!r}")
        if word in out:
            raise SystemExit(f"{name}:{n}: {word} is listed twice")
        out[word] = reason.strip()
        words.append(word)
    if words != sorted(words):
        raise SystemExit(f"{name}: words are not sorted")
    return out


def read_hold() -> set[str]:
    digests = []
    for n, raw in enumerate((HERE / "hold.sha256").read_text("utf-8").split("\n"), 1):
        if not raw or raw.startswith("#"):
            continue
        if not DIGEST.fullmatch(raw):
            raise SystemExit(f"hold.sha256:{n}: not a sha256 hex digest: {raw!r}")
        digests.append(raw)
    if digests != sorted(set(digests)):
        raise SystemExit("hold.sha256: digests are not sorted and unique")
    return set(digests)


def inflected(word: str, enable: set[str]) -> str | None:
    """Name the rule that marks word as a plain inflection, or None.

    Each rule asks for the shorter form to be a word of ENABLE (any length):
      s:   ends in s but not ss, and the word without the s is a word
           (books -> book, needs -> need);
      es:  ends in es, and the word without the es is a word (ashes -> ash);
      ies: ends in ies, and the word with y in place of ies is a word
           (fries -> fry);
      ves: ends in ves, and the word with f or fe in place of ves is a word
           (elves -> elf).
    Words ending in ed are never taken out: no rule found that keeps base
    words such as greed, tweed and moped.
    """
    if word.endswith("s") and not word.endswith("ss") and word[:-1] in enable:
        return "s"
    if word.endswith("es") and word[:-2] in enable:
        return "es"
    if word.endswith("ies") and word[:-3] + "y" in enable:
        return "ies"
    if word.endswith("ves") and (word[:-3] + "f" in enable or word[:-3] + "fe" in enable):
        return "ves"
    return None


def split_of(word: str) -> str:
    n = int(sha256((SPLIT_SALT + word).encode("ascii")), 16) % 10
    return "b" if n < 2 else "v" if n == 2 else "a"


def build() -> tuple[dict[str, list[str]], dict[str, object]]:
    enable_data = fetch(ENABLE_URL, ENABLE_FILE, ENABLE_SHA256)
    dicts_data = fetch(DICTS_URL, DICTS_FILE, DICTS_SHA256)
    with zipfile.ZipFile(io.BytesIO(dicts_data)) as z:
        esl_data = z.read(ESL_MEMBER)
    if sha256(esl_data) != ESL_SHA256:
        raise SystemExit(f"{ESL_MEMBER}: sha256 does not match the pin")

    enable = set(lines(enable_data))
    valid = sorted(w for w in enable if FIVE.fullmatch(w))
    if len(valid) != EXPECTED_VALID:
        raise SystemExit(f"valid.txt: {len(valid)} words, expected {EXPECTED_VALID}")
    valid_set = set(valid)

    esl5 = {w for w in lines(esl_data) if FIVE.fullmatch(w)}
    candidates = sorted(esl5 & valid_set)

    keep = read_listed("keep.txt")
    drop = read_listed("drop.txt")
    hold = read_hold()

    rules: dict[str, list[str]] = {}
    after_rules = []
    for w in candidates:
        rule = inflected(w, enable)
        if rule and w not in keep:
            rules.setdefault(rule, []).append(w)
        else:
            after_rules.append(w)
    for w in keep:
        if w not in candidates or inflected(w, enable) is None:
            raise SystemExit(f"keep.txt: {w} is not a candidate an inflection rule takes out")

    held = [w for w in after_rules if sha256(w.encode("ascii")) in hold]
    after_hold = [w for w in after_rules if sha256(w.encode("ascii")) not in hold]
    for w in drop:
        if w not in after_hold:
            raise SystemExit(f"drop.txt: {w} is not in the pool before hand drops")
    pool = [w for w in after_hold if w not in drop]

    lists = {
        "valid.txt": valid,
        "pool.txt": pool,
        "answers_a.txt": [w for w in pool if split_of(w) == "a"],
        "answers_v.txt": [w for w in pool if split_of(w) == "v"],
        "answers_b.txt": [w for w in pool if split_of(w) == "b"],
    }
    stats = {
        "3esl five-letter a-z": len(esl5),
        "candidates (also in valid.txt)": len(candidates),
        "not in valid.txt": sorted(esl5 - valid_set),
        "inflections taken out": {k: len(v) for k, v in sorted(rules.items())},
        "kept by keep.txt": len(keep),
        "held (hold.sha256 digests)": len(hold),
        "held among candidates": sum(1 for w in candidates if sha256(w.encode("ascii")) in hold),
        "held among candidates left after the rules": len(held),
        "dropped by drop.txt": len(drop),
        "valid held": sum(1 for w in valid if sha256(w.encode("ascii")) in hold),
    }
    return lists, stats


def render(words: list[str]) -> bytes:
    return "".join(w + "\n" for w in words).encode("ascii")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--check",
        action="store_true",
        help="rebuild in memory and fail if any committed list differs",
    )
    args = ap.parse_args()

    lists, stats = build()
    for k, v in stats.items():
        print(f"{k}: {v}")

    bad = []
    for name, words in lists.items():
        body = render(words)
        path = HERE / name
        if args.check:
            same = path.exists() and path.read_bytes() == body
            print(f"{name}: {len(words)} words, sha256 {sha256(body)}, {'same' if same else 'DIFFERS'}")
            if not same:
                bad.append(name)
        else:
            path.write_bytes(body)
            print(f"{name}: {len(words)} words, sha256 {sha256(body)}")
    if bad:
        print("differs from the rebuild:", ", ".join(bad))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
