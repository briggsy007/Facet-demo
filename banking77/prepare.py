"""Download Banking77 from PolyAI's own repo and write it as JSONL.

    python -I prepare.py                      # data/train.jsonl, data/test.jsonl

Banking77 (PolyAI, CC BY 4.0) is 13,083 online-banking messages, each
labeled with one of 77 intents. The source CSVs are pinned to one commit and
checked against their SHA-256, so a changed upstream file stops the run.

Every row is written as {"id", "input", "output"}: input is the message with
surrounding whitespace removed, output is the intent name exactly as the
dataset spells it (for example "card_arrival", and "Refund_not_showing_up"
with its capital R).

Only the Python standard library is used. Downloads go to a new folder
under .cache/ next to this file and are read as data only.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
import pathlib
import sys
import tempfile
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
CACHE = HERE / ".cache"
OUT = HERE / "data"

# PolyAI-LDN/task-specific-datasets, the commit that added banking_data/.
SOURCE_COMMIT = "9d081458ff52e53cf7e848f414e6e9344e4e6696"
SOURCE_URL = (
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
    f"{SOURCE_COMMIT}/banking_data/"
)
SOURCE_FILES = {
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
}
EXPECTED = {"train": 10003, "test": 3080, "intents": 77}

USER_AGENT = "banking77-prepare/1.0"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download(dest: pathlib.Path) -> None:
    for name, want in SOURCE_FILES.items():
        req = urllib.request.Request(SOURCE_URL + name, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        got = sha256(data)
        if got != want:
            raise SystemExit(f"{name}: sha256 {got}, expected {want}; upstream changed")
        (dest / name).write_bytes(data)
        print(f"downloaded {name}: {len(data)} bytes, sha256 {got}")


def read_split(src: pathlib.Path, name: str) -> list[tuple[str, str]]:
    data = (src / name).read_bytes()
    if sha256(data) != SOURCE_FILES[name]:
        raise SystemExit(f"{src / name}: sha256 does not match the pinned file")
    reader = csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""))
    if reader.fieldnames != ["text", "category"]:
        raise SystemExit(f"{name}: unexpected columns {reader.fieldnames}")
    return [(r["text"], r["category"]) for r in reader]


def write_jsonl(path: pathlib.Path, rows: list[dict]) -> str:
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_bytes(body.encode("utf-8"))
    return sha256(body.encode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--source-dir",
        type=pathlib.Path,
        help="a folder that already holds the pinned train.csv and test.csv",
    )
    args = ap.parse_args()

    if args.source_dir:
        src = args.source_dir
    else:
        CACHE.mkdir(exist_ok=True)
        src = pathlib.Path(tempfile.mkdtemp(prefix="polyai-banking77-", dir=CACHE))
        download(src)

    train = read_split(src, "train.csv")
    test = read_split(src, "test.csv")
    OUT.mkdir(exist_ok=True)

    labels = {lab for _, lab in train} | {lab for _, lab in test}
    for name, rows in (("train", train), ("test", test)):
        recs = [
            {"id": f"{name}-{i:05d}", "input": text.strip(), "output": label}
            for i, (text, label) in enumerate(rows)
        ]
        digest = write_jsonl(OUT / f"{name}.jsonl", recs)
        per = collections.Counter(label for _, label in rows)
        stripped = sum(1 for text, _ in rows if text != text.strip())
        print(
            f"{name}.jsonl: {len(recs)} rows, {len(per)} intents "
            f"(fewest {min(per.values())}, most {max(per.values())}), "
            f"{stripped} inputs had surrounding whitespace, sha256 {digest}"
        )

    train_texts = [t.strip() for t, _ in train]
    test_texts = [t.strip() for t, _ in test]
    dup_train = len(train_texts) - len(set(train_texts))
    dup_test = len(test_texts) - len(set(test_texts))
    cross = len(set(train_texts) & set(test_texts))
    print(
        f"intents across both splits: {len(labels)}; repeated inputs: "
        f"{dup_train} within train, {dup_test} within test, {cross} in both"
    )
    ok = (
        len(train) == EXPECTED["train"]
        and len(test) == EXPECTED["test"]
        and len(labels) == EXPECTED["intents"]
    )
    print("counts match the published 10,003 / 3,080 / 77:", "yes" if ok else "NO")
    if not ok:
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
