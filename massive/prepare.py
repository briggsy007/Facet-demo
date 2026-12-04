"""Download MASSIVE 1.1 and write its en-US splits as JSONL.

Each row written is {"id", "input", "output"}:
  id     MASSIVE's own row id (a string, unique within a locale)
  input  the command as MASSIVE gives it (utt)
  output a JSON string {"intent": ..., "slots": [{"type": ..., "value": ...}, ...]}
         with the slots taken from annot_utt in the order they appear and
         their values copied word for word.

The output string is written exactly as the model card's example:
  {"intent": "alarm_set", "slots": [{"type": "time", "value": "five am"}, {"type": "date", "value": "this week"}]}

Usage:
  python -I massive/prepare.py

Standard library only. The tarball is cached in massive/.cache/massive-1.1/
(git-ignored) and read in place: only the en-US member is opened and nothing
is extracted.
"""

import hashlib
import json
import os
import re
import sys
import tarfile
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
URL = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
CACHE = os.path.join(HERE, ".cache", "massive-1.1")
TARBALL = os.path.join(CACHE, "amazon-massive-dataset-1.1.tar.gz")
# The sha256 of the tarball as downloaded on 2026-12-04. A different file
# (changed upstream, corrupted or tampered with) stops the run rather than
# silently giving different rows.
SHA256 = "4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577"
OUT = os.path.join(HERE, "data")
LOCALE = "en-US"
SPLITS = {"train": "train.jsonl", "dev": "dev.jsonl", "test": "test.jsonl"}

# One annotated span: "[type : words]". The type is a MASSIVE slot name; the
# words run to the closing bracket.
SPAN = re.compile(r"\[\s*([A-Za-z_]+)\s*:\s*(.*?)\s*\]")


def download():
    if os.path.exists(TARBALL):
        return
    os.makedirs(CACHE, exist_ok=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "massive-prepare/1.0"})
    tmp = TARBALL + ".part"
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, TARBALL)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_slots(annot_utt):
    """The slots in annot_utt, in order, as [{"type", "value"}]."""
    return [{"type": t, "value": v} for t, v in SPAN.findall(annot_utt)]


def output_of(intent, slots):
    # json.dumps' default separators give ", " and ": ", as on the model card.
    return json.dumps({"intent": intent, "slots": slots}, ensure_ascii=False)


def read_locale(tar_path, locale):
    with tarfile.open(tar_path, "r:gz") as tar:
        member = next(
            (m for m in tar.getmembers() if m.isfile() and m.name.endswith("/" + locale + ".jsonl")),
            None,
        )
        if member is None:
            raise SystemExit(f"no {locale}.jsonl in {tar_path}")
        f = tar.extractfile(member)
        return member.name, [json.loads(line) for line in f.read().decode("utf-8").splitlines() if line.strip()]


def main():
    download()
    digest = sha256(TARBALL)
    print(f"tarball {os.path.basename(TARBALL)} sha256 {digest}")
    if digest != SHA256:
        raise SystemExit(f"sha256 mismatch: expected {SHA256}; delete {os.path.relpath(TARBALL, HERE)} "
                         "to download again, or check whether Amazon changed the release")
    name, rows = read_locale(TARBALL, LOCALE)
    print(f"read {len(rows)} rows from {name}")

    out = {p: [] for p in SPLITS}
    intents = {p: set() for p in SPLITS}
    not_in_utt = 0
    ids = set()
    for r in rows:
        part = r["partition"]
        if part not in SPLITS:
            raise SystemExit(f"unknown partition {part!r} on row {r['id']}")
        if r["id"] in ids:
            raise SystemExit(f"duplicate id {r['id']}")
        ids.add(r["id"])
        slots = parse_slots(r["annot_utt"])
        # The annotated text with its brackets taken out should be the
        # command; each value should be words of it.
        for s in slots:
            if s["value"] not in r["utt"]:
                not_in_utt += 1
        out[part].append({"id": r["id"], "input": r["utt"], "output": output_of(r["intent"], slots)})
        intents[part].add(r["intent"])

    os.makedirs(OUT, exist_ok=True)
    for part, fname in SPLITS.items():
        path = os.path.join(OUT, fname)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for row in out[part]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{part}: {len(out[part])} rows, {len(intents[part])} intents -> data/{fname}")
    print(f"intents across all splits: {len(set().union(*intents.values()))}")
    print(f"slot values not found word for word in their command: {not_in_utt}")

    write_dropped(out)
    write_facet_uploads(out)


def write_dropped(out):
    """data/dropped_test_ids.json: the test rows set aside before scoring.

    The essay scores 2,970 of the 2,974 test commands, "after setting aside
    4 commands that appear twice". In MASSIVE 1.1 en-US exactly 4 commands
    appear twice within the test split (same words, same intent, same
    slots), so the rule is: a test command whose input is the same as an
    earlier test row's is dropped, and the first copy is kept. Readings
    that look across splits give other counts, printed here for the record.
    """
    test = out["test"]
    seen, dropped = {}, []
    for r in test:
        if r["input"] in seen:
            first = seen[r["input"]]
            dropped.append({"id": r["id"], "duplicate_of": first["id"], "input": r["input"],
                            "same_output": r["output"] == first["output"]})
        else:
            seen[r["input"]] = r
    other = set(r["input"] for p in ("train", "dev") for r in out[p])
    print(f"test commands repeated within test: {len(dropped)} -> scored {len(test) - len(dropped)}")
    print(f"  (other readings: test commands also in train or dev: {sum(r['input'] in other for r in test)})")
    path = os.path.join(OUT, "dropped_test_ids.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump({
            "rule": "A test command whose input is exactly the same as an earlier test row's input is set aside; "
                    "the first copy, by MASSIVE's file order, is kept and scored.",
            "test_rows": len(test),
            "scored_rows": len(test) - len(dropped),
            "dropped": dropped,
        }, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("  -> data/dropped_test_ids.json")


def write_facet_uploads(out):
    """The rows in the shape Facet's upload takes (create_upload, then
    add_upload_rows): one {"input", "output"} object per line, in the same
    order as train.jsonl and test.jsonl. Facet's row has no id field, so it
    is left out; row N of a file is row N of its source file.

    The eval upload holds all 2,974 test rows, as the essay gave them; the
    4 repeated commands are set aside at scoring (dropped_test_ids.json).
    """
    for part, fname in (("train", "facet_train_upload.jsonl"), ("test", "facet_eval_upload.jsonl")):
        path = os.path.join(OUT, fname)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for r in out[part]:
                f.write(json.dumps({"input": r["input"], "output": r["output"]}, ensure_ascii=False) + "\n")
        print(f"facet upload: {len(out[part])} rows, {os.path.getsize(path)} bytes -> data/{fname}")


if __name__ == "__main__":
    sys.exit(main())
