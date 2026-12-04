"""Score Banking77 predictions by exact intent match.

    python -I score.py data/test.jsonl predictions.jsonl
    python -I score.py your-rows.jsonl predictions.jsonl --split hidden

References are JSONL rows with "id" and "output" (the intent), and
optionally "split"; --split keeps only the rows with that split. Predictions
are JSONL rows with "id" and "output", the model's answer.

A prediction is right only when its output is a string equal to the
reference intent once case and surrounding whitespace are ignored. Anything
else is wrong: a missing prediction, an output that is not a string, a line
that is not a JSON object with an id, or an id predicted more than once.
Every reference row counts in the denominator.

Prints one JSON object: scored, correct, accuracy, and counts of missing,
malformed and extra (predicted ids with no reference) rows.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Iterable


def normalize(label: str) -> str:
    return label.strip().casefold()


def is_correct(prediction: Any, reference: str) -> bool:
    return isinstance(prediction, str) and normalize(prediction) == normalize(reference)


def parse_predictions(lines: Iterable[str]) -> tuple[dict[str, Any], set[str], int]:
    """Predictions by id, the ids given more than once, and how many lines
    could not be read as a JSON object with a string or integer id."""
    preds: dict[str, Any] = {}
    dupes: set[str] = set()
    unreadable = 0
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            unreadable += 1
            continue
        if not isinstance(row, dict) or not isinstance(row.get("id"), (str, int)) or isinstance(row.get("id"), bool):
            unreadable += 1
            continue
        key = str(row["id"])
        if key in preds:
            dupes.add(key)
        preds[key] = row.get("output")
    return preds, dupes, unreadable


def score(references: list[dict], prediction_lines: Iterable[str]) -> dict:
    preds, dupes, unreadable = parse_predictions(prediction_lines)
    ref_ids = {str(r["id"]) for r in references}
    if len(ref_ids) != len(references):
        raise ValueError("reference ids are not unique")
    correct = missing = malformed = 0
    for r in references:
        key = str(r["id"])
        if key not in preds:
            missing += 1
        elif key in dupes or not isinstance(preds[key], str):
            malformed += 1
        elif is_correct(preds[key], r["output"]):
            correct += 1
    n = len(references)
    return {
        "scored": n,
        "correct": correct,
        "accuracy": round(correct / n, 4) if n else None,
        "missing": missing,
        "malformed": malformed,
        "unreadable_lines": unreadable,
        "extra": len(set(preds) - ref_ids),
    }


def load_references(path: str, split: str | None) -> list[dict]:
    # utf-8-sig: a byte-order mark (as Windows tools often write) is an
    # encoding marker, not part of the first row.
    with open(path, encoding="utf-8-sig") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if split:
        rows = [r for r in rows if r.get("split") == split]
    for r in rows:
        if not isinstance(r.get("output"), str):
            raise ValueError(f"reference {r.get('id')!r} has no string output")
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score Banking77 predictions by exact intent match.")
    ap.add_argument("references")
    ap.add_argument("predictions")
    ap.add_argument("--split", help="score only reference rows with this split, e.g. hidden")
    args = ap.parse_args(argv)
    refs = load_references(args.references, args.split)
    if not refs:
        raise SystemExit("no reference rows to score")
    with open(args.predictions, encoding="utf-8-sig") as f:
        result = score(refs, f)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
