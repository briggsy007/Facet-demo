"""Score MASSIVE predictions the way the essay counts them.

  python -I massive/score.py predictions.jsonl
  python -I massive/score.py predictions.jsonl --test massive/data/test.jsonl \
      --dropped massive/data/dropped_test_ids.json
  python -I massive/score.py predictions.jsonl --all     # score all 2,974 rows

predictions.jsonl has one {"id", "output"} object per line. output is the
model's answer: the JSON text it returned (a string), or the parsed object.

What counts (essay, "How we kept it fair"):
  intent right         the predicted intent is the reference intent.
  slots exactly right  the predicted slots are the reference slots: same
                       number, and each slot's type and words match exactly,
                       ignoring case and spacing.
  fully right          intent right and slots exactly right.

Ignoring case and spacing means both sides are lowercased, trimmed, and every
run of whitespace becomes one space before they are compared ("Five  AM" ==
"five am"); nothing else is normalized: punctuation, articles and
prepositions all count. Intents are compared the same way.

Slot order: the model card defines the output as each slot "in order", and the
essay's instructions say slots go "in the order it appears", so the headline
counts are the stricter reading, where order matters. The order-free counts
(the same slots as a multiset) are printed beside them.

A prediction that is missing, is not valid JSON, is not an object, or has no
string intent is wrong on everything. One whose intent is a string but whose
slots are missing or malformed can still be intent right. The scorer never
raises on a bad prediction line: bad lines are counted and skipped. If an id
appears more than once, the first line is used.

Standard library only.
"""

import argparse
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TEST = os.path.join(HERE, "data", "test.jsonl")
DEFAULT_DROPPED = os.path.join(HERE, "data", "dropped_test_ids.json")


def norm(s):
    """Lowercase, trim, and collapse whitespace."""
    return " ".join(s.lower().split())


def parse_answer(output):
    """(intent, slots) from one answer; either part None when unusable.

    output is a JSON string or an already-parsed object. slots is a list of
    (type, value) pairs, normalized, in the order given.
    """
    obj = output
    if isinstance(output, (str, bytes)):
        try:
            obj = json.loads(output)
        except (ValueError, TypeError, RecursionError):
            return None, None
    if not isinstance(obj, dict):
        return None, None
    intent = obj.get("intent")
    intent = norm(intent) if isinstance(intent, str) else None
    if intent is None:
        return None, None
    raw = obj.get("slots")
    if not isinstance(raw, list):
        return intent, None
    slots = []
    for s in raw:
        if not isinstance(s, dict):
            return intent, None
        t, v = s.get("type"), s.get("value")
        if not isinstance(t, str) or not isinstance(v, str):
            return intent, None
        slots.append((norm(t), norm(v)))
    return intent, slots


def score_row(reference, prediction):
    """Scores one row: a dict of booleans. prediction None means missing."""
    ref_intent, ref_slots = parse_answer(reference)
    if ref_intent is None or ref_slots is None:
        raise ValueError(f"reference is not a valid answer: {reference!r}")
    if prediction is None:
        intent, slots = None, None
    else:
        intent, slots = parse_answer(prediction)
    intent_ok = intent is not None and intent == ref_intent
    ordered = slots is not None and slots == ref_slots
    unordered = slots is not None and Counter(slots) == Counter(ref_slots)
    return {
        "valid": intent is not None and slots is not None,
        "intent": intent_ok,
        "slots": ordered,
        "full": intent_ok and ordered,
        "slots_any_order": unordered,
        "full_any_order": intent_ok and unordered,
    }


def read_jsonl(path):
    # utf-8-sig: a file saved with a byte order mark reads the same.
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_predictions(path):
    """{id: output} from a predictions file, and how many lines were bad."""
    preds, bad, repeated = {}, 0, 0
    # utf-8-sig: a byte order mark (as some Windows tools write) would
    # otherwise make the first line bad JSON and lose its prediction.
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (ValueError, RecursionError):
                bad += 1
                continue
            if not isinstance(row, dict) or "id" not in row or "output" not in row:
                bad += 1
                continue
            key = str(row["id"])
            if key in preds:
                repeated += 1
                continue
            preds[key] = row["output"]
    return preds, bad, repeated


def score(references, predictions, dropped=()):
    """Totals over the reference rows whose id is not in dropped."""
    dropped = set(dropped)
    keys = ("full", "intent", "slots", "full_any_order", "slots_any_order")
    totals = dict.fromkeys(keys, 0)
    totals.update(rows=0, missing=0, invalid=0)
    for ref in references:
        if ref["id"] in dropped:
            continue
        totals["rows"] += 1
        present = ref["id"] in predictions
        pred = predictions.get(ref["id"])
        if not present:
            totals["missing"] += 1
        r = score_row(ref["output"], pred)
        if present and not r["valid"]:
            totals["invalid"] += 1
        for k in keys:
            totals[k] += r[k]
    return totals


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("predictions")
    ap.add_argument("--test", default=DEFAULT_TEST)
    ap.add_argument("--dropped", default=DEFAULT_DROPPED)
    ap.add_argument("--all", action="store_true", help="score every test row, setting none aside")
    ap.add_argument("--json", action="store_true", help="print the totals as JSON")
    args = ap.parse_args(argv)

    refs = read_jsonl(args.test)
    dropped = []
    if not args.all:
        with open(args.dropped, encoding="utf-8") as f:
            dropped = [d["id"] for d in json.load(f)["dropped"]]
    preds, bad, repeated = read_predictions(args.predictions)
    known = {r["id"] for r in refs}
    t = score(refs, preds, dropped)
    t["bad_lines"], t["repeated_ids"] = bad, repeated
    t["unknown_ids"] = sum(1 for k in preds if k not in known)

    if args.json:
        print(json.dumps(t, indent=2))
        return 0
    n = t["rows"]
    pct = lambda k: f"{t[k]:>5} of {n}  ({100 * t[k] / n:.1f}%)" if n else "-"
    print(f"scored rows:          {n}  ({len(dropped)} set aside)")
    print(f"fully right:          {pct('full')}")
    print(f"intent right:         {pct('intent')}")
    print(f"slots exactly right:  {pct('slots')}")
    print(f"  order-free: fully right {t['full_any_order']}, slots right {t['slots_any_order']}")
    print(f"missing predictions {t['missing']}, malformed answers {t['invalid']}, "
          f"bad lines {bad}, repeated ids {repeated}, unknown ids {t['unknown_ids']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
