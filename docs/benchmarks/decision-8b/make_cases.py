"""THE LABELLED CASES of the decision benchmark, built the same every time from one pinned public dataset.

Source: LocalLLaMA/typed-decisions (Apache-2.0, synthetic), `all/test` at the revision below: 400 records, five typed
questions each (choice, yes/no, score), every answer labelled with a probability per option. The right option is the
most probable one, as in the dataset's own scorer.

  short   the record as it is (about 100-400 tokens with its question).
  long    the same record among others of its workflow, in a fixed shuffled order, until the state is about
          LONG_CHARS characters; the question names the record it is about. The label does not change, the reading does.

Writes three files: `accuracy.jsonl` (every short decision), `timing-short.jsonl` and `timing-long.jsonl` (PER_TYPE
decisions of each question type). Needs pyarrow, to read the dataset's parquet file:

    python make_cases.py <test.parquet> <out dir>
"""
import hashlib
import json
import random
import sys
from pathlib import Path

REVISION = "267985c06b65aaebae17b65a277b276fb58a80ab"
SHA256 = "4f294f218ea1da27f3efef936359389c62ea4d3973a41457732990f1d31b647c"
PER_TYPE = 50
LONG_CHARS = 32_000
SEED = 970


def decisions(rows):
    for row in rows:
        state, questions, gold = (json.loads(row[k]) for k in ("state", "questions", "gold"))
        for qid, q in questions.items():
            probs = gold[qid]["probabilities"]
            yield {"id": f"{row['id']}/{qid}", "record": row["id"], "workflow": row["workflow"], "evidence": "short",
                   "state": state, "question": q, "gold": max(probs, key=probs.get)}


def lengthen(case, rows, rng):
    """`case` with its record put among others of the same workflow."""
    others = [r for r in rows if r["workflow"] == case["workflow"] and r["id"] != case["record"]]
    rng.shuffle(others)
    records, size = [{"record_id": case["record"], "record": case["state"]}], 0
    for other in others:
        if size >= LONG_CHARS:
            break
        records.append({"record_id": other["id"], "record": json.loads(other["state"])})
        size += len(other["state"])
    rng.shuffle(records)
    about = f"Answer only about the record whose record_id is {case['record']}. "
    return {**case, "evidence": "long", "state": {"records": records},
            "question": {**case["question"], "instructions": about + case["question"]["instructions"]}}


def main():
    import pyarrow.parquet as pq
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    found = hashlib.sha256(source.read_bytes()).hexdigest()
    if found != SHA256:
        sys.exit(f"{source} is not the pinned test split (sha256 {found}, expected {SHA256})")
    rows = pq.read_table(source).to_pylist()
    every = list(decisions(rows))
    rng = random.Random(SEED)
    timing = [c for kind in ("choice", "noul", "score")
              for c in rng.sample([c for c in every if c["question"]["type"] == kind], PER_TYPE)]
    rng.shuffle(timing)
    out.mkdir(parents=True, exist_ok=True)
    for name, cases in (("accuracy", every), ("timing-short", timing),
                        ("timing-long", [lengthen(c, rows, rng) for c in timing])):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(c, sort_keys=True) + "\n" for c in cases))
        print(name, len(cases), "decisions")


if __name__ == "__main__":
    main()
