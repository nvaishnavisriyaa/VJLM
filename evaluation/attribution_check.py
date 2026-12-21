"""Gate 3 of training/v2/README.md: does serving's attribution agree with v2 answers?

    python evaluation/attribution_check.py [split ...]      default: test

Each answer in training/data_v2/<split>.jsonl is passed through
rag/answer.attribute exactly as app/server.py does, with the passages the
model saw as the chunks. Reported:

  doubled      sentences ending in two citation groups ("... [2] [2]") - the
               bug fixed when the model began writing its own [n]; must be 0
  unsupported  sentences attribute() would show as "Not backed by any
               retrieved passage"; must be 0 for the gold answers
  kept/moved   model citations kept as written vs replaced by the code's
               best match (moved ones are worth a look, not failures)

To check a trained model instead of the gold answers, pass --answers FILE with
one {"id": ..., "answer": ...} per line, or the per-item file
`evaluation/eval_generation.py --test training/data_v2/test.jsonl` writes
to experiments/artifacts/<run_id>.jsonl ("pred" is read as the answer).
Exit 1 if doubled or unsupported is non-zero.
"""
import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rag.answer import attribute  # noqa: E402

DATA = os.path.join(ROOT, "training", "data_v2")
DOUBLE = re.compile(r"\[\d+\](?:\[\d+\])*\s+\[\d+\]")


def passages(user):
    body = user.split("CONTEXT:\n", 1)[1].rsplit("\n\nQUESTION:", 1)[0]
    out = []
    for m in re.finditer(r"(?ms)^\[(\d+)\] (.*?)(?=^\[\d+\] |\Z)", body):
        out.append({"text": m.group(2), "url": "passage-%s" % m.group(1), "page": 1})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("splits", nargs="*", default=["test"])
    ap.add_argument("--answers", help="model outputs to check instead of the gold answers")
    a = ap.parse_args()
    override = {}
    if a.answers:
        for line in open(a.answers, encoding="utf-8"):
            r = json.loads(line)
            if "id" in r:  # eval_generation.py artifacts carry "pred"; app runs carry "answer"
                override[r["id"]] = r.get("answer", r.get("pred"))

    rows = doubled = unsup = kept = moved = from_file = 0
    for split in a.splits:
        for line in open(os.path.join(DATA, split + ".jsonl"), encoding="utf-8"):
            r = json.loads(line)
            if r["meta"].get("augmented"):
                continue
            msgs, qid = r["messages"], r["meta"]["id"]
            raw = override.get(qid, msgs[2]["content"])
            from_file += qid in override
            chunks = passages(msgs[1]["content"])
            question = msgs[1]["content"].rsplit("QUESTION:", 1)[-1].strip()
            final, used, uns = attribute(raw, chunks, question)
            body = final.split("\n\nSources:")[0]
            rows += 1
            d = DOUBLE.findall(body)
            doubled += len(d)
            unsup += len(uns)
            before = re.findall(r"\[\d+\]", raw)
            after = re.findall(r"\[\d+\]", body)
            kept += sum(1 for c in after if c in before)
            moved += sum(1 for c in after if c not in before)
            for s in uns:
                print("  unsupported %s: %s" % (qid, s[:100]))
            for s in d:
                print("  doubled %s: %s" % (qid, s))
    if a.answers:
        print("%d of these answers from %s, the rest are the gold answers"
              % (from_file, a.answers))
    print("%d answers | doubled %d | unsupported %d | citations kept %d, moved %d"
          % (rows, doubled, unsup, kept, moved))
    sys.exit(1 if doubled or unsup else 0)


if __name__ == "__main__":
    main()
