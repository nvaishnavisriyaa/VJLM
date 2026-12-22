"""Make the refusal behaviour unambiguous in the v2 training split.

    python training/v2/relabel_refusals.py
    -> training/data_v2b/{train,val,test}.jsonl, stats.json   (data_v2 is untouched)

Why this exists
---------------
The first v2 finetunes (LoRA / QLoRA) never wrote the required refusal sentence
("I could not find this in the available VNRVJIET sources."). Even on its own
training prompts the model wrote it only 6 times in 23, and opened with
"The passages here do not ..." instead. Cause, measured in the data:

  * kind=answer rows whose fact is missing from the passages were labelled two
    ways: 11 rows with the refusal sentence, 41 rows (24 questions + 17 rotated
    copies) that open "The passages/sources here do not give X. What they do
    say: ...". Val/test label that same situation WITH the sentence (s083,
    s142), so train disagreed with the held-out gold.
  * refusals were only 23 of 316 rows and were not rotated.

What this script does (train split only; val/test are copied unchanged so the
gates stay comparable):

  1. kind=answer rows that open with a "do not give/state/..." sentence get the
     refusal sentence prepended - the format val/test already use.
  2. kind=personal rows are LEFT ALONE. Their val/test gold ("The sources here
     do not include individual fee accounts, so I cannot tell...") is not a
     refusal under evaluation/metrics.py, and prepending would teach false
     abstentions.
  3. Each refusal row from the original data gets one rotated copy (passages
     reordered, [n] renumbered) like the answerable rows already have.

All rows stay meta.reviewed=false and written by Claude.

--personal-refuses (writes training/data_v2c instead)
-----------------------------------------------------
Project-owner decision, 2026-12-22: personal-data questions ("how much fee do I
still owe") also answer with the refusal sentence, as the v1 147-item test
expects. This replaces rule 2: kind=personal rows get the sentence prepended in
train and val. test.jsonl is STILL copied unchanged; the same rule applied to it
is written separately as test_policy.jsonl, so both scores can be reported.
"""
import argparse
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from training.v2.assemble import rotate  # noqa: E402

SRC = os.path.join(ROOT, "training", "data_v2")
OUT = os.path.join(ROOT, "training", "data_v2b")
PHRASE = "I could not find this in the available VNRVJIET sources."
NEG = ("The sources here do not", "The passages here do not",
       "The sources do not", "The passages do not")


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def with_answer(r, answer, meta):
    return {"messages": r["messages"][:-1] + [{"role": "assistant", "content": answer}],
            "meta": meta}


def personal_refusal(r):
    """The --personal-refuses rule for one row; other rows come back unchanged."""
    a = r["messages"][-1]["content"]
    m = dict(r["meta"])
    if m["kind"] == "personal" and a.startswith(NEG):
        a = PHRASE + " " + a
        m["abstain"] = True
        m["relabeled"] = "personal -> refusal sentence"
    return with_answer(r, a, m)


def write(p, rows):
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--personal-refuses", action="store_true")
    args = ap.parse_args()
    global OUT
    if args.personal_refuses:
        OUT = os.path.join(ROOT, "training", "data_v2c")
    os.makedirs(OUT, exist_ok=True)
    rows = load(os.path.join(SRC, "train.jsonl"))
    rng = random.Random(23)
    out, relabeled, rotated_new = [], 0, 0
    for r in rows:
        a = r["messages"][-1]["content"]
        m = dict(r["meta"])
        if m["kind"] == "answer" and not m.get("abstain") and a.startswith(NEG):
            a = PHRASE + " " + a
            m["abstain"] = True
            m["relabeled"] = "plain-opening answer -> refusal sentence"
            relabeled += 1
        out.append({"messages": r["messages"][:-1] + [{"role": "assistant", "content": a}],
                    "meta": m})
    # one rotated copy of every ORIGINAL (not relabeled, not already rotated) refusal
    for r in rows:
        a = r["messages"][-1]["content"]
        if a.startswith(PHRASE) and not r["meta"].get("augmented"):
            k = len(__import__("training.v2.validate", fromlist=["passages"]).passages(r["messages"][1]["content"]))
            if k < 2:
                continue
            res = rotate(r["messages"], a, shift=rng.randint(1, k - 1))
            if res is None:
                continue
            msgs, new_a = res
            out.append({"messages": msgs + [{"role": "assistant", "content": new_a}],
                        "meta": dict(r["meta"], augmented="rotated")})
            rotated_new += 1
    rng.shuffle(out)
    if args.personal_refuses:
        out = [personal_refusal(r) for r in out]
    write(os.path.join(OUT, "train.jsonl"), out)
    for sp in ("val", "test"):
        with open(os.path.join(SRC, sp + ".jsonl"), encoding="utf-8", newline="") as s, \
             open(os.path.join(OUT, sp + ".jsonl"), "w", encoding="utf-8", newline="") as d:
            d.write(s.read())
    if args.personal_refuses:
        write(os.path.join(OUT, "val.jsonl"),
              [personal_refusal(r) for r in load(os.path.join(SRC, "val.jsonl"))])
        write(os.path.join(OUT, "test_policy.jsonl"),
              [personal_refusal(r) for r in load(os.path.join(SRC, "test.jsonl"))])
    n_ref = sum(r["messages"][-1]["content"].startswith(PHRASE) for r in out)
    stats = {"source": "training/data_v2", "train_rows": len(out),
             "relabeled_to_refusal": relabeled, "new_rotated_refusal_copies": rotated_new,
             "refusal_rows": n_ref, "val_test": "copied unchanged from data_v2"}
    if args.personal_refuses:
        stats["personal_refuses"] = True
        stats["val_test"] = ("val: personal rows relabeled; test: unchanged; "
                             "test_policy: test with personal rows relabeled")
    json.dump(stats, open(os.path.join(OUT, "stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
