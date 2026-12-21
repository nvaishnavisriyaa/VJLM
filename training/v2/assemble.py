"""Assemble the validated v2 answers into train / val / test.

    python training/v2/assemble.py
    -> training/data_v2/{train,val,test}.jsonl  and  training/data_v2/stats.json

Train with:  set VJLM_TRAIN_DATA=training\\data_v2  then train_local.py as usual,
with --max-length 3072 (rows measure up to 2,643 tokens; 2048 would cut
10 answers and the old default of 1280 most of them).

Splitting. One question = one group; a student question and its faculty twin
(s0xx / t0xx) are one group, so near-identical facts never straddle splits.
Split is stratified by kind, seed 17, roughly 80/10/10. val/test here measure
the NEW behaviours; the old test split and the 98 student evaluation questions
stay the regression gates (see README.md).

Augmentation, train only, and only where it teaches something: v1 left the
model copying the first sentence of passage [1]. For each answerable train
example whose answer cites [1], one copy is added with the passages rotated
so the cited passage sits lower, every [n] in prompt and answer renumbered to
match. Same facts, same words - only position changes - so the model must
find the answer rather than assume it is first.
"""
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "training", "data_v2")

from training.v2.validate import check, passages  # noqa: E402

SPLITS = ("train", "val", "test")


def group_of(qid):
    return "q" + qid[1:] if qid[0] in "st" else qid


def rotate(msgs, answer, shift):
    """Move passages down by `shift`, renumbering every [n] consistently."""
    user = msgs[1]["content"]
    head, rest = user.split("CONTEXT:\n", 1)
    body, q = rest.rsplit("\n\nQUESTION:", 1)
    ps = passages(user)
    k = len(ps)
    if k < 2:
        return None
    new_of = {n: ((n - 1 + shift) % k) + 1 for n in ps}
    blocks = {new_of[n]: "[%d] %s" % (new_of[n], ps[n].rstrip("\n")) for n in ps}
    new_body = "\n\n".join(blocks[i] for i in range(1, k + 1))
    new_user = head + "CONTEXT:\n" + new_body + "\n\nQUESTION:" + q
    new_ans = re.sub(r"\[(\d+)\]", lambda m: "[%d]" % new_of.get(int(m.group(1)), int(m.group(1))), answer)
    return [msgs[0], {"role": "user", "content": new_user}], new_ans


def main():
    ctx = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(HERE, "contexts.jsonl"), encoding="utf-8")}
    ans = [json.loads(l) for l in open(os.path.join(HERE, "answers.jsonl"), encoding="utf-8") if l.strip()]
    bad = [a["id"] for a in ans if check(ctx[a["id"]], a)]
    if bad:
        raise SystemExit("validate.py failures, fix first: %s" % bad)

    rng = random.Random(17)
    groups = defaultdict(list)
    for a in ans:
        groups[group_of(a["id"])].append(a)
    by_kind = defaultdict(list)
    for g, items in groups.items():
        by_kind[ctx[items[0]["id"]]["kind"]].append(g)
    split_of = {}
    for kind, gs in sorted(by_kind.items()):
        gs = sorted(gs)
        rng.shuffle(gs)
        n = len(gs)
        n_test = max(1, round(n * 0.1)) if n >= 6 else 0
        n_val = max(1, round(n * 0.1)) if n >= 6 else 0
        for i, g in enumerate(gs):
            split_of[g] = "test" if i < n_test else "val" if i < n_test + n_val else "train"

    data = {s: [] for s in SPLITS}
    stats = {s: Counter() for s in SPLITS}
    for a in ans:
        c = ctx[a["id"]]
        sp = split_of[group_of(a["id"])]
        row = {"messages": c["messages"] + [{"role": "assistant", "content": a["answer"].strip()}],
               "meta": {"id": a["id"], "role": c["role"], "kind": c["kind"],
                        "abstain": bool(a.get("abstain")), "author": "claude-opus-5-5",
                        "reviewed": False}}
        data[sp].append(row)
        stats[sp][c["kind"]] += 1
        if sp == "train" and not a.get("abstain") and "[1]" in a["answer"]:
            k = len(passages(c["messages"][1]["content"]))
            if k >= 3:
                r = rotate(c["messages"], a["answer"].strip(), shift=rng.randint(2, k - 1))
                if r:
                    m, na = r
                    aug = {"messages": m + [{"role": "assistant", "content": na}],
                           "meta": dict(row["meta"], augmented="rotated")}
                    data[sp].append(aug)
                    stats[sp]["augmented_rotation"] += 1

    os.makedirs(OUT, exist_ok=True)
    for s in SPLITS:
        rng.shuffle(data[s])
        with open(os.path.join(OUT, s + ".jsonl"), "w", encoding="utf-8") as f:
            for r in data[s]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # leakage: no val/test question text appears in train
    tq = {r["messages"][1]["content"].rsplit("QUESTION:", 1)[1] for r in data["train"]}
    leak = [r["meta"]["id"] for s in ("val", "test") for r in data[s]
            if r["messages"][1]["content"].rsplit("QUESTION:", 1)[1] in tq]
    summary = {s: dict(stats[s], total=len(data[s])) for s in SPLITS}
    summary["leakage"] = leak
    summary["sha256"] = {s: hashlib.sha256(open(os.path.join(OUT, s + ".jsonl"), "rb").read()).hexdigest()
                         for s in SPLITS}
    json.dump(summary, open(os.path.join(OUT, "stats.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))
    if leak:
        raise SystemExit("LEAKAGE")


if __name__ == "__main__":
    main()
