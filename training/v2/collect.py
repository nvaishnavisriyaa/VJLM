"""Gather the hand-written answer files into answers.jsonl.

Answers are written in training/v2/answers/*.txt as plain text, so they can be
read and reviewed without JSON escaping:

    ### s001
    Yes. A shortage between 65% and 75% can be condoned ... [1]

    ### r001 abstain
    I could not find this in the available VNRVJIET sources. ...

    ### s099 drop          (prompt unusable - excluded, reason on the next line)

Run: python training/v2/collect.py  -> answers.jsonl, then validate.py.
"""
import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
rows, dropped = [], []
for path in sorted(glob.glob(os.path.join(HERE, "answers", "*.txt"))):
    text = open(path, encoding="utf-8").read()
    for m in re.finditer(r"(?ms)^### (\S+)([^\n]*)\n(.*?)(?=^### |\Z)", text):
        qid, flags, body = m.group(1), m.group(2).split(), m.group(3).strip()
        if "drop" in flags:
            dropped.append((qid, body))
            continue
        rows.append({"id": qid, "answer": body, "abstain": "abstain" in flags})
with open(os.path.join(HERE, "answers.jsonl"), "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("%d answers, %d dropped" % (len(rows), len(dropped)))
for d in dropped:
    print("  dropped", d[0], "-", d[1][:80])
