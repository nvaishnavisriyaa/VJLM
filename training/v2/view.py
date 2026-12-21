"""Print prompts compactly for writing answers: python training/v2/view.py s001 s002 ...
or a range prefix: python training/v2/view.py --from s001 --n 8"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
rows = [json.loads(l) for l in open(os.path.join(HERE, "contexts.jsonl"), encoding="utf-8")]
args = sys.argv[1:]
if "--from" in args:
    start = args[args.index("--from") + 1]
    n = int(args[args.index("--n") + 1]) if "--n" in args else 8
    ids = [r["id"] for r in rows]
    i = ids.index(start)
    want = ids[i:i + n]
else:
    want = args
by = {r["id"]: r for r in rows}
for i in want:
    r = by[i]
    u = r["messages"][1]["content"]
    body = u.split("CONTEXT:\n", 1)[1].rsplit("\n\nQUESTION:", 1)[0]
    body = re.sub(r"[ \t]+", " ", body)
    body = re.sub(r"(?<!\n)\n(?![\n\[])", " ", body)
    body = re.sub(r"https?://\S+/", "", body)
    print("=" * 8, i, r["role"], r["kind"], "|", r["question"])
    print(body)
    print()
