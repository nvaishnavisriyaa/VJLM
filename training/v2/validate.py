"""Gate every written answer against the exact prompt it will be trained on.

A v2 example is rejected unless ALL of these hold:
  1. Refusals use the serving sentence verbatim, so app/server.py's rescue and
     attribution (which key on "could not find this") keep working.
  2. Every [n] points at a passage that exists in that prompt.
  3. Every factual sentence is supported by the passage it cites, measured
     with the SAME scorer rag/answer.py uses at serving time (_support >=
     SUPPORT_MIN on the passage text as the model sees it - focused and
     redacted, not the full chunk). So after retraining the attribution code
     agrees with the model instead of flagging its sentences "unsupported".
  4. Every number in the answer occurs in the prompt. Invented dates, fees,
     percentages and counts are the failure the system prompt forbids.
  5. None of v1's learned boilerplate: the regulation-batch hedge, "In simple
     terms:", a "Source:" line.
Meta sentences that report an absence ("The sources do not say ...") are
allowed without a citation; so are short supportive sentences in 'sensitive'
answers, which still may not contain numbers or names.

Usage: python training/v2/validate.py [answers.jsonl]   exit 1 on any failure
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))

from rag.answer import _support, SUPPORT_MIN, META, ABSENT, split_sentences, names_known, reader_note  # noqa: E402
from rag.index import tok  # noqa: E402

ABSTAIN = "I could not find this in the available VNRVJIET sources."
BANNED = [r"regulation (?:batch|version)", r"in simple terms", r"^\s*sources?\s*:",
          r"as an ai\b", r"\bI think\b", r"\bprobably\b"]
# META / ABSENT live in rag/answer.py so serving exempts exactly what is allowed here.
CITE = re.compile(r"\[(\d+)\]")
NUM = re.compile(r"(?<![A-Za-z0-9.])\d+(?:[.,]\d+)*")


def passages(user):
    """[n] -> passage text exactly as shown to the model."""
    body = user.split("CONTEXT:\n", 1)[1].rsplit("\n\nQUESTION:", 1)[0]
    out = {}
    for m in re.finditer(r"(?ms)^\[(\d+)\] (.*?)(?=^\[\d+\] |\Z)", body):
        out[int(m.group(1))] = m.group(2)
    return out


def _nums(s):
    # 80 and 80.00 are the same number; 1,200 and 1200 too
    return {re.sub(r"\.0+$", "", n.replace(",", "")) for n in NUM.findall(s)}


def check(ctx, ans):
    errs = []
    text = ans["answer"].strip()
    user = ctx["messages"][1]["content"]
    ps = passages(user)
    for b in BANNED:
        if re.search(b, text, re.I | re.M):
            errs.append("banned phrase /%s/" % b)
    if ans.get("abstain"):
        if not text.startswith(ABSTAIN):
            errs.append("refusal must start with the serving sentence")
        if CITE.search(text):
            errs.append("a refusal cites nothing")
        return errs
    if "could not find this" in text.lower():
        errs.append("answer contains the refusal trigger but is not marked abstain")
    cited = [int(n) for n in CITE.findall(text)]
    if not cited:
        errs.append("no citation")
    for n in cited:
        if n not in ps:
            errs.append("cites [%d] but prompt has %d passages" % (n, len(ps)))
    # PDF extraction sometimes splits digits ("2 1 credits out of 8 1"); a
    # number is accepted if it is in the prompt with those spaces removed.
    ctx_nums = _nums(user) | _nums(re.sub(r"(?<=\d) (?=\d)", "", user))
    # OCR glues numbers to words ("A.Y.2022-23", "survey.35.38%")
    ctx_nums |= _nums(re.sub(r"(?:(?<=[A-Za-z])|(?<=[A-Za-z]\.))(?=\d)", " ", user))
    for n in _nums(CITE.sub("", text)):
        if n not in ctx_nums:
            errs.append("number %s not in the prompt" % n)
    ptok = {n: set(tok(t)) for n, t in ps.items()}
    allow_free = ctx["kind"] == "sensitive"
    known = set(tok(user.split("CONTEXT:\n", 1)[-1]))
    # Sentence boundaries are serving's own (rag/answer.split_sentences).
    for s in [p for line in text.split("\n") for p in split_sentences(line)]:
        s = s.strip()
        if not s or len(tok(s)) < 3:
            continue
        refs = [int(n) for n in CITE.findall(s)]
        bare = CITE.sub("", s).strip()
        if META.match(bare) or ABSENT.search(bare):
            # numbers here are still held to the prompt by the global number check;
            # names are held here: "the sources do not say, but the X Cell does"
            # would smuggle in an office the model was never shown
            if not names_known(bare, known):
                errs.append("name outside the prompt: %s" % bare[:90])
            continue
        if not refs:
            if allow_free and reader_note(bare, known):
                continue
            # a bullet list's lead-in ("The rules are:") carries no fact
            if bare.endswith(":") and len(tok(bare)) <= 8:
                continue
            errs.append("uncited sentence: %s" % bare[:90])
            continue
        best = max(_support(bare, ptok.get(n, set())) for n in refs)
        union = set().union(*(ptok.get(n, set()) for n in refs))
        best = max(best, _support(bare, union))
        if best < SUPPORT_MIN:
            errs.append("support %.2f < %.2f: %s" % (best, SUPPORT_MIN, bare[:90]))
    words = len(text.split())
    if words > 260:
        errs.append("too long (%d words)" % words)
    return errs


def main(path):
    ctx = {}
    for l in open(os.path.join(HERE, "contexts.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        ctx[r["id"]] = r
    bad = 0
    n = 0
    seen = set()
    for l in open(path, encoding="utf-8"):
        if not l.strip():
            continue
        a = json.loads(l)
        n += 1
        if a["id"] in seen:
            print("DUP", a["id"])
            bad += 1
        seen.add(a["id"])
        if a["id"] not in ctx:
            print("NO CONTEXT", a["id"])
            bad += 1
            continue
        errs = check(ctx[a["id"]], a)
        if errs:
            bad += 1
            print("FAIL", a["id"])
            for e in errs:
                print("    -", e)
    print("%d answers, %d failing" % (n, bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "answers.jsonl")))
