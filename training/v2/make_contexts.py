"""Build the v2 training prompts with the SERVING code path.

For each question in questions.py this runs exactly what app/server.py runs -
Retriever.search(q, role, topk=TOPK, mode="fusion") then build_prompt() - and
stores the messages it would send to llama-server. The training prompt is
therefore byte-identical to inference (FT-002's requirement), including
rag/focus.py trimming and PII redaction. v1 trained on one hand-built passage;
serving sends five, and that mismatch is APP-002's root cause.

Usage:
    python training/v2/make_contexts.py            # all questions
    python training/v2/make_contexts.py s001 f003  # only these ids
    python training/v2/make_contexts.py --show s001   # print one prompt
Output: training/v2/contexts.jsonl (one row per id, rewritten in place)
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "contexts.jsonl")

# Same question asked from the faculty side: retrieval re-ranks per role
# (ROLE_BOOST) and the expected answer is procedural rather than plain, so the
# pair teaches the role difference on identical facts - what v1's fixed hedge
# only pretended to teach.
FACULTY_TWINS = ["s001", "s006", "s012", "s015", "s025", "s032", "s010",
                 "s023", "s040", "s014", "s022", "s030"]


def questions():
    from training.v2.questions import Q
    out = list(Q)
    by = {q[0]: q for q in Q}
    for i in FACULTY_TWINS:
        _, _, kind, text = by[i]
        out.append(("t" + i[1:], "faculty", kind, text))
    return out


def _words(s):
    return set(re.findall(r"[a-z0-9]+", s.lower())) - {
        "the", "a", "an", "is", "of", "to", "in", "for", "and", "what", "how",
        "do", "i", "my", "can", "does", "are", "there", "it", "on", "at", "be"}


def eval_questions():
    import evaluation.student_questions as a
    import evaluation.student_questions_v2 as b
    qs = []
    for m in (a, b):
        for v in vars(m).values():
            if isinstance(v, list) and v and isinstance(v[0], tuple):
                qs += [t[3] for t in v if len(t) > 3]
    return qs


def check_overlap(qs, limit=0.6):
    """Refuse to build if a training question is near an evaluation question.
    Jaccard on content words; 0.6 catches rewordings like 'minimum attendance
    for M.Tech R25' vs 'M.Tech R25 minimum attendance'."""
    ev = [(e, _words(e)) for e in eval_questions()]
    bad = []
    for qid, _, _, q in qs:
        w = _words(q)
        for e, ew in ev:
            j = len(w & ew) / max(1, len(w | ew))
            if j >= limit:
                bad.append((qid, q, e, round(j, 2)))
    return bad


def main(argv):
    show = "--show" in argv
    ids = [a for a in argv if not a.startswith("--")]
    qs = questions()
    bad = check_overlap(qs)
    if bad:
        for b in bad:
            print("TOO CLOSE TO EVAL:", b)
        raise SystemExit("fix the questions above first")

    if show:
        for r in (json.loads(l) for l in open(OUT, encoding="utf-8")):
            if r["id"] in ids:
                print(r["messages"][0]["content"])
                print(r["messages"][1]["content"])
        return

    from rag.retrieve import Retriever, build_prompt
    ret = Retriever()
    topk = int(os.environ.get("VJLM_TOPK", "5"))
    have = {}
    if os.path.exists(OUT):
        for l in open(OUT, encoding="utf-8"):
            r = json.loads(l)
            have[r["id"]] = r
    todo = [q for q in qs if not ids or q[0] in ids]
    for qid, role, kind, q in todo:
        chunks = ret.search(q, role=role, topk=topk, mode="fusion")
        msgs = build_prompt(q, chunks, role)
        have[qid] = {
            "id": qid, "role": role, "kind": kind, "question": q,
            "messages": msgs,
            "chunks": [{"chunk_id": c.get("chunk_id"), "source_id": c.get("source_id"),
                        "url": c.get("url"), "page": c.get("page")} for c in chunks],
        }
        print("{:<5} {:<8} {:<9} {} passages  {}".format(qid, role, kind, len(chunks), q[:60]),
              flush=True)
    order = [q[0] for q in qs]
    with open(OUT, "w", encoding="utf-8") as f:
        for qid in order:
            if qid in have:
                f.write(json.dumps(have[qid], ensure_ascii=False) + "\n")
    print("wrote", OUT, len(have))


if __name__ == "__main__":
    main(sys.argv[1:])
