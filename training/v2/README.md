# VJLM fine-tuning dataset v2

v1 (`training/data/`, built by `training/build_dataset.py`) taught the model to
copy the first sentence of one passage, append a fixed hedge and refuse
often (APP-002). v2 replaces the templates with written answers on
serving-identical prompts. v1 is untouched; v2 lives in `training/data_v2/`.

## Provenance (decision recorded in DECISIONS.md, FT-V2-001)

The answers in v2 were **written by Claude (claude-opus-5-5), a hosted LLM**,
at the project owner's explicit choice on 2026-12-21. This overrides the
founding rule at DECISIONS.md:105 for this dataset only. Every row carries
`meta.author` and `meta.reviewed` (false until a person signs it off).
Inference stays fully local; no hosted model is in the serving path.

## How a row is made

1. `questions.py`: questions written the way students and faculty type them.
   None overlaps the 98 evaluation questions (`make_contexts.py` refuses to
   run if one comes within Jaccard 0.6).
2. `make_contexts.py`: runs the **serving code**, `Retriever.search(...,
   mode="fusion", topk=5)` then `build_prompt()`, so the training prompt is
   byte-identical to what `app/server.py` sends: five passages, focused and
   redacted, with the live system prompt and role note.
3. `answers.jsonl`: one written answer per prompt, from that prompt only.
4. `validate.py`: rejects any answer that cites a passage that is not there,
   states a number not in the prompt, has a sentence its cited passage does
   not support (same scorer and threshold as `rag/answer.py` at serving),
   uses a non-standard refusal, or contains v1's boilerplate.
5. `assemble.py`: splits by question group, adds position-rotated copies of
   train rows, writes `training/data_v2/` and `stats.json`.

## What the answers teach (and v1 did not)

| Behaviour | v1 | v2 |
|---|---|---|
| Prompt shape | 1 hand-built passage | the real 5-passage serving prompt |
| Answer | first "good" sentence, copied | complete answer: every condition, number and exception the passages give |
| Citations | free-text `Source:` line (often wrong) | inline `[n]` per sentence, checked against the passage |
| Finding the answer | always passage [1] | wherever it is; rotation copies move it |
| Refusal | 33% of rows, random distractors | realistic: retrieval returned related-but-insufficient passages |
| Partial answers | none | answer what is there, say exactly what is missing |
| Roles | fixed hedge appended | same facts; student = plain and practical, faculty = clause-level and procedural |
| Question wording | templates | casual, abbreviated, real phrasing |

## Answer style

- First sentence answers the question directly.
- Then every condition, limit and exception the passages state, as short
  bullets when there are several. Nothing the passages do not state.
- `[n]` after each factual sentence; no `Source:` line (the app adds it).
- If the passages do not answer: exactly `I could not find this in the
  available VNRVJIET sources.` plus where the user could ask, only when a
  passage names that office.
- If they answer part: answer that part, then `The sources do not say ...`.
- Student: plain words, what it means for them. Faculty: clause numbers,
  procedure, who acts.

## Training settings

```
set VJLM_TRAIN_DATA=training\data_v2
python training/train_local.py --base meta-llama/Llama-3.2-3B-Instruct --max-length 3072 --epochs 3
```

`--max-length 3072` is required. Measured with the Llama 3.2 tokenizer, full rows
have a median of 1,404 tokens, p95 of 1,890 and a maximum of 2,643 (table-heavy
passages with numbers and currency signs). At 2048, 10 rows would lose their
answers; the default of 1280 would cut most of them. Serving runs llama-server
with `-c 4096`, so these prompt sizes are what the model already sees.

## "Quality must not drop": the acceptance gates

A v2 adapter replaces the shipped one only if it is **no worse on any** of:

1. v1 test split (`training/data/test.jsonl`), the numbers in SLM-001:
   abstain_recall 1.000, false_abstain 0, grounded F1 >= 0.7567.
2. The 98 student evaluation questions, end to end through the app
   (`evaluation/student_accuracy_coverage.py`): answer accuracy >= the
   current recorded run.
3. v2 test split: every answer passes `validate.py`'s support check when
   scored by `rag/answer.attribute` (no "unsupported" sentences).
4. Same Q6_K imatrix quantization and the same latency/memory budget.

If any gate fails, keep the current adapter. Nothing is replaced on hope.
