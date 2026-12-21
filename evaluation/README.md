# VJLM Benchmark

This is the evidence base for every later "which is better?" decision. It is built in **Phase 5 — before** selecting embedding models, retrieval method, chunking, base SLM, fine-tuning method or quantization.

## What exists today (2026-12-21)

The design below is the Phase 5 target. The human-written set it describes
(`questions.jsonl`, `gold_sources.jsonl`) is **still empty**. What is used
instead, and what each number in the README comes from:

| Set / script | What it measures | Record |
|---|---|---|
| `student_questions.py`, `student_questions_v2.py` - 98 corpus-verified student questions | retrieval hit@k (`hit_at_prompt.py`) and end-to-end answers through the app (`answer_accuracy.py`, `student_accuracy_coverage.py`) | `RAG-EVAL-002..005` |
| `retrieval_benchmark.jsonl` - 90 auto-derived items | retrieval similarity comparisons | `RAG-SIM-001` |
| `training/data/test.jsonl` - 147 v1 held-out items | grounded F1, abstention, citation rate of the fine-tuned models (`eval_generation.py`) | `SLM-001`, `QUANT-001` |
| `attribution_check.py` - v2 test split | whether serving's citation code agrees with an answer: 0 doubled citations, 0 unsupported sentences (pass `--answers` for a model's outputs) | `APP-004` |

**Gates for the v2 Llama-3.2-3B model** (`training/v2/README.md`): no worse than
v1 on the 147-item test (abstain_recall 1.000, false_abstain 0, F1 >= 0.7567),
on the 98 questions end to end, on `attribution_check.py`, and on size and
latency after Q6_K quantization.

## Composition

- Balanced student and faculty questions.
- Covers academics, syllabus, regulations, examinations, departments/faculty, placements, fees/scholarships, forms/procedures, clubs/events, facilities and research — wherever public data exists.
- Mix of exact-fact, multi-sentence explanatory, cross-section, and **"not found in public sources"** questions. The last category is what measures abstention instead of fabrication.
- Paraphrases, so retrieval is not rewarded merely for matching a page's exact wording.
- A **hidden held-out split** (`heldout.jsonl`) that is never used to tune anything.

## Record shape

```json
{
  "id": "STU-REG-001",
  "role": "student",
  "question": "...",
  "category": "academic_regulations",
  "gold_source_ids": ["..."],
  "gold_passage": "...",
  "answer_key": "...",
  "requires_retrieval": true,
  "allowed_visibility": ["public"]
}
```

## Metric layers

| Layer | Metrics |
|---|---|
| Retrieval | Recall@k, MRR/nDCG, hit rate, latency |
| Generation | Correctness, faithfulness, completeness, citation accuracy |
| Role behaviour | Role appropriateness, access-policy compliance |
| Runtime | Peak RSS, model size, first-token latency, tokens/sec |
| Maintenance | Update success rate, stale-source rate, crawl/parser errors |

## Rules

1. Do not train on evaluation questions.
2. Split train/validation/test **before** any augmentation, to prevent near-duplicate leakage.
3. Keep the same held-out set across all experiments so comparisons stay fair.
