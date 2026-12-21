# VJLM — Vignana Jyothi Language Model

A local, role-aware, domain-specific AI assistant for VNRVJIET.

## Non-negotiables

| Constraint | Rule |
|---|---|
| Runtime | 100% local / on-premise inference. **No external LLM API at runtime.** |
| Phase 1 users | Students and faculty only. |
| Phase 1 data | Publicly available VNRVJIET website data only. No login-only or private institutional data. |
| Knowledge freshness | RAG must be self-maintaining: detect new, changed, moved and deleted content and sync the local knowledge base. |
| Security | Authentication/RBAC enforces access **before** retrieval. The model is never the security boundary. |
| Selection rule | No component is chosen because it is popular. Every choice is backed by a VJLM-specific comparison recorded in `DECISIONS.md`. |

## The plan

The full 15-phase implementation and decision plan is [`docs/MASTER_PLAN.md`](docs/MASTER_PLAN.md), with the architecture and data-source figures in [`docs/figures/`](docs/figures/). Current progress against it is in [`HANDOFF.md`](HANDOFF.md).

Derived from the plan:

| Document | Covers |
|---|---|
| [`DECISIONS.md`](DECISIONS.md) | Every component choice, its evidence, rejected options, revisit trigger |
| [`data_catalog/classification.md`](data_catalog/classification.md) | Phase 2 — fine-tune vs RAG across all 14 public categories |
| [`experiments/PLAN.md`](experiments/PLAN.md) | Phases 6–9 — which models, FT methods, quantizations and retrievers get compared |
| [`docs/phase1_site_recon.md`](docs/phase1_site_recon.md) | Phase 1 — 9 measured findings about the VNRVJIET site |
| [`docs/finetuning.md`](docs/finetuning.md) | Phases 8–9 — the models, how they were trained, how they were compressed, what they scored |
| [`models/`](models) | The three published fine-tuned adapters, with a model card each |

## The three-way separation

- **Fine-tuning** — what VJLM inherently knows and how it behaves (stable VNR identity, terminology, role-specific answer style).
- **RAG** — what VJLM retrieves and verifies at query time (regulations, syllabi, calendars, faculty lists, placements — anything that changes).
- **RBAC** — what the authenticated user is allowed to retrieve.

Stable facts may live in both fine-tuning and RAG. Frequently changing facts must never be embedded into model weights as the primary source of truth.

## Where each workload runs

**Updated 2026-12-21.** The project now runs on a CPU-only machine. Ingestion,
retrieval, serving, merging and quantization all run here; **fine-tuning the v2
Llama-3.2-3B model runs on a separate CUDA machine**, and its adapter comes back
through Git LFS. The table below is the 2026-09 arrangement, when one GPU
workstation did everything.

**Corrected 2026-09-18 — Colab has left the loop.** This section previously
sent fine-tuning to Google Colab because the target machine had no CUDA GPU
(`FOUND-003`). It now has one, so that condition no longer holds and every
workload is local.

| Workload | Where | Why |
|---|---|---|
| Ingestion, preprocessing, embedding, indexing | Local CPU | No GPU needed; data stays on-premise. |
| Fine-tuning (LoRA / QLoRA) | **GPU** — v1 on an RTX 2000 Ada, 16 GB; v2 on a separate CUDA machine | SM 8.9, native bf16. `training/train_local.py` detects precision rather than assuming it. |
| Quantization (GGUF conversion) | Local | 31.5 GB RAM holds a 7B fp16 merge comfortably. |
| Inference / serving | Local CPU only | Hard requirement. |

Nothing in the serving path may call an external service. See
[`docs/hardware_profile.md`](docs/hardware_profile.md) for the machine every
number in `experiments/` was measured on.

## Layout

```
configs/         versioned configuration — no hard-coded paths or model names
data_catalog/    source classification: fine-tune vs RAG vs both vs neither
ingestion/       registry, crawler, raw snapshots, per-source sync state
preprocessing/   two pipelines: RAG chunking, and fine-tuning dataset building
rag/             embedding, index, retrieval, reranking
evaluation/      held-out VJLM benchmark: questions + gold sources
training/        fine-tuning datasets, Colab notebooks, adapters
quantization/    GGUF conversion + quality/speed/RAM measurements
auth/            authentication and RBAC policy
app/             backend API + student/faculty UI
experiments/     reproducible experiment runs and raw results
docs/            hardware profile, runbooks, phase deliverables
```

## Phase order

Phase 0 foundation -> 1 scope/access matrix -> 2 fine-tune vs RAG classification -> 3 dynamic ingestion -> 4 preprocessing -> **5 benchmark** -> 6 RAG baseline -> 7 base SLM selection -> 8 fine-tuning -> 9 quantization -> 10 auth/RBAC -> 11 role-aware retrieval -> 12 prompt builder -> 13 UI -> 14 final eval + ablations -> 15 maintenance.

Three gates that are easy to violate:

1. **The benchmark (Phase 5) is built before any component comparison.** The held-out split is never used to tune chunking, retrieval, model or quantization settings.
2. **No fine-tuning until baseline RAG retrieves correctly.** Most factual errors are retrieval errors; tuning the generator will not fix them.
3. **Base-model scores are recorded before training**, or fine-tuning gains cannot be measured.

## Where things stand (2026-12-21): Llama-3.2-3B is fine-tuned again next, the RAG is not

**The retrieval side is finished and stays as it is.** Three-signal fusion
retrieval, query-term recovery, sentence-level focus, citations written by code,
the chat UI and the dynamic ingestion pipeline are all unchanged by what comes
next. Only the generator is being replaced: the **Llama-3.2-3B** model that
serves answers (`VJLM-Llama-3B`) is fine-tuned again on a new dataset and
quantized again. **Mistral-7B is not retrained**; its v1 adapter and Q5_K_M build
stay published as the Phase 8/9 comparison model, and it is not what the app serves.

**Why the Llama model is being redone.** The v1 Llama-3.2-3B LoRA fine-tune scores well on its own test
split (grounded F1 0.7567) but answers poorly in the app, and the cause is the
v1 dataset, not the training method: 1,493 rows whose targets mostly copy the
first sentence of passage [1] of a one-passage context. In the app the model
sees five passages, so it learned to quote, not to answer: no partial answers,
no conditions or exceptions, little faculty-style detail, and refusals that
`rag/answer.rescue()` has to override.

**What has been built: the v2 dataset** - [`training/data_v2/`](training/data_v2/),
dataset card [`training/v2/README.md`](training/v2/README.md), decision
`FT-V2-001` in [`DECISIONS.md`](DECISIONS.md).

| | |
|---|---|
| Questions | 241 (196 student, 45 faculty): 213 answered, 28 refusals |
| Splits | train 316 rows (194 questions + 122 passage-rotated copies), val 24, test 23; a student question and its faculty twin never straddle splits |
| Prompts | the exact serving prompt: system rules, role note, 5 fusion passages, 5,000-character budget |
| New behaviours | partial answers ("the sources do not say ..."), conditions and exceptions as cited bullets, personal-record questions, out-of-domain refusals, sensitive questions, clause-level faculty answers |
| Checks | every row passes [`training/v2/validate.py`](training/v2/validate.py): each sentence cites a passage that supports it, every number is in the prompt, no names the prompt does not contain, refusals use the serving phrase |
| Provenance | answers written by Claude at the owner's choice (`FT-V2-001`); every row `meta.reviewed = false` until the owner has reviewed it |

**Serving is already ready for the v2 Llama model.** `rag/answer.attribute()` now keeps a
citation the model writes when that passage supports the sentence and replaces
it otherwise, so a v2 answer is never cited twice (`APP-004`).
[`evaluation/attribution_check.py`](evaluation/attribution_check.py) on the
gold answers: 0 doubled citations, 0 unsupported sentences (the old code gave
18 and 189). v1 answers are unaffected apart from no longer splitting at
"Dr." or "Rs.".

### Next: fine-tune Llama-3.2-3B again, then quantize it again

Same base (`meta-llama/Llama-3.2-3B-Instruct`), same LoRA method (arm A,
r=16, bf16) and the same Phase 8/9 pipeline - only the data changes.

1. **Review** the v2 rows and set `meta.reviewed` to true (`FT-V2-001` condition 1).
2. **Fine-tune** Llama-3.2-3B with LoRA on v2. `--max-length 3072` is required:
   rows reach 2,643 tokens, and 2048 would cut ten answers off. Give it a new
   `--name` so the v1 adapter is kept for comparison.
   ```
   set VJLM_TRAIN_DATA=training\data_v2
   python training/train_local.py --base meta-llama/Llama-3.2-3B-Instruct --max-length 3072 --epochs 3 --eval-steps 10 --save-steps 10 --vram-cap 0.92 --name vjlm-lora-llama-3.2-3b-v2
   ```
   Run it on the **separate CUDA machine** (this one has no NVIDIA GPU): clone,
   `git lfs pull`, set up the environment exactly as HANDOFF §0 says, and
   accept the Llama-3.2 licence on Hugging Face. Checked here with Llama's
   tokenizer: 316 train / 24 val rows, none truncated at 3072, longest 2,643
   tokens; at 2048 the trainer refuses to start. Add `--vram-cap 0.92` so an
   out-of-memory shows as an error instead of a silent slowdown; if 16 GB is not
   enough at 3072, `--qlora` (arm C) gave identical quality at less than half
   the VRAM in v1. `--resume` does not work with the pinned versions, so a killed
   run restarts from scratch.
   Checkpoints are saved every 10 steps. Score the final adapter first, as v1
   did: in v1 the lowest-validation-loss checkpoint scored *lower* grounded F1
   than the final one (`docs/finetuning.md` §5), so validation loss alone does
   not pick the model; the gates in step 5 do.
   Then copy the final adapter files (not the checkpoints) from
   `training/adapters/vjlm-lora-llama-3.2-3b-v2/` to `models/vjlm-llama3b-v2-lora/`
   and push them (Git LFS) before anything else: the adapter is the one artifact
   that cannot be rebuilt.
3. **Merge** the adapter into BF16 (`training/merge_adapter.py`).
4. **Quantize the v2 Llama model again** exactly as `QUANT-001` did for v1: BF16
   GGUF, a **new** imatrix calibrated on v2 dialogs (the old one recorded which
   weights the v1 model activates), Q6_K + imatrix, KLD ≤ 0.01 against the v2
   BF16 GGUF. Q8_0 is the fallback.
5. **Gate** before replacing anything (`training/v2/README.md`): no worse on
   the v1 test split (abstain_recall 1.000, false_abstain 0, F1 >= 0.7567), on
   the 98 student questions end to end, on `evaluation/attribution_check.py`
   for the v2 test split, and on size and latency. If any gate fails, keep v1.
6. **Serve**: copy the GGUF into `quantization/builds/` on the serving machine and
   `set VJLM_MODEL=vjlm-llama3b-v2-Q6_K-imat.gguf` before `runtime/start_llama.cmd`.
   No RAG or app change.

**Every command for steps 2-6, in order, for the CUDA machine:
[`HANDOFF.md`](HANDOFF.md) §0, "Start here".**

## Status by phase (2026-12-21)

Full detail in [`HANDOFF.md`](HANDOFF.md); every number below is from a recorded
run named in [`DECISIONS.md`](DECISIONS.md).

| Phase | State |
|---|---|
| 0–4 foundation → preprocessing | **Done.** 3,410 catalogued sources; **108,159 chunks** (after the 2026-12-21 refresh) from a structure-aware chunker, with OCR for scanned PDFs (`INGEST-003`) and the client-rendered website pages rendered locally (`INGEST-004`). Document dates recorded (`DATA-003`) |
| 3 dynamic ingestion | **Done and automatic.** The refresh runs when the app starts; no scheduler entry, no human step |
| 5 benchmark | **Partly done.** 98 corpus-verified student questions run end to end through the app, plus a 90-question retrieval benchmark. The human-written gold set (`evaluation/questions.jsonl`) is still empty, so the figures below are honest but not final |
| 6 RAG | **Decided and serving.** Three-signal fusion (keyword 1.0, WordNet/domain synonym 1.0, semantic 1.5; `VJLM_FUSION`) over the union of the BM25 and cosine pools, scoped by regulation, programme and source family (`RAG-SCOPE-001`, `RAG-EVAL-004`). hit@5 = **86% (84/98)** on the 98 questions after the 22 October fixes (83% on 18 October; 72% on the 36 never-tuned ones); answer accuracy **57% strict, ~64% hand-graded** (`RAG-EVAL-005`, measured before those fixes, not re-measured since) |
| 7 base model | **Llama-3.2-3B serves**; Mistral-7B was measured as the comparison model (`SLM-001`) |
| 8 fine-tuning | **v1 done** (all 5 configurations scored, below). **v2 dataset ready** for Llama-3.2-3B (`FT-V2-001`); retraining is the next step |
| 9 quantization | **v1 done**: Llama → Q6_K+imatrix (2.46 GB), Mistral → Q5_K_M (4.78 GB), no measurable quality loss (`QUANT-001`). The v2 Llama model must be quantized again |
| 10–13 auth / retrieval / prompt / UI | **Working.** Chat UI (no login, no saved history), student/faculty role note in the prompt, citations computed and verified by code (`APP-002`, `APP-004`). Authentication is still a role simulation |
| 14–15 final eval, maintenance | Final evaluation waits for the v2 Llama model and the human gold set; maintenance is the automatic refresh |

### Phase 8 — fine-tuning results (v1, 2026-09)

All five configurations scored on the same 147 held-out items, same seed, same
decode settings, 147/147 succeeded on every row. Raw rows in
[`experiments/generation_results.jsonl`](experiments/generation_results.jsonl).

| | Mistral-7B base | **7B QLoRA** | Llama-3B base | **3B LoRA** | **3B QLoRA** |
|---|---|---|---|---|---|
| grounded_f1 | 0.4401 | **0.7654** | 0.2369 | **0.7567** | **0.7567** |
| abstain_recall | 1.0000 | 1.0000 | 0.2833 | 1.0000 | 1.0000 |
| false_abstain | 14 / 87 | **0** | 12 / 87 | **0** | **0** |
| citation_rate | 0.3605 | 0.5102 | 0.0204 | 0.5102 | 0.5170 |
| train minutes | — | 230.6 | — | **74.0** | 105.1 |
| peak VRAM | — | 7.18 GB | — | 10.61 GB | **4.88 GB** |
| s / answer | 22.19 | 20.16 | 5.83 | 13.72 | **13.24** |

**1. LoRA and QLoRA are behaviourally indistinguishable here.** The controlled
A↔C comparison — identical data, order, seed, schedule, rank, target modules,
batch and sequence length, with only the base-weight representation differing —
gives 0.756694 against 0.756702. That is eight parts in a million, far under
this evaluation's pre-registered ~0.03 noise floor. Not a duplicated row: 67 of
87 items score differently and simply average out. **The trade is VRAM against
wall-clock, not quality** — QLoRA used 54% less VRAM and took 42% longer,
because NF4 weights are dequantized on every forward and again in backward.

**2. The 3B model matches the 7B one once tuned**, at a third of the training
cost. 0.7567 against 0.7654, intervals overlapping across nearly their whole
width.

**3. Fine-tuning mattered far more than base-model choice.** The two bases
differ by 0.2032 F1; the three tuned arms differ by 0.0087 across the board.
Llama-3B base answers 43 of the 60 questions it must refuse; after training all
three arms refuse all 60 while losing every false refusal.

**4. `citation_rate` maxes out at 0.5918, not 1.0** — 60 of the 147 items are
abstention cases and an abstention cannot cite. 0.5102 means 75 of 87 answerable
items cited, 86% of what is reachable.

**5. Every arm over-fits.** Validation loss bottoms at step 50 (both Llama arms)
or step 75 (Mistral) of 150, then rises for the rest of training. The scored
adapters are the **final** step, because that is what `save_model()` writes.
Best-checkpoint rows are being scored separately to settle whether one epoch
beats two.

### The v1 models, end to end (Llama-3B is what the app serves today)

| | VJLM-Llama-3B | VJLM-Mistral-7B |
|---|---|---|
| **Base model** | `meta-llama/Llama-3.2-3B-Instruct` @ `0cb88a4f` | `mistralai/Mistral-7B-Instruct-v0.3` @ `c170c708` |
| **Fine-tuning** | LoRA r=16, bf16 base (arm A) | QLoRA r=16, 4-bit NF4 base (arm B) |
| **Adapter** | 97 MB, `models/vjlm-llama3b-lora/` | 168 MB, `models/vjlm-mistral7b-qlora/` |
| **grounded_f1** | 0.7567 | 0.7654 |
| **Compression** | **GGUF Q6_K + VJLM imatrix** | **GGUF Q5_K_M** |
| **Deployed size** | **2.46 GB**, 2.43x smaller | **4.78 GB**, 2.82x smaller |
| **Quantization error** | **KLD 0.0097**, grounded F1 **+0.0000** | **KLD 0.0077**, grounded F1 **+0.0048** |
| **CPU speed** | **14.70 tok/s** (~2.4 s/answer) | 8.07 tok/s (~4.3 s/answer) |

**Both compressed GGUF builds are published on Hugging Face, under Vaishnavi
Sriyaa's account** — GitHub carries the adapters and every script/result that
reproduces them, not the 7.25 GB of quantized weights themselves.

A third adapter, `models/vjlm-llama3b-qlora/` (arm C), is published because it
is what makes the LoRA-vs-QLoRA comparison reproducible, not because it ships.

Compression was chosen by a **pre-registered** rule — quality, then size, then
speed — against a per-token KL-divergence gate, because the 87-item behavioural
set cannot resolve quantization damage. Q4_K_M was built and **rejected**: it is
the only build that breaks abstention, answering two questions it should refuse.
Reasoning, the full ladder and the rejected builds are in `QUANT-001`.

**What comes next** is the v2 Llama-3.2-3B model (see "Where things stand"
above); after it, the human-written gold set, which is what every "decided by
measurement" claim here ultimately needs. The benchmarks that exist today are
corpus-derived, which flatters retrieval and cannot fully judge answer quality.
