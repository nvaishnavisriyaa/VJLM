# vjlm-llama3b-v2b-lora

Llama-3.2-3B-Instruct fine-tuned with **LoRA** on `training/data_v2b` (v2 with the refusal labels made consistent; builder: `training/v2/relabel_refusals.py`).

- Base: `meta-llama/Llama-3.2-3B-Instruct`
- LoRA r=16, alpha=32, targets q,k,v,o,gate,up,down; 3 epochs, max length 3072, batch 1 x 16, lr 2e-4, seed 42, bf16
- Trained in 53.1 min; peak VRAM 6.73 GB allocated
- Eval loss by step: 10: 0.7937, 20: 0.7170, 30: 0.7054, **40: 0.6901**, 50: 0.7180, 60: 0.7474. This adapter is the FINAL step (66), not the step-40 checkpoint.

## Why v2b exists

The first v2 adapters never wrote the required refusal sentence (abstain_recall 0.0). On their own training prompts they wrote it 6 times in 23. v2 labelled the same situation (fact missing from the passages) two ways, and refusals were 7% of train rows. v2b prepends the refusal sentence to the 41 plain-opening `kind=answer` rows (the labelling val/test already use), leaves `kind=personal` rows alone, and adds one rotated copy of each original refusal row (train 316 -> 339 rows, refusals 23 -> 87). val and test are unchanged.

## Gate results (HANDOFF step 4): NOT PASSED

| check | result | gate |
|---|---|---|
| v2 test (23), abstain_recall | **1.0** (was 0.0) | 1.000 |
| v2 test (23), false_abstain | **2** (r003, s089) | 0 |
| v2 test (23), grounded F1 | 0.586 | - |
| v2 test citation check | doubled 0, **unsupported 1** (s017) | 0 / 0 |
| v1 test (147), abstain_recall | **0.0** (57 of 60 refusal items decline in other words) | 1.000 |
| v1 test (147), false_abstain | 0 | 0 |
| v1 test (147), grounded F1 | **0.295** | >= 0.7567 |

Notes on the failures: both false abstains are items whose test gold opens "The sources here do not give ..." while the model writes the refusal sentence first; s089 is the same kind of row as s083/s142, which the test set labels WITH the refusal sentence, so the test gold is itself inconsistent. The v1 test refusal items are mostly personal-record questions, which the v2 data deliberately answers differently. The test files were not edited. Dataset rows are unreviewed (`meta.reviewed = false`).

Full record: `run.json`. GGUF builds and KLD: `experiments/gguf_quant_lora-v2b-final.json`.
