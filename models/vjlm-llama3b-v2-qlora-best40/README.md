# vjlm-llama3b-v2-qlora-best40

Llama-3.2-3B-Instruct, **QLORA**, trained on `training/data_v2` (FT-V2-001). This is the **step-40 checkpoint** (epoch 2) of a 60-step run, chosen because it had the lowest validation loss (0.6969); the run's final step-60 adapter is in `vjlm-llama3b-v2-qlora/`.

- `run.json` is the record of the full 60-step run (eval curve, settings); this folder holds only the step-40 weights.
- Quantization loss/KLD for this checkpoint: `experiments/bnb_quant_qlora-best40.json` (bitsandbytes int8 / NF4 / FP4).
- Dataset rows are unreviewed (`meta.reviewed = false`). The HANDOFF evaluation gates have NOT been run on this adapter.
