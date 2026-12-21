# vjlm-llama3b-v2-qlora

Llama-3.2-3B-Instruct fine-tuned with **QLORA** on `training/data_v2` (FT-V2-001).

- Base: `meta-llama/Llama-3.2-3B-Instruct`
- LoRA r=16, alpha=32, dropout=0.05; targets: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
- Epochs 3.0, max length 3072, batch 2 x accum 8 (effective 16), lr 0.0002, seed 42, bf16
- Trained in 45.3 min; peak VRAM 7.45 GB allocated
- Best eval loss: step 40, eval_loss 0.6969; final: step 60, eval_loss 0.712
- Dataset rows are unreviewed (`meta.reviewed = false`). Evaluation gates (HANDOFF section 0, step 4) have NOT been run on this adapter yet.

Full record: `run.json`.
