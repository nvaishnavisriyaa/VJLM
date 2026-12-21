# vjlm-llama3b-v2-tuned-qlora

Llama-3.2-3B-Instruct fine-tuned with **QLORA** on `training/data_v2` (FT-V2-001), tuned settings: 2 epochs, lr 1e-4, dropout 0.1.

- Base: `meta-llama/Llama-3.2-3B-Instruct`
- LoRA r=16, alpha=32, dropout=0.1; targets: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
- Epochs 2.0, max length 3072, batch 1 x accum 16 (effective 16), lr 0.0001, seed 42, bf16
- Trained in 38.6 min; peak VRAM 5.03 GB allocated
- Best eval loss: step 40, eval_loss 0.7435; final: step 40, eval_loss 0.7435
- Dataset rows are unreviewed (`meta.reviewed = false`). Evaluation gates (HANDOFF section 0, step 4) have NOT been run on this adapter yet.

Full record: `run.json`.
