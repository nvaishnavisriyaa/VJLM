"""Quantization loss for a merged model, using bitsandbytes (no llama.cpp).

Why this exists: the GGUF ladder (Q8_0..Q4_K_M, quantization/build_gguf.py) needs
llama.cpp executables, which Windows Application Control blocks on this machine.
bitsandbytes loads quantized weights straight from the merged bf16 HF model, so
the same question - "what does quantization cost?" - can be answered here.

Levels (bitsandbytes has no 5/6-bit formats, so the ladder is shorter):
    bf16          reference (L0)
    int8          LLM.int8(), ~8 bit      (stands in for Q8_0)
    nf4-dq        4-bit NormalFloat, double quant  (the QLoRA training format)
    nf4           4-bit NormalFloat, no double quant
    fp4           4-bit FP4

Metrics, on the v2 val + test rows, over COMPLETION (assistant answer) tokens
only - the same tokens training computed eval_loss on:
    loss          mean cross-entropy, nats/token   (ppl = exp(loss))
    mean KLD      KL(bf16 || quant) per token, vs the SAME model in bf16
    top-1 agree   share of tokens where the argmax is unchanged

Usage:
    python quantization/bnb_quant_eval.py --model <dir-or-hub-id> --name <label>
"""
import argparse, gc, json, math, os, sys, time

os.environ.setdefault("VJLM_TRAIN_DATA", os.path.join("training", "data_v2"))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from training.check_template import pick_pad
from training.train_local import build_pairs

VARIANTS = [
    ("bf16", None),
    ("int8", dict(load_in_8bit=True)),
    ("nf4-dq", dict(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)),
    ("nf4", dict(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                 bnb_4bit_use_double_quant=False, bnb_4bit_compute_dtype=torch.bfloat16)),
    ("fp4", dict(load_in_4bit=True, bnb_4bit_quant_type="fp4",
                 bnb_4bit_use_double_quant=False, bnb_4bit_compute_dtype=torch.bfloat16)),
]


def load(path, qkw):
    kw = dict(dtype=torch.bfloat16, device_map={"": 0})
    if qkw:
        kw["quantization_config"] = BitsAndBytesConfig(**qkw)
    m = AutoModelForCausalLM.from_pretrained(path, **kw)
    m.eval()
    return m


@torch.no_grad()
def score(model, rows, ref):
    """Returns per-split (nll_sum, n_tokens, kld_sum, agree) and, if ref is None,
    the float32 reference log-probs per row (kept on CPU)."""
    dev = "cuda:0"
    agg = {}
    refs = [] if ref is None else None
    for i, r in enumerate(rows):
        ids = torch.tensor([r["input_ids"]], device=dev)
        logits = model(input_ids=ids).logits[0].float()
        pos = torch.tensor(r["completion_mask"][1:], device=dev).bool()
        lp = F.log_softmax(logits[:-1][pos], dim=-1)
        tgt = ids[0, 1:][pos]
        nll = -lp.gather(1, tgt[:, None]).sum().item()
        n = tgt.numel()
        kld = agree = 0.0
        if ref is None:
            refs.append(lp.cpu())
        else:
            rlp = ref[i].to(dev)
            kld = (rlp.exp() * (rlp - lp)).sum().item()
            agree = (rlp.argmax(-1) == lp.argmax(-1)).sum().item()
        a = agg.setdefault(r["split"], [0.0, 0, 0.0, 0.0])
        a[0] += nll; a[1] += n; a[2] += kld; a[3] += agree
        del logits, lp
    return agg, refs


def summarize(agg):
    out = {}
    tot = [0.0, 0, 0.0, 0.0]
    for s, a in list(agg.items()) + [("all", None)]:
        if a is None:
            a = tot
        else:
            for k in range(4):
                tot[k] += a[k]
        out[s] = {"tokens": a[1], "loss": round(a[0] / a[1], 5),
                  "ppl": round(math.exp(a[0] / a[1]), 4),
                  "mean_kld": round(a[2] / a[1], 6),
                  "top1_agree": round(a[3] / a[1], 5)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="merged bf16 dir, or a hub id")
    ap.add_argument("--name", required=True)
    ap.add_argument("--max-length", type=int, default=3072)
    ap.add_argument("--only", default=None, help="comma-separated variant labels")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    pad, _ = pick_pad(tok)
    tok.pad_token = pad
    rows = []
    for split in ("val", "test"):
        rs, st = build_pairs(tok, split, a.max_length)
        assert st["truncated"] == 0, st
        for r in rs:
            r["split"] = split
        rows += rs
    print("%s: %d rows (val+test), %d completion tokens" % (
        a.name, len(rows), sum(sum(r["completion_mask"]) for r in rows)), flush=True)

    out_path = os.path.join(ROOT, "experiments", "bnb_quant_%s.json" % a.name)
    results, ref = {}, None
    want = set(a.only.split(",")) if a.only else None
    for label, qkw in VARIANTS:
        if want and label not in want and label != "bf16":
            continue
        t0 = time.time()
        model = load(a.model, qkw)
        foot = model.get_memory_footprint() / 2**30
        agg, refs = score(model, rows, ref)
        if label == "bf16":
            ref = refs
        res = summarize(agg)
        res["footprint_gb"] = round(foot, 3)
        res["seconds"] = round(time.time() - t0, 1)
        results[label] = res
        al = res["all"]
        print("  %-7s footprint %.2f GB | loss %.4f ppl %.3f | KLD %.5f | top1 %.4f | %.0fs"
              % (label, foot, al["loss"], al["ppl"], al["mean_kld"], al["top1_agree"],
                 res["seconds"]), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        json.dump({"model": a.model, "name": a.name, "max_length": a.max_length,
                   "metric_tokens": "assistant completion only, val+test of training/data_v2",
                   "torch": torch.__version__, "ts": time.strftime("%Y-%m-%d %H:%M"),
                   "results": results},
                  open(out_path, "w", encoding="utf-8"), indent=1)
    print("results -> %s" % out_path)


if __name__ == "__main__":
    main()
