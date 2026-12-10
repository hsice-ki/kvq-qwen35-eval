#!/usr/bin/env python3
"""
ci_real_model.py - checks on the real Qwen3.5-0.8B checkpoint, run locally on a GPU (fp32), not in CI.

  ./test_gpu.sh                                 # syncs this tree to gpu-server and runs these plus the selftests

  python ci_real_model.py                       # downloads Qwen/Qwen3.5-0.8B and wikitext-2 test from the HF Hub
  python ci_real_model.py --model PATH --text FILE

Hardware-independent checks only (no thresholds tuned to one GPU):
  1. hooks with the identity format reproduce the plain model exactly
  2. on real text the error ordering is q8_0 < nvfp4 < mxfp4 (KL), and q8_0 keeps top-1 above 95%
  3. learned K/V scales fold into the real weights: the unquantized output is unchanged and the quantized
     output equals the wrapper's
  4. a bf16 window covering the whole sequence reproduces the reference (kvq_qat.Window)
"""
import argparse
import sys

import torch

import kvq_eval
import kvq_qat
import kvs_eval as E


def wikitext():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
    return "".join(pq.read_table(p).column("text").to_pylist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--text", help="plain-text file (default: wikitext-2 test from the HF Hub)")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    torch.manual_seed(0)
    model = E.load_model(a.model, torch.float32, a.device)
    text = open(a.text, encoding="utf-8", errors="ignore").read() if a.text else wikitext()
    ids = AutoTokenizer.from_pretrained(a.model)(text, return_tensors="pt").input_ids[:, :a.seq_len].to(a.device)
    if ids.shape[1] < a.seq_len:
        sys.exit("text too short")
    W = model.get_output_embeddings().weight.detach()
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + msg, flush=True)
        ok &= bool(cond)

    h_plain = E.final_hidden(model, ids)
    fmts = {"none": lambda x: x}
    fmts.update(kvq_eval.FORMATS)
    kv = E.KVShare(model, fmts)
    none = E.parse_config("none", kv.n)
    kv.set(none)
    h_ref = E.final_hidden(model, ids)
    check(torch.equal(h_ref, h_plain), "1. identity format through the hooks == plain model")

    kl = {}
    for f in ("q8_0", "nvfp4", "mxfp4"):
        kv.set(E.parse_config(f"none+{f}", kv.n))
        m = E.compare(h_ref, E.final_hidden(model, ids), W, ids)
        kl[f] = m["kl"]
        print(f"   {f}: KL {m['kl']:.5f} top-1 {100 * m['top1']:.2f}%")
        if f == "q8_0":
            check(m["top1"] > 0.95, f"2a. q8_0 top-1 {100 * m['top1']:.2f}% > 95%")
    check(kl["q8_0"] < kl["nvfp4"] < kl["mxfp4"], "2b. KL ordering q8_0 < nvfp4 < mxfp4")
    kv.remove()

    # 3. fold random learned scales into the real weights
    fmts = {"none": lambda x: x}
    kv = E.KVShare(model, fmts)
    sm = kvq_qat.Smooth(kv.layers, model.config.get_text_config())
    with torch.no_grad():
        sm.pk.normal_(0, 0.3)
        sm.pv.normal_(0, 0.3)
    fq = lambda x: kvq_eval.fq_lm(x, 4)
    fmts["q"] = sm.wrap(kv, fq)
    kv.set(E.parse_config("none+q", kv.n))
    h_wrap = E.final_hidden(model, ids)
    sm.fold()
    fmts["q"] = fq
    h_fold_q = E.final_hidden(model, ids)
    kv.set(none)
    h_fold = E.final_hidden(model, ids)
    rel = lambda x, y: float((x - y).abs().max() / y.abs().max())
    check(rel(h_fold, h_ref) < 1e-4, f"3a. folded model, no quantization: change {rel(h_fold, h_ref):.2e} < 1e-4")
    # 3b. not max-abs: a float-ulp difference in x*s can flip an FP8 block-scale rounding or a codeword, which
    # grows through 24 layers (#85). Compare distributions: the two quantized models must be far closer to each
    # other than either is to the unquantized model.
    k_wrap = E.compare(h_ref, h_wrap, W, ids)["kl"]
    k_fold = E.compare(h_ref, h_fold_q, W, ids)["kl"]
    k_pair = E.compare(h_wrap, h_fold_q, W, ids)["kl"]
    print(f"   lm4 KL vs unquantized: wrapper {k_wrap:.5f}, folded {k_fold:.5f}; wrapper vs folded {k_pair:.6f}")
    check(k_pair < 0.1 * k_wrap and abs(k_fold - k_wrap) < 0.1 * k_wrap,
          "3b. folded + plain lm4 matches wrapper + lm4 (pair KL and KL gap under 10% of the quantization KL)")
    kv.remove()

    # 4. window covering everything == reference (fresh model: step 3 changed the weights)
    model = E.load_model(a.model, torch.float32, a.device)
    fmts = {"none": lambda x: x, "nvfp4": kvq_eval.FORMATS["nvfp4"]}
    kv = E.KVShare(model, fmts)
    win = kvq_qat.Window(model, kv, fmts, a.seq_len, 0)
    kv.set(E.parse_config("none+nvfp4", kv.n))
    m = E.compare(h_ref, E.final_hidden(model, ids), W, ids)
    check(m["kl"] < 1e-6 and m["top1"] == 1.0, f"4. full bf16 window over nvfp4: KL {m['kl']:.2e}, top-1 {100 * m['top1']:.2f}%")
    win.remove()
    kv.remove()

    print("REAL-MODEL CHECKS", "OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
