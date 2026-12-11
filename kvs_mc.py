"""Multiple-choice accuracy (ARC-Easy, HellaSwag) under cache formats, log-likelihood scoring.

  python kvs_mc.py --model M --arc data/arc/ARC-Easy/test-*.parquet --hs data/hs/data/validation-*.parquet \
      --n 500 --configs "none,none+nvfp4/fp8" --report mc.md
Each option is scored by the summed log-prob of its tokens (acc) and the sum divided by its character length
(acc_norm). Prints accuracy and, per config, how many questions flip vs bf16.
"""
import argparse
import re
import time

import pyarrow.parquet as pq
import torch

import kvs_eval as E


def hs_prep(t):
    t = t.strip().replace(" [title]", ". ")
    t = re.sub(r"\[.*?\]", "", t)
    return t.replace("  ", " ")


def load_arc(path, n):
    out = []
    for r in pq.read_table(path).to_pylist()[:n]:
        labels, texts = r["choices"]["label"], r["choices"]["text"]
        out.append((f"Question: {r['question']}\nAnswer:", [" " + t for t in texts], labels.index(r["answerKey"])))
    return out


def load_hs(path, n):
    out = []
    for r in pq.read_table(path).to_pylist()[:n]:
        ctx = r["ctx_a"] + " " + r["ctx_b"].capitalize()
        out.append((hs_prep(r["activity_label"] + ": " + ctx), [" " + hs_prep(e) for e in r["endings"]], int(r["label"])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arc")
    ap.add_argument("--hs")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--configs", required=True)
    ap.add_argument("--head-bf16", action="store_true")
    ap.add_argument("--batch", type=int, default=1, help="sequences per forward (right-padded; needed for the streamed Qwen4)")
    ap.add_argument("--report", default="mc.md")
    ap.add_argument("--lora", help="LoRA adapters from kvq_qat.py (applied to every config, including none)")
    ap.add_argument("--recent", type=int, default=0, help="keep the last N tokens' K/V in bf16 (kvq_qat.Window)")
    ap.add_argument("--sink", type=int, default=0, help="keep the first N tokens' K/V in bf16")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"], help="float32: check whether two code paths give identical answers (#84)")
    ap.add_argument("--preds", help="write gold and per-config predictions (acc and acc_norm) to this json for paired tests")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = E.load_model(a.model, getattr(torch, a.dtype), "cuda")
    if a.lora:
        import kvq_qat
        kvq_qat.load_lora(model, a.lora)
    W = model.get_output_embeddings().weight.detach()
    if not a.head_bf16:
        W = W.float()
    import kvq_eval
    fmts = {"none": lambda x: x}
    fmts.update(kvq_eval.FORMATS)
    kv = E.KVShare(model, fmts)
    if a.recent or a.sink:
        import kvq_qat
        kvq_qat.Window(model, kv, fmts, a.recent, a.sink)
    cfgs = [E.parse_config(c.strip(), kv.n) for c in a.configs.split(",")]
    sets = {}
    if a.arc:
        sets["ARC-Easy"] = load_arc(a.arc, a.n)
    if a.hs:
        sets["HellaSwag"] = load_hs(a.hs, a.n)

    def score_all(items):
        """items: list of (ctx, opt). Right-padded batches: causal layers never see the padding."""
        enc = []
        for ctx, opt in items:
            c = tok(ctx, add_special_tokens=False).input_ids
            o = tok(opt, add_special_tokens=False).input_ids
            enc.append((c, o))
        order = sorted(range(len(enc)), key=lambda i: len(enc[i][0]) + len(enc[i][1]))
        out = [0.0] * len(enc)
        for b in range(0, len(order), a.batch):
            idx = order[b:b + a.batch]
            L = max(len(enc[i][0]) + len(enc[i][1]) for i in idx)
            x = torch.zeros(len(idx), L, dtype=torch.long, device="cuda")
            for r, i in enumerate(idx):
                x[r, :len(enc[i][0]) + len(enc[i][1])] = torch.tensor(enc[i][0] + enc[i][1])
            hb = E.final_hidden(model, x, batch=True)
            for r, i in enumerate(idx):
                c, o = enc[i]
                h = hb[r, len(c) - 1:len(c) + len(o) - 1]
                lp = torch.log_softmax((h.to(W.dtype) @ W.T).float(), -1)
                out[i] = float(lp.gather(-1, torch.tensor(o, device="cuda").unsqueeze(-1)).sum())
        return out

    t0 = time.time()
    rows, preds, saved = [], {}, {}
    for name, data in sets.items():
        for cfg in cfgs:
            kv.set(cfg)
            acc = accn = 0
            pr, pa = [], []
            flat = [(ctx, o) for ctx, opts, _ in data for o in opts]
            sc = score_all(flat)
            k = 0
            for ctx, opts, gold in data:
                s = sc[k:k + len(opts)]
                k += len(opts)
                p = max(range(len(s)), key=lambda i: s[i])
                pn = max(range(len(s)), key=lambda i: s[i] / len(opts[i]))
                acc += int(p == gold)
                accn += int(pn == gold)
                pr.append(pn)
                pa.append(p)
            preds[(name, cfg["label"])] = pr
            saved.setdefault(name, {"gold": [g for _, _, g in data], "cfgs": {}})["cfgs"][cfg["label"]] = {"acc_norm": pr, "acc": pa}
            ref = preds[(name, cfgs[0]["label"])]
            flips = sum(x != y for x, y in zip(pr, ref))
            rows.append((name, cfg["label"], 100 * acc / len(data), 100 * accn / len(data), flips, len(data)))
            print(rows[-1], f"({time.time() - t0:.0f}s)", flush=True)
    out = ["| set | config | acc | acc_norm | answers changed vs first config | n |", "|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r[0]} | {r[1]} | {r[2]:.1f} | {r[3]:.1f} | {r[4]} | {r[5]} |")
    if a.preds:
        import json
        json.dump(saved, open(a.preds, "w"))
    open(a.report, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
