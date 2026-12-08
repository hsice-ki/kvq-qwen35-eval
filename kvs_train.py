#!/usr/bin/env python3
"""
kvs_train.py - train a small linear K adapter so shared layers can re-use an earlier layer's K.

For every layer that shares K (per the plan), the stored pre-RoPE K of its source layer goes through
a learned linear map (init = identity = plain sharing), then RoPE at the shared layer's own positions.
Only these maps train. Loss = KL(normal model || shared model) on the final distribution.
Teacher = the same frozen model with sharing off. Eval at the start and end uses kvs_eval.compare.

  python kvs_train.py --model PATH --text moby.txt --plan pair@k --steps 400
"""
import argparse
import random
import time

import torch
from torch.utils.checkpoint import checkpoint

import kvs_eval as ke


class KAdapter(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.lin = torch.nn.Linear(dim, dim, dtype=torch.float32)
        with torch.no_grad():
            self.lin.weight.copy_(torch.eye(dim))
            self.lin.bias.zero_()

    def forward(self, k):  # k: [B, H, T, D]
        B, H, T, D = k.shape
        x = k.transpose(1, 2).reshape(B, T, H * D).float()
        return self.lin(x).to(k.dtype).reshape(B, T, H, D).transpose(1, 2)


class LoRALinear(torch.nn.Module):
    """base(x) + scale * B(A(x)); B starts at zero so training starts from the plain model."""

    on = True  # class-wide switch: the teacher pass must run without LoRA

    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.A = torch.nn.Parameter(torch.randn(rank, base.in_features, dtype=torch.float32) / base.in_features ** 0.5)
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32))
        self.scale = alpha / rank

    def forward(self, x):
        if not LoRALinear.on:
            return self.base(x)
        return self.base(x) + ((x.float() @ self.A.T) @ self.B.T * self.scale).to(x.dtype)


def hidden(model, ids):  # like kvs_eval.final_hidden but with autograd
    head, cap = model.lm_head, ke._Capture()
    model.lm_head = cap
    try:
        model(input_ids=ids, use_cache=False)
    finally:
        model.lm_head = head
    return cap.h[0]


def _kl(hr, hq, W):
    lr = torch.log_softmax((hr @ W.T).float(), -1)
    lq = torch.log_softmax((hq @ W.T).float(), -1)
    return (lr.exp() * (lr - lq)).sum()


def kl_loss(h_ref, h_q, W, chunk=512):
    tot = 0.0
    for i in range(0, h_ref.shape[0], chunk):
        tot = tot + checkpoint(_kl, h_ref[i:i + chunk], h_q[i:i + chunk], W, use_reentrant=False)
    return tot / h_ref.shape[0]


def evaluate(model, kv, cfg, none_cfg, ids_list, Wf):
    out = {"kl": 0.0, "top1": 0.0, "nll_q": 0.0, "nll_r": 0.0}
    for ids in ids_list:
        kv.set(none_cfg)
        LoRALinear.on = False
        hr = ke.final_hidden(model, ids)
        LoRALinear.on = True
        kv.set(cfg)
        hq = ke.final_hidden(model, ids)
        m = ke.compare(hr, hq, Wf, ids)
        for k in out:
            out[k] += m[k] / len(ids_list)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--plan", default="pair@k")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-len", type=int, default=8192)
    ap.add_argument("--eval-windows", type=int, default=2)
    ap.add_argument("--lora-rank", type=int, default=0, help="LoRA on q_proj/o_proj of the shared layers (0 = off)")
    ap.add_argument("--save", default="kvs_adapter.pt")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    dev = "cuda"
    model = ke.load_model(a.model, torch.bfloat16, dev)
    for p in model.parameters():
        p.requires_grad_(False)
    ids_all = AutoTokenizer.from_pretrained(a.model)(open(a.text, encoding="utf-8", errors="ignore").read(),
                                                     return_tensors="pt").input_ids
    ev_n = a.eval_len * a.eval_windows
    if ids_all.shape[1] < ev_n + 4 * a.seq_len:
        raise SystemExit("text too short")
    ev_ids = [ids_all[:, w * a.eval_len:(w + 1) * a.eval_len].to(dev) for w in range(a.eval_windows)]
    train_ids = ids_all[:, ev_n:]  # eval windows are never trained on

    kv = ke.KVShare(model, {"none": lambda x: x})
    cfg, none_cfg = ke.parse_config(a.plan, kv.n), ke.parse_config("none", kv.n)
    shared = [o for o in range(kv.n) if cfg["src_k"][o] != o]
    attn = kv.layers[0]
    dim = model.config.text_config.num_key_value_heads * model.config.text_config.head_dim \
        if hasattr(model.config, "text_config") else model.config.num_key_value_heads * model.config.head_dim
    kv.adapt = torch.nn.ModuleDict({str(o): KAdapter(dim) for o in shared}).to(dev)
    kv.adapt = {o: kv.adapt[str(o)] for o in shared}  # ordinal-keyed view
    params = [p for m in kv.adapt.values() for p in m.parameters()]
    lora = {}
    if a.lora_rank:
        for o in shared:
            at = kv.layers[o]
            at.q_proj = LoRALinear(at.q_proj, a.lora_rank, 2 * a.lora_rank).to(dev)
            at.o_proj = LoRALinear(at.o_proj, a.lora_rank, 2 * a.lora_rank).to(dev)
            lora[str(o)] = torch.nn.ModuleList([at.q_proj, at.o_proj])
            params += [p for n, p in lora[str(o)].named_parameters() if n.endswith((".A", ".B"))]
    print(f"plan {a.plan}: shared layers {shared}, adapter dim {dim}, params {sum(p.numel() for p in params)/1e6:.2f}M")
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    Wb = model.get_output_embeddings().weight.detach()
    Wf = Wb.float()

    base = evaluate(model, kv, cfg, none_cfg, ev_ids, Wf)
    print(f"BEFORE (identity adapter = plain sharing): KL {base['kl']:.4f} top1 {100*base['top1']:.2f}% PPL {torch.exp(torch.tensor(base['nll_q'])):.2f}", flush=True)

    rng = random.Random(0)
    T = train_ids.shape[1]
    t0 = time.time()
    for step in range(a.steps):
        run = 0.0
        for _ in range(a.accum):
            s = rng.randrange(0, T - a.seq_len)
            ids = train_ids[:, s:s + a.seq_len].to(dev)
            kv.set(none_cfg)
            LoRALinear.on = False
            with torch.no_grad():
                hr = hidden(model, ids)
            LoRALinear.on = True
            kv.set(cfg)
            loss = kl_loss(hr, hidden(model, ids), Wb) / a.accum
            loss.backward()
            run += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()
        if step % 10 == 0 or step == a.steps - 1:
            print(f"step {step+1}/{a.steps} loss {run:.4f} {time.time()-t0:.0f}s maxmem {torch.cuda.max_memory_allocated()/2**30:.1f}GB", flush=True)

    torch.save({"adapt": {str(o): m.state_dict() for o, m in kv.adapt.items()},
                "lora": {k: {n: p for n, p in m.state_dict().items() if n.endswith((".A", ".B"))} for k, m in lora.items()}}, a.save)
    after = evaluate(model, kv, cfg, none_cfg, ev_ids, Wf)
    print(f"AFTER: KL {after['kl']:.4f} top1 {100*after['top1']:.2f}% PPL {torch.exp(torch.tensor(after['nll_q'])):.2f} "
          f"(normal PPL {torch.exp(torch.tensor(after['nll_r'])):.2f})")
    kv.remove()


if __name__ == "__main__":
    main()
