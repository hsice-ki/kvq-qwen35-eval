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


class Adapter(torch.nn.Module):
    """Maps a source layer's K (pre-RoPE, [B,H,T,D]) or V ([B,T,H*D]) to the shared layer's.
    linear: identity-initialised linear map. mlp: the same plus a zero-initialised residual MLP."""

    def __init__(self, dim, kind="linear"):
        super().__init__()
        self.lin = torch.nn.Linear(dim, dim, dtype=torch.float32)
        with torch.no_grad():
            self.lin.weight.copy_(torch.eye(dim))
            self.lin.bias.zero_()
        self.mlp = None
        if kind == "mlp":
            self.mlp = torch.nn.Sequential(torch.nn.Linear(dim, 2 * dim), torch.nn.GELU(), torch.nn.Linear(2 * dim, dim))
            torch.nn.init.zeros_(self.mlp[2].weight)
            torch.nn.init.zeros_(self.mlp[2].bias)

    def forward(self, t):
        four = t.dim() == 4
        if four:
            B, H, T, D = t.shape
            x = t.transpose(1, 2).reshape(B, T, H * D)
        else:
            x = t
        x = x.float()
        y = self.lin(x)
        if self.mlp is not None:
            y = y + self.mlp(x)
        y = y.to(t.dtype)
        return y.reshape(B, T, H, D).transpose(1, 2) if four else y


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


REUSE_PREFIX = True  # run the leading frozen decoder layers once per batch and reuse them for the student pass


class _Skip(torch.nn.Module):
    """Stands in for a skipped decoder layer: passes the hidden state through, or returns the cached one."""

    def __init__(self, out=None):
        super().__init__()
        self.out = out

    def forward(self, hidden_states, *a, **k):
        return hidden_states if self.out is None else self.out


def decoder_layers(model):
    for m in model.modules():
        if isinstance(m, torch.nn.ModuleList) and len(m) > 1 and all(hasattr(x, "mlp") for x in m):
            return m
    return None


def prefix_len(model, kv, cfg, src_mods, mlp_lora_layers=()):
    """Number of leading decoder layers that compute the same thing in the teacher and the student pass.
    Stops before the first layer that is shared, quantized, LoRA-wrapped or used as a sharing source
    (the source layer must run in the student pass so its K/V reach the shared layer). 0 = no reuse.
    Not used for Qwen4 models."""
    c = model.config
    types = " ".join(str(getattr(x, "model_type", "")) for x in (c, getattr(c, "text_config", None)) if x is not None)
    layers = decoder_layers(model)
    if not REUSE_PREFIX or "qwen4" in types or layers is None:
        return 0
    pos = {}
    for i, layer in enumerate(layers):
        for m in layer.modules():
            pos.setdefault(id(m), i)
    fk, fv = cfg["fmt"], cfg["fmt_v"]
    first = len(layers)
    for o in range(kv.n):
        quant = any((f[o] if isinstance(f, list) else f) != "none" for f in (fk, fv))
        if quant or cfg["src_k"][o] != o or cfg["src_v"][o] != o:
            for x in (o, cfg["src_k"][o], cfg["src_v"][o]):
                first = min(first, pos[id(kv.layers[x])])
    for m in list(src_mods) + list(mlp_lora_layers):
        first = min(first, pos[id(m)])
    return first


def teacher_hidden(model, ids, layers, n_pre):
    """Teacher pass; also returns the hidden state entering decoder layer n_pre (None if n_pre is 0)."""
    box = {}
    hd = layers[n_pre].register_forward_pre_hook(lambda m, args: box.setdefault("h", args[0])) if n_pre else None
    try:
        h = hidden(model, ids)
    finally:
        if hd:
            hd.remove()
    return h, box.get("h")


def student_hidden(model, ids, layers, n_pre, h_pre):
    """Student pass that skips the first n_pre decoder layers, starting from the teacher's hidden state."""
    if not n_pre:
        return hidden(model, ids)
    saved = [layers[i] for i in range(n_pre)]
    for i in range(n_pre):
        layers[i] = _Skip(h_pre if i == n_pre - 1 else None)
    try:
        return hidden(model, ids)
    finally:
        for i, m in enumerate(saved):
            layers[i] = m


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
    ap.add_argument("--src-lora", action="store_true", help="also LoRA the source layers' k_proj/v_proj (needs --lora-rank)")
    ap.add_argument("--mlp-lora", action="store_true", help="also LoRA the MLP (gate/up/down) of the shared layers' decoder layers")
    ap.add_argument("--adapter", default="linear", choices=["linear", "mlp"])
    ap.add_argument("--fmt", default="none", help="fake-quantize the stored K/V (kvq_eval format, e.g. nvfp4, q8_0, or K/V like nvfp4/fp8); "
                    "STE in training. Comma list is allowed with --eval-only: each entry is evaluated")
    ap.add_argument("--load", help="adapter checkpoint written by --save")
    ap.add_argument("--eval-only", action="store_true", help="skip training, just evaluate (with --load or plain sharing)")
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

    fmts, bits = {"none": lambda x: x}, {"none": 16}
    fmt_list = a.fmt.split(",")
    if len(fmt_list) > 1 and not a.eval_only:
        raise SystemExit("a comma list of formats needs --eval-only")
    names = {x for f in fmt_list for x in f.replace(":", "/").split("/")} - {"none"}
    if names:
        import kvq_eval
        for x in names:
            fmts[x] = (lambda f: lambda t: t + (f(t) - t).detach())(kvq_eval.FORMATS[x])  # straight-through
            bits[x] = kvq_eval.BITS[x]
    src_mods = []
    if a.src_lora:  # wrap before KVShare so its v_proj hook sees the LoRA output (what the cache stores)
        at_all = sorted([m for m in model.modules() if hasattr(m, "k_proj") and hasattr(m, "v_proj") and hasattr(m, "layer_idx")],
                        key=lambda m: m.layer_idx)
        c0 = ke.parse_config(a.plan, len(at_all))
        for r in sorted({c0[k][o] for k in ("src_k", "src_v") for o in range(len(at_all)) if c0[k][o] != o}):
            at_all[r].k_proj = LoRALinear(at_all[r].k_proj, a.lora_rank, 2 * a.lora_rank).to(dev)
            at_all[r].v_proj = LoRALinear(at_all[r].v_proj, a.lora_rank, 2 * a.lora_rank).to(dev)
            src_mods += [at_all[r].k_proj, at_all[r].v_proj]
    kv = ke.KVShare(model, fmts)
    cfgs = [ke.parse_config(a.plan + ("" if f == "none" else "+" + f), kv.n) for f in fmt_list]
    cfg = cfgs[0]
    none_cfg = ke.parse_config("none", kv.n)
    shared_k = [o for o in range(kv.n) if cfg["src_k"][o] != o]
    shared_v = [o for o in range(kv.n) if cfg["src_v"][o] != o]
    shared = sorted(set(shared_k + shared_v))
    cfgm = model.config.text_config if hasattr(model.config, "text_config") else model.config
    dim = cfgm.num_key_value_heads * cfgm.head_dim
    kv.adapt = {o: Adapter(dim, a.adapter).to(dev) for o in shared_k}
    kv.adapt_v = {o: Adapter(dim, a.adapter).to(dev) for o in shared_v}
    mods = list(kv.adapt.values()) + list(kv.adapt_v.values())
    params = [p for m in mods for p in m.parameters()]
    lora = {}
    if a.lora_rank:
        for o in shared:
            at = kv.layers[o]
            at.q_proj = LoRALinear(at.q_proj, a.lora_rank, 2 * a.lora_rank).to(dev)
            at.o_proj = LoRALinear(at.o_proj, a.lora_rank, 2 * a.lora_rank).to(dev)
            lora[str(o)] = torch.nn.ModuleList([at.q_proj, at.o_proj])
            params += [p for n, p in lora[str(o)].named_parameters() if n.endswith((".A", ".B"))]
    for m in src_mods:
        params += [m.A, m.B]
    if a.mlp_lora:
        for o in shared:
            dec = next(m for m in model.modules() if getattr(m, "self_attn", None) is kv.layers[o])
            for nm in ("gate_proj", "up_proj", "down_proj"):
                setattr(dec.mlp, nm, LoRALinear(getattr(dec.mlp, nm), a.lora_rank, 2 * a.lora_rank).to(dev))
            lora[f"m{o}"] = torch.nn.ModuleList([getattr(dec.mlp, nm) for nm in ("gate_proj", "up_proj", "down_proj")])
            params += [p for n, p in lora[f"m{o}"].named_parameters() if n.endswith((".A", ".B"))]
    print(f"src-lora layers: {len(src_mods) // 2}")
    print(f"plan {a.plan}: K-shared {shared_k}, V-shared {shared_v}, {a.adapter} adapters, dim {dim}, "
          f"params {sum(p.numel() for p in params)/1e6:.2f}M, fmt {a.fmt}")
    if a.load:
        ck = torch.load(a.load, map_location=dev)
        for o, m in kv.adapt.items():
            m.load_state_dict(ck["adapt"][str(o)])
        for o, m in kv.adapt_v.items():
            m.load_state_dict(ck["adapt_v"][str(o)])
        for k, m in lora.items():
            m.load_state_dict(ck["lora"][k], strict=False)
        for i, m in enumerate(src_mods):
            m.A.data.copy_(ck["src_lora"][i]["A"]); m.B.data.copy_(ck["src_lora"][i]["B"])
    layers = decoder_layers(model)
    n_pre = prefix_len(model, kv, cfg, src_mods, [m for k, ml in lora.items() if k.startswith("m") for m in ml])
    print(f"reusing the first {n_pre} of {len(layers) if layers is not None else '?'} decoder layers from the teacher pass", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0) if params else None
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps) if opt else None
    Wb = model.get_output_embeddings().weight.detach()
    Wf = Wb.float()

    if a.eval_only:
        for f, c in zip(fmt_list, cfgs):
            r = evaluate(model, kv, c, none_cfg, ev_ids, Wf)
            size = 100 * ke.kv_size_fraction(c, kv.n, tuple([bits[x] for x in v] if isinstance(v, list) else bits[v] for v in (c["fmt"], c["fmt_v"])))
            print(f"EVAL-ONLY plan {a.plan} fmt {f} size {size:.1f}% KL {r['kl']:.4f} top1 {100*r['top1']:.2f}% "
                  f"PPL {torch.exp(torch.tensor(r['nll_q'])):.2f}", flush=True)
        return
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
                hr, h_pre = teacher_hidden(model, ids, layers, n_pre)
            LoRALinear.on = True
            kv.set(cfg)
            loss = kl_loss(hr, student_hidden(model, ids, layers, n_pre, h_pre), Wb) / a.accum
            loss.backward()
            run += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()
        if step % 10 == 0 or step == a.steps - 1:
            print(f"step {step+1}/{a.steps} loss {run:.4f} {time.time()-t0:.0f}s maxmem {torch.cuda.max_memory_allocated()/2**30:.1f}GB", flush=True)

    torch.save({"adapt": {str(o): m.state_dict() for o, m in kv.adapt.items()},
                "adapt_v": {str(o): m.state_dict() for o, m in kv.adapt_v.items()},
                "src_lora": [{"A": m.A.data, "B": m.B.data} for m in src_mods],
                "lora": {k: {n: p for n, p in m.state_dict().items() if n.endswith((".A", ".B"))} for k, m in lora.items()}}, a.save)
    after = evaluate(model, kv, cfg, none_cfg, ev_ids, Wf)
    print(f"AFTER: KL {after['kl']:.4f} top1 {100*after['top1']:.2f}% PPL {torch.exp(torch.tensor(after['nll_q'])):.2f} "
          f"(normal PPL {torch.exp(torch.tensor(after['nll_r'])):.2f})")
    kv.remove()


if __name__ == "__main__":
    main()
