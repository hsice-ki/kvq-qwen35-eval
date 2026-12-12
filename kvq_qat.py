#!/usr/bin/env python3
"""
kvq_qat.py - quantization-aware training for a low-bit KV cache on Qwen3.5.

Every full-attention layer stores K (after RoPE) and V in a fake-quantized format (kvq_eval.FORMATS).
Rounding is passed straight through in the backward pass (STE). Only LoRA adapters train, on the
projections chosen with --targets in the full-attention layers. Loss = KL(original model with a bf16
cache || adapted model with the quantized cache) over the next-token distribution, so the reference
never moves: BEFORE is plain post-training quantization, AFTER is QAT, both against the original model.

  python kvq_qat.py --model PATH --fmt tq4/tq3 --steps 300 --save qat.pt
  python kvq_qat.py --selftest            # LoRA/STE unit checks, no model

The saved adapters load into kvs_mc.py / kvs_passkey.py with --lora PATH.
"""
import argparse
import random
import re
import sys
import time

import torch
from torch.utils.checkpoint import checkpoint


class LoRALinear(torch.nn.Module):
    """base(x) + scale * B(A(x)); B starts at zero so training starts from the original model.
    rank 0 = full-rank delta: base(x) + B x with B the size of the weight (A is None)."""

    on = True  # class-wide switch: the reference pass runs without LoRA

    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.in_features, self.out_features = base.in_features, base.out_features
        dev = base.weight.device
        if rank == 0:
            self.A, self.scale = None, 1.0
            self.B = torch.nn.Parameter(torch.zeros(base.out_features, base.in_features, device=dev))
            return
        self.A = torch.nn.Parameter(torch.randn(rank, base.in_features, device=dev) / base.in_features ** 0.5)
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, rank, device=dev))
        self.scale = alpha / rank

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        if not LoRALinear.on:
            return self.base(x)
        d = x.float() if self.A is None else x.float() @ self.A.T
        return self.base(x) + (d @ self.B.T * self.scale).to(x.dtype)


def ste(f):
    """Forward: f(x). Backward: identity (straight-through estimator)."""
    return lambda x: x + (f(x) - x).detach()


def add_lora(layers, targets, rank, mlps=()):
    """Wrap <t>_proj of each attention layer, and gate/up/down_proj of each MLP in mlps. Returns {name: LoRALinear}."""
    out = {}
    for o, at in enumerate(layers):
        for t in targets:
            m = LoRALinear(getattr(at, f"{t}_proj"), rank, 2 * rank)
            setattr(at, f"{t}_proj", m)
            out[f"{o}.{t}"] = m
    for i, mlp in enumerate(mlps):
        for t in ("gate", "up", "down"):
            m = LoRALinear(getattr(mlp, f"{t}_proj"), rank, 2 * rank)
            setattr(mlp, f"{t}_proj", m)
            out[f"mlp{i}.{t}"] = m
    return out


class Window:
    """Keep the last `recent` tokens and the first `sink` tokens of the cache in full precision.

    Each format call stashes its input (the unquantized K after RoPE, or V), and the attention function
    attends over [quantized K/V ; full K/V] with a mask: query t sees quantized key j only when
    sink <= j <= t - recent, and the full-precision key j only when j < sink or t - recent < j <= t.
    Teacher-forced (one forward over the whole sequence) only, like the sink variants in kvq_eval.
    """

    def __init__(self, model, kv, fmts, recent, sink):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        self.kv, self.recent, self.sink, self.full = kv, recent, sink, {}
        for name, f in list(fmts.items()):
            fmts[name] = self._stash(f)
        impl = kv.layers[0].config._attn_implementation
        self.table, self.impl, self.orig = ALL_ATTENTION_FUNCTIONS, impl, ALL_ATTENTION_FUNCTIONS[impl]
        ALL_ATTENTION_FUNCTIONS[impl] = self.attend

    def _stash(self, f):
        def g(x):
            self.full[(self.kv.cur, x.dim())] = x  # dim 4 = K [B,H,T,D] (post-RoPE call comes last), dim 3 = V [B,T,H*D]
            return f(x)
        return g

    def mask(self, T, device, t0=0):
        """Rows for queries t0..T-1 over keys 0..T-1, as [far | near]."""
        t = torch.arange(t0, T, device=device)[:, None]
        j = torch.arange(T, device=device)[None, :]
        near = (j <= t) & ((j > t - self.recent) | (j < self.sink))
        far = (j <= t) & ~near
        return torch.cat([far, near], 1)

    def attend(self, module, q, k, v, attention_mask, scaling=None, **kw):
        o = self.kv.ordinal[module.layer_idx]
        kf = self.full[(o, 4)]
        B, H, T, D = kf.shape
        vf = self.full[(o, 3)].view(B, T, H, D).transpose(1, 2).to(v.dtype)
        outs, c = [], 2048  # query chunks: the [T, 2T] mask and scores do not fit at long context
        for t0 in range(0, T, c):
            e = min(T, t0 + c)  # causal: queries < e only see keys < e
            outs.append(torch.nn.functional.scaled_dot_product_attention(
                q[:, :, t0:e], torch.cat([k[:, :, :e], kf[:, :, :e]], 2), torch.cat([v[:, :, :e], vf[:, :, :e]], 2),
                attn_mask=self.mask(e, q.device, t0), scale=scaling, enable_gqa=True))
        return torch.cat(outs, 2).transpose(1, 2).contiguous(), None

    def size(self, base, T):
        w = min(self.recent + self.sink, T) / T
        return base * (1 - w) + w

    def remove(self):
        self.table[self.impl] = self.orig


def fq_lm_lsq(x, bits, block, cb=None):
    """kvq_eval.fq_lm with the block scale kept in the graph (LSQ-style): only the codeword rounding and the
    FP8 rounding of the scale are straight-through, so a learned pre-scale gets a gradient via the block max.
    cb: optional learnable sorted codebook (replaces the Lloyd-Max one; gets a gradient through the lookup)."""
    import kvq_eval
    _, c, mids = kvq_eval._tq_consts(256, bits, x.device)
    if cb is not None:
        c, mids = cb, ((cb[1:] + cb[:-1]) / 2).detach()
    xb = x.float().reshape(-1, block)
    s = xb.abs().amax(-1, keepdim=True) / c[-1].detach()
    s = s + (s.clamp(max=448.0).to(torch.float8_e4m3fn).float() - s).detach()
    safe = torch.where(s > 0, s, torch.ones_like(s))
    u = xb / safe
    out = (u - u.detach() + c[torch.bucketize(u.detach(), mids)]) * safe
    return torch.where(s > 0, out, torch.zeros_like(out)).reshape(x.shape).to(x.dtype)


class Smooth(torch.nn.Module):
    """Learned per-channel scales that leave the bf16 model unchanged.

    K: quantize k*s and divide by s after. q.k is unchanged if q carries 1/s, and both fold into the
    (1 + weight) of k_norm / q_norm. Those weights are shared by all heads, so s is per head_dim channel,
    tied for each RoPE pair (i, i + rotary_dim/2). V: quantize v*s, divide by s; folds into v_proj rows and
    o_proj columns. After training, fold() writes the scales into the weights and the wrapper is removed.
    """

    def __init__(self, layers, cfg):
        super().__init__()
        self.layers = layers
        D = layers[0].head_dim
        hkv = layers[0].k_proj.out_features // D
        self.D, self.hkv = D, hkv
        prf = getattr(cfg, "partial_rotary_factor", None) or (getattr(cfg, "rope_parameters", None) or {}).get(
            "partial_rotary_factor", 1.0)  # transformers 5 keeps it in rope_parameters
        rot = int(D * prf)
        self.half, self.rot = rot // 2, rot
        self.pk = torch.nn.Parameter(torch.zeros(len(layers), D, device=layers[0].k_proj.weight.device))
        self.pv = torch.nn.Parameter(torch.zeros(len(layers), hkv * D, device=layers[0].k_proj.weight.device))

    def sk(self, o):
        p = self.pk[o]
        p = torch.cat([p[:self.half], p[:self.half], p[self.rot:]])  # tie RoPE pairs
        return p.exp()

    def sv(self, o):
        return self.pv[o].exp()

    def learn_codebooks(self):
        """One learnable Lloyd-Max-initialized codebook per (attention layer, K or V, bits)."""
        import kvq_eval
        dev = self.pk.device
        self.cb = torch.nn.ParameterDict({f"{o}{kind}{b}": torch.nn.Parameter(kvq_eval._lloyd_max_gauss(b).to(dev))
                                          for o in range(len(self.layers)) for kind in "kv" for b in (2, 3, 4)})

    @torch.no_grad()
    def sort_codebooks(self):
        for p in getattr(self, "cb", {}).values():
            p.copy_(p.sort().values)

    def wrap(self, kv, f, bits=None):
        """f(x) or, for lm formats (bits given), f(x, codebook-or-None)."""
        def g(x):
            kind = "k" if x.dim() == 4 else "v"
            s = self.sk(kv.cur) if kind == "k" else self.sv(kv.cur)
            if bits is None:
                y = f(x * s.to(x.dtype))
            else:
                cb = self.cb[f"{kv.cur}{kind}{bits}"] if hasattr(self, "cb") else None
                y = f(x * s.to(x.dtype), cb)
            return (y / s).to(x.dtype)
        return g

    @torch.no_grad()
    def fold(self):
        for o, at in enumerate(self.layers):
            sk, sv = self.sk(o).float(), self.sv(o).float()
            at.k_norm.weight.copy_((1 + at.k_norm.weight.float()) * sk - 1)
            at.q_norm.weight.copy_((1 + at.q_norm.weight.float()) / sk - 1)
            vp = at.v_proj.base if isinstance(at.v_proj, LoRALinear) else at.v_proj
            op = at.o_proj.base if isinstance(at.o_proj, LoRALinear) else at.o_proj
            vp.weight.copy_(vp.weight.float() * sv[:, None])
            if vp.bias is not None:
                vp.bias.copy_(vp.bias.float() * sv)
            groups = op.in_features // (self.hkv * self.D)  # q heads per kv head
            inv = (1 / sv).view(self.hkv, 1, self.D).expand(self.hkv, groups, self.D).reshape(-1)
            op.weight.copy_(op.weight.float() * inv[None, :])
            if isinstance(at.v_proj, LoRALinear):  # adapters on v_proj/o_proj must scale with the weights they add to
                at.v_proj.B.mul_(sv[:, None])
            if isinstance(at.o_proj, LoRALinear):
                t = at.o_proj
                (t.B if t.A is None else t.A).mul_(inv[None, :])
        self.pk.zero_()  # scales now live in the weights; the wrapper becomes a no-op
        self.pv.zero_()


def all_mlps(model):
    return [m for m in model.modules() if all(hasattr(m, f"{t}_proj") for t in ("gate", "up", "down"))]


def load_lora(model, path):
    """Attach adapters saved by this script to a freshly loaded model."""
    ck = torch.load(path, map_location="cpu")
    layers = sorted([m for m in model.modules() if hasattr(m, "k_proj") and hasattr(m, "v_proj")
                     and hasattr(m, "layer_idx")], key=lambda m: m.layer_idx)
    loras = add_lora(layers, ck["targets"], ck["rank"], all_mlps(model) if ck.get("mlp") else ())
    for k, m in loras.items():
        if m.A is not None:
            m.A.data.copy_(ck["lora"][k]["A"])
        m.B.data.copy_(ck["lora"][k]["B"])
    if ck.get("smooth") and "cb" in ck["smooth"]:
        # shortcut: kvs_mc/kvs_passkey quantize with kvq_eval.FORMATS, which has no per-layer codebooks; add them there to evaluate these
        raise SystemExit(f"{path} has learned codebooks, which kvs_mc.py / kvs_passkey.py cannot apply yet")
    if ck.get("smooth"):
        sm = Smooth(layers, model.config.get_text_config())
        sm.pk.data.copy_(ck["smooth"]["pk"])
        sm.pv.data.copy_(ck["smooth"]["pv"])
        sm.fold()
    print(f"loaded {path}: LoRA {ck['targets']} rank {ck['rank']}, smooth {bool(ck.get('smooth'))}, fmt {ck.get('fmt')}")
    return loras


def hidden(model, ids):
    import kvs_eval as E
    head, cap = model.lm_head, E._Capture()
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


def evaluate(model, kv, cfg, none_cfg, ids_list, Wf, lora_on=True):
    import kvs_eval as E
    out = {"kl": 0.0, "top1": 0.0, "nll_q": 0.0, "nll_r": 0.0}
    for ids in ids_list:
        kv.set(none_cfg)
        LoRALinear.on = False
        hr = E.final_hidden(model, ids)
        LoRALinear.on = lora_on
        kv.set(cfg)
        hq = E.final_hidden(model, ids)
        m = E.compare(hr, hq, Wf, ids)
        for k in out:
            out[k] += m[k] / len(ids_list)
    LoRALinear.on = True
    return out


def fmt_row(tag, m):
    ppl = float(torch.exp(torch.tensor(m["nll_q"])))
    return f"{tag}: KL {m['kl']:.5f} top1 {100 * m['top1']:.2f}% PPL {ppl:.3f}"


def selftest():
    ok = True
    base = torch.nn.Linear(8, 4)
    m = LoRALinear(base, 2, 4)
    x = torch.randn(3, 8)
    ok &= torch.allclose(m(x), base(x))  # B = 0 at init
    m0 = LoRALinear(base, 0, 0)
    ok &= torch.allclose(m0(x), base(x)) and m0.B.shape == base.weight.shape
    f = ste(torch.round)
    x = torch.randn(5, requires_grad=True)
    y = f(x)
    y.sum().backward()
    ok &= torch.equal(y, torch.round(x)) and torch.allclose(x.grad, torch.ones(5))
    w = Window.__new__(Window)
    w.recent, w.sink = 2, 1
    m = w.mask(6, "cpu")
    far, near = m[:, :6], m[:, 6:]
    ok &= torch.equal((far | near).int(), torch.tril(torch.ones(6, 6, dtype=torch.int)))  # causal, every key once
    ok &= not bool((far & near).any())
    ok &= near[5].tolist() == [True, False, False, False, True, True] and far[5].tolist() == [False, True, True, True, False, False]
    ok &= torch.equal(w.mask(6, "cpu", 4), m[4:])  # query-chunk rows match the full mask
    # Smooth: with random scales, (a) the quantized model with the wrapper equals the folded model with the plain
    # format, and (b) folding leaves the unquantized model unchanged. Tiny random Qwen3.5, fp32, CPU.
    try:
        import kvq_eval
        import kvs_eval as E
        model = E.tiny_model("cpu").float()
        ids = torch.randint(0, model.config.vocab_size, (1, 64), generator=torch.Generator().manual_seed(0))
        fq = lambda x: kvq_eval.fq_lm(x, 3)
        fmts = {"none": lambda x: x}
        attn = sorted([m for m in model.modules() if hasattr(m, "k_proj") and hasattr(m, "layer_idx")], key=lambda m: m.layer_idx)
        with torch.no_grad():  # full-rank deltas on every projection: fold() must scale the v/o ones too
            for m in add_lora(attn, ["q", "k", "v", "o"], 0).values():
                m.B.normal_(0, 0.02)
        kv = E.KVShare(model, fmts)
        sm = Smooth(kv.layers, model.config)
        with torch.no_grad():
            sm.pk.normal_(0, 0.5)
            sm.pv.normal_(0, 0.5)
        fmts["q"] = sm.wrap(kv, fq)
        kv.set(E.parse_config("none", kv.n))
        h0 = E.final_hidden(model, ids)
        kv.set(E.parse_config("none+q", kv.n))
        hq = E.final_hidden(model, ids)
        sm.fold()
        fmts["q"] = fq
        hq2 = E.final_hidden(model, ids)
        kv.set(E.parse_config("none", kv.n))
        h1 = E.final_hidden(model, ids)
        d_plain = float((h1 - h0).abs().max() / h0.abs().max())
        d_quant = float((hq2 - hq).abs().max() / hq.abs().max())
        print(f"smooth fold: bf16-path change {d_plain:.2e}, quantized-path change {d_quant:.2e}, "
              f"quant effect {float((hq - h0).abs().max() / h0.abs().max()):.2e}")
        ok &= d_plain < 1e-4 and d_quant < 1e-3
        kv.remove()
    except ImportError as e:
        print("smooth fold test skipped:", e)
    print("SELFTEST", "OK" if ok else "FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--train-text", default="wikitext.txt,code_tail.txt,gsm8k.txt,alice29.txt",
                    help="comma list; each text is sampled equally; eval windows are cut out of any text also used for eval")
    ap.add_argument("--eval-text", default="moby.txt,wikitext.txt", help="comma list; first --eval-windows windows of each")
    ap.add_argument("--fmt", default="tq4/tq3", help="K/V format(s), kvs_eval syntax: 'K/V', or per-layer a:b:c:d:e:f")
    ap.add_argument("--targets", default="k,v", help="LoRA on these projections of the full-attention layers: q,k,v,o")
    ap.add_argument("--rank", type=int, default=16, help="LoRA rank; 0 = train a full-rank delta of each weight")
    ap.add_argument("--wlr", type=float, default=None, help="learning rate of the LoRA/delta weights (default --lr)")
    ap.add_argument("--mlp", action="store_true", help="also LoRA gate/up/down_proj of every layer's MLP")
    ap.add_argument("--codebook", action="store_true",
                    help="learn one codebook per attention layer, K/V and bit-width for lm formats (stored with the format)")
    ap.add_argument("--smooth", action="store_true",
                    help="learn per-channel K/V scales that fold into k_norm/q_norm and v_proj/o_proj (no model drift)")
    ap.add_argument("--recent", type=int, default=0, help="keep the last N tokens' K/V in bf16 (KIVI-style window)")
    ap.add_argument("--sink", type=int, default=0, help="keep the first N tokens' K/V in bf16")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--eval-len", type=int, default=8192)
    ap.add_argument("--eval-windows", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", default="qat.pt")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if not a.model:
        sys.exit("--model is required")

    import kvq_eval
    import kvs_eval as E
    from transformers import AutoTokenizer
    torch.manual_seed(a.seed)
    dev = "cuda"
    model = E.load_model(a.model, torch.bfloat16, dev)
    for p in model.parameters():
        p.requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(a.model)
    read = lambda p: tok(open(p, encoding="utf-8", errors="ignore").read(), return_tensors="pt").input_ids
    n_ev = a.eval_len * a.eval_windows
    evals, train = {}, []
    for p in a.eval_text.split(","):
        ids = read(p)
        if ids.shape[1] < n_ev:
            sys.exit(f"{p}: too short for the eval windows")
        evals[p] = [ids[:, w * a.eval_len:(w + 1) * a.eval_len].to(dev) for w in range(a.eval_windows)]
    for p in a.train_text.split(","):
        ids = read(p)
        if p in evals:  # never train on the eval windows
            ids = ids[:, n_ev:]
        if ids.shape[1] < 2 * a.seq_len:
            sys.exit(f"{p}: too short to train on")
        train.append(ids)
    print("train texts (sampled equally):", ", ".join(f"{p} {t.shape[1]} tok" for p, t in zip(a.train_text.split(","), train)))

    # adapters first: KVShare hooks v_proj, and the hook must see the adapter's output so V is quantized whole
    targets = [t.strip() for t in a.targets.split(",") if t.strip()]
    attn = sorted([m for m in model.modules() if hasattr(m, "k_proj") and hasattr(m, "v_proj") and hasattr(m, "layer_idx")],
                  key=lambda m: m.layer_idx)
    loras = add_lora(attn, targets, a.rank, all_mlps(model) if a.mlp else ())
    fmts = {}
    kv = E.KVShare(model, fmts)
    smooth = Smooth(kv.layers, model.config.get_text_config()) if a.smooth or a.codebook else None
    if a.codebook:
        smooth.learn_codebooks()
    for k, f in kvq_eval.FORMATS.items():
        m = re.fullmatch(r"lm(\d)(?:_(\d+))?", k)
        if m and smooth:
            b, blk = int(m[1]), int(m[2] or 32)
            fmts[k] = smooth.wrap(kv, (lambda b, blk: lambda x, cb: fq_lm_lsq(x, b, blk, cb))(b, blk), b)
        else:
            fmts[k] = smooth.wrap(kv, ste(f)) if smooth and k != "none" else ste(f)  # the reference stays exact
    win = Window(model, kv, fmts, a.recent, a.sink) if a.recent or a.sink else None
    cfg, none_cfg = E.parse_config("none+" + a.fmt, kv.n), E.parse_config("none", kv.n)
    bits = tuple([kvq_eval.BITS[f] for f in x] if isinstance(x, list) else kvq_eval.BITS[x]
                 for x in (cfg["fmt"], cfg["fmt_v"]))
    size = E.kv_size_fraction(cfg, kv.n, bits)
    if win:
        print(f"window: recent {a.recent} + sink {a.sink} tokens in bf16; KV size {100 * size:.1f}% becomes "
              f"{100 * win.size(size, a.eval_len):.1f}% at {a.eval_len} tokens, {100 * win.size(size, 32768):.1f}% at 32768")
        size = win.size(size, a.eval_len)
    wparams = [p for m in loras.values() for p in (m.A, m.B) if p is not None]
    params = list(wparams)
    if a.smooth:
        params += [smooth.pk, smooth.pv]
    if a.codebook:
        params += list(smooth.cb.values())
    print(f"fmt {a.fmt} KV size {100 * size:.1f}% | LoRA {targets} rank {a.rank} on {kv.n} attention layers"
          f"{' + every MLP' if a.mlp else ''}, "
          f"{sum(p.numel() for p in params) / 1e6:.2f}M params", flush=True)

    Wb = model.get_output_embeddings().weight.detach()
    Wf = Wb.float()
    run_eval = lambda c, on: {p: evaluate(model, kv, c, none_cfg, w, Wf, lora_on=on) for p, w in evals.items()}
    before = run_eval(cfg, False)
    for p, m in before.items():
        print(fmt_row(f"BEFORE (post-training quant) {p}", m), flush=True)
    name = f"{a.model.rstrip('/').split('/')[-1]} | {a.fmt} r{a.recent} s{a.sink} | {100 * size:.1f}%"
    if a.steps == 0:
        print(f"RESULT | {name} | PTQ | " + " | ".join(f"{p} top1 {100 * m['top1']:.2f} KL {m['kl']:.5f}" for p, m in before.items()))
        return

    wlr = a.wlr if a.wlr is not None else a.lr
    rest = params[len(wparams):]
    groups = [g for g in ({"params": wparams, "lr": wlr}, {"params": rest, "lr": a.lr}) if g["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in groups], total_steps=a.steps, pct_start=0.05)
    rng = random.Random(a.seed)
    t0 = time.time()
    hist = []
    for step in range(a.steps):
        run = 0.0
        for _ in range(a.accum):
            src = train[rng.randrange(len(train))]
            s = rng.randrange(0, src.shape[1] - a.seq_len)
            ids = src[:, s:s + a.seq_len].to(dev)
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
        if smooth:
            smooth.sort_codebooks()
        sched.step()
        hist.append(run)
        if step % 20 == 0 or step == a.steps - 1:
            print(f"step {step + 1}/{a.steps} loss(20-step mean) {sum(hist[-20:]) / len(hist[-20:]):.5f} {time.time() - t0:.0f}s "
                  f"maxmem {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}GB", flush=True)

    sm_state = None
    if smooth:
        sm_state = {"pk": smooth.pk.detach().cpu().clone(), "pv": smooth.pv.detach().cpu().clone()}
        if a.codebook:
            sm_state["cb"] = {k: v.detach().cpu().clone() for k, v in smooth.cb.items()}
            import kvq_eval as _q
            moved = max(float((v.detach().cpu() - _q._lloyd_max_gauss(int(k[-1]))).abs().max()) for k, v in smooth.cb.items())
            print(f"learned codebooks: largest move from Lloyd-Max {moved:.3f}")
        sk = torch.stack([smooth.sk(o) for o in range(kv.n)]).detach()
        sv = torch.stack([smooth.sv(o) for o in range(kv.n)]).detach()
        print(f"learned scales: K {float(sk.min()):.3f}..{float(sk.max()):.3f}, V {float(sv.min()):.3f}..{float(sv.max()):.3f}")
        smooth.fold()  # evaluate the deployable model: scales folded into the weights
    torch.save({"targets": targets, "rank": a.rank, "fmt": a.fmt, "mlp": a.mlp, "smooth": sm_state,
                "lora": {k: {"A": None if m.A is None else m.A.detach().cpu(), "B": m.B.detach().cpu()}
                         for k, m in loras.items()}}, a.save)
    after, lora_only = run_eval(cfg, True), run_eval(none_cfg, True)
    for p in evals:
        print(fmt_row(f"AFTER (QAT) {p}", after[p]))
        print(fmt_row(f"LoRA only, bf16 cache {p}", lora_only[p]))
    print(f"RESULT | {name} | {a.targets}{'+mlp' if a.mlp else ''} r{a.rank} | {a.steps}x{a.accum}x{a.seq_len} lr{a.lr} wlr{wlr} | "
          + " | ".join(f"{p} top1 {100 * before[p]['top1']:.2f} -> {100 * after[p]['top1']:.2f} "
                       f"KL {before[p]['kl']:.5f} -> {after[p]['kl']:.5f}" for p in evals) + f" | {a.save}")
    if win:
        win.remove()
    kv.remove()


if __name__ == "__main__":
    main()
