#!/usr/bin/env python3
"""
kvs_eval.py - test cross-layer KV sharing on Qwen3.5-0.8B (no training) and write up the findings.

Only the full-attention layers have a KV cache (6 of 24 in Qwen3.5-0.8B). "Sharing" means a
later attention layer does not compute its own K/V: it re-uses the K and/or V of an earlier
attention layer (its "source"), so only the source layers store a cache. The shared layer still
computes its own queries, output gate and MLP/MoE. K is shared after RoPE, exactly as it would
sit in the cache.

This script answers three questions, with no training:
  1. Damage:   how much does the model change if layers share K/V as-is?
                (KL vs the normal model, first vs last quarter of the window, top-1 agreement, PPL)
  2. Where:    which layers tolerate sharing best? (--sweep tests every single-layer share)
  3. Recovery: could a cheap learned map fix it? For every pair of attention layers it fits a
                linear map source->target on half the tokens and reports R^2 on the other half.
                R^2 near 1 means a small trained adapter (LoRA / linear) has a good chance;
                R^2 near 0 means the layers store unrelated things and sharing needs real training.
                (identity R^2 is "share as-is": near 0 or negative means as-is sharing cannot work)

Results are printed and written to a markdown report (--report, default kvs_findings.md).

Usage
  python kvs_eval.py --selftest                      # plan parsing and R^2 unit tests, no model
  python kvs_eval.py --tiny                          # plumbing smoke test on a random tiny model
  python kvs_eval.py --text long_text.txt            # real run, 2 windows of 8192 tokens
  python kvs_eval.py --text long_text.txt --seq-len 16384 --windows 4 --sweep
  python kvs_eval.py --text t.txt --configs none,pair,pair@k,pair@v,pair+nvfp4,0-0-2-2-4-4

Config syntax:   PLAN[@k|@v][+FORMAT]
  PLAN     none | pair | pair2 | triple | early | late | all | custom like 0-0-2-2-4-4
           (custom = for each attention layer, the attention layer it takes K/V from; the
            number can only point to an earlier layer or itself; numbers count attention layers 0,1,2...)
           pair    0,0,2,2,4,4   adjacent pairs share the first of each pair
           pair2   0,1,1,3,3,5   pairs offset by one
           triple  0,0,0,3,3,3
           early   0,0,0,3,4,5   only the first half shares
           late    0,1,2,3,3,3   only the second half shares
           all     0,0,0,0,0,0   every layer uses layer 0
  @k / @v  share only K or only V (default: both)
  +FORMAT  also fake-quantize the stored K/V with a format from kvq_eval.py (nvfp4, fp8, q8_0, ...)
           (kvq_eval.py must be in the same folder)

Needs: torch, transformers with Qwen3.5 support. Install flash-linear-attention and
causal-conv1d for speed, otherwise the DeltaNet layers use a slow fallback.
"""
import argparse
import os
import sys
import time

import torch


# --------------------------------------------------------------------------- plans
def resolve_plan(name, n):
    """Return a list src[i] = the attention layer whose K/V layer i uses (src[i] <= i)."""
    if name == "none":
        src = list(range(n))
    elif name == "pair":
        src = [i - (i % 2) for i in range(n)]
    elif name == "pair2":
        src = [i - ((i + 1) % 2) if i > 0 else 0 for i in range(n)]
    elif name == "triple":
        src = [i - (i % 3) for i in range(n)]
    elif name == "all":
        src = [0] * n
    elif name == "early":
        h = n // 2
        src = [0 if i < h else i for i in range(n)]
    elif name == "late":
        h = n // 2
        src = [i if i < h else h for i in range(n)]
    elif name and all(p.isdigit() for p in name.split("-")):
        src = [int(p) for p in name.split("-")]
        if len(src) != n:
            raise ValueError(f"custom plan '{name}' has {len(src)} entries, the model has {n} attention layers")
    else:
        raise ValueError(f"unknown plan '{name}'")
    for i, s in enumerate(src):
        if not 0 <= s <= i:
            raise ValueError(f"plan '{name}': layer {i} points at layer {s}; must be an earlier layer or itself")
    root = []
    for i in range(n):  # follow chains so every entry is a layer that really stores its own cache
        r = i
        while src[r] != r:
            r = src[r]
        root.append(r)
    return root


def parse_config(cfg, n):
    """'pair@k+nvfp4' -> dict(label, src_k, src_v, fmt)."""
    rest, fmt = (cfg.split("+", 1) + [None])[:2] if "+" in cfg else (cfg, None)
    what = "kv"
    if "@" in rest:
        rest, what = rest.split("@", 1)
        if what not in ("k", "v"):
            raise ValueError(f"'@{what}' must be @k or @v")
    root = resolve_plan(rest, n)
    ident = list(range(n))
    fk, fv = (fmt or "none").split("/") if fmt and "/" in fmt else ((fmt or "none"),) * 2  # '+K/V' = separate formats

    def per_layer(x):  # 'a:b:c:d:e:f' = one format per attention layer
        parts = x.split(":")
        if len(parts) == 1:
            return x
        if len(parts) != n:
            raise ValueError(f"'{x}' has {len(parts)} per-layer formats, the model has {n} attention layers")
        return parts

    fk, fv = per_layer(fk), per_layer(fv)
    return {
        "label": cfg,
        "src_k": root if "k" in what else ident,
        "src_v": root if "v" in what else ident,
        "fmt": fk,
        "fmt_v": fv,
    }


def kv_size_fraction(c, n, bits):
    """bits: one number for K and V, or a (K bits, V bits) pair."""
    bk, bv = bits if isinstance(bits, tuple) else (bits, bits)
    bk = bk if isinstance(bk, list) else [bk] * n  # a list = bits per layer
    bv = bv if isinstance(bv, list) else [bv] * n
    own_k = sum(bk[i] for i in range(n) if c["src_k"][i] == i)
    own_v = sum(bv[i] for i in range(n) if c["src_v"][i] == i)
    return (own_k + own_v) / (2 * n) / 16.0


# --------------------------------------------------------------------------- hooks
class KVShare:
    """Makes attention layers re-use K and/or V of earlier attention layers."""

    def __init__(self, model, fmts):
        layers = [m for m in model.modules()
                  if hasattr(m, "k_proj") and hasattr(m, "v_proj") and hasattr(m, "layer_idx")]
        if not layers:
            sys.exit("No full-attention layers found (expected modules with k_proj/v_proj/layer_idx).")
        layers.sort(key=lambda m: m.layer_idx)
        self.layers = layers
        self.n = len(layers)
        self.abs_idx = [m.layer_idx for m in layers]
        self.ordinal = {m.layer_idx: i for i, m in enumerate(layers)}
        self.fmts = fmts
        self.src_k = self.src_v = list(range(self.n))
        self.fmt = self.fmt_v = "none"
        self.record = False
        self.cur = None
        self.calls = 0
        self.kstore, self.vstore = {}, {}
        self.pre_k, self.vraw = {}, {}
        self.prestore = {}  # pre-RoPE K of each layer that owns its cache
        self.adapt_v = None  # optional {layer ordinal: module}: maps source V to the shared layer's V
        self.adapt = None   # optional {layer ordinal: module}: maps source pre-RoPE K to the shared layer's K
        mod = sys.modules[type(layers[0]).__module__]
        if not hasattr(mod, "apply_rotary_pos_emb"):
            sys.exit(f"{mod.__name__} has no module-level apply_rotary_pos_emb to patch.")
        self._mod = mod
        self._orig = mod.apply_rotary_pos_emb
        outer = self

        def rope(q, k=None, cos=None, sin=None, *a, **kw):
            if k is None:  # q-only calls (e.g. Qwen4's sparse-attention indexer) pass through
                return outer._orig(q, k, cos, sin, *a, **kw)
            pre = k
            q, k = outer._orig(q, k, cos, sin, *a, **kw)
            o = outer.cur
            outer.calls += 1
            if outer.record:
                outer.pre_k[o] = pre.detach()
            root = outer.src_k[o]
            if root == o:
                outer.prestore[o] = outer._f(o)(pre)  # K cached pre-RoPE, quantized like the stored cache
                k = outer._f(o)(k)
                outer.kstore[o] = k
            elif outer.adapt is not None and o in outer.adapt:
                _, k = outer._orig(q, outer.adapt[o](outer.prestore[root]), cos, sin, *a, **kw)
            else:
                k = outer.kstore[root]
            return q, k

        mod.apply_rotary_pos_emb = rope
        self._handles = []
        for m in layers:
            o = self.ordinal[m.layer_idx]
            self._handles.append(m.register_forward_pre_hook(self._pre(o)))
            self._handles.append(m.v_proj.register_forward_hook(self._vhook(o)))

    def _f(self, o, v=False):
        f = self.fmt_v if v else self.fmt
        return self.fmts[f[o] if isinstance(f, list) else f]

    def _pre(self, o):
        def pre(module, args):
            self.cur = o
        return pre

    def _vhook(self, o):
        def hook(module, args, output):
            if self.record:
                self.vraw[o] = output.detach()
            root = self.src_v[o]
            if root == o:
                out = self._f(o, True)(output)
                self.vstore[o] = out
                return out
            if self.adapt_v is not None and o in self.adapt_v:
                return self.adapt_v[o](self.vstore[root])
            return self.vstore[root]
        return hook

    def set(self, c):
        self.src_k, self.src_v, self.fmt = c["src_k"], c["src_v"], c["fmt"]
        self.fmt_v = c.get("fmt_v", c["fmt"])
        self.kstore.clear()
        self.vstore.clear()
        self.prestore.clear()

    def remove(self):
        self._mod.apply_rotary_pos_emb = self._orig
        for h in self._handles:
            h.remove()


# --------------------------------------------------------------------------- model helpers
class _Capture(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.h = None

    def forward(self, h):
        self.h = h
        return h[..., :1]


@torch.no_grad()
def final_hidden(model, ids, batch=False):
    head = model.lm_head
    cap = _Capture()
    model.lm_head = cap
    try:
        model(input_ids=ids, use_cache=False)
    finally:
        model.lm_head = head
    return cap.h if batch else cap.h[0]


def _logits(h, W):
    """h @ W.T in float32. A bf16 W with a float32 h is expanded block by block so the hidden state is not rounded to bf16."""
    if W.dtype == torch.float32 or W.dtype == h.dtype:
        return (h.to(W.dtype) @ W.T).float()
    out = torch.empty(h.shape[0], W.shape[0], device=h.device, dtype=torch.float32)
    for v in range(0, W.shape[0], 32768):
        out[:, v:v + 32768] = h.float() @ W[v:v + 32768].float().T
    return out


@torch.no_grad()
def compare(h_ref, h_q, W, ids, chunk=256):
    n = ids.shape[1] - 1
    kl = torch.zeros(n, device=h_ref.device)
    top1 = 0
    nll_r = nll_q = 0.0
    tgt = ids[0, 1:]
    for i in range(0, n, chunk):
        j = min(i + chunk, n)
        lr = torch.log_softmax(_logits(h_ref[i:j], W), -1)
        lq = torch.log_softmax(_logits(h_q[i:j], W), -1)
        kl[i:j] = (lr.exp() * (lr - lq)).sum(-1)
        top1 += int((lr.argmax(-1) == lq.argmax(-1)).sum())
        t = tgt[i:j].unsqueeze(-1)
        nll_r += float(-lr.gather(-1, t).sum())
        nll_q += float(-lq.gather(-1, t).sum())
    q = max(n // 4, 1)
    return {"kl": float(kl.mean()), "kl_q1": float(kl[:q].mean()), "kl_q4": float(kl[-q:].mean()),
            "top1": top1 / n, "nll_r": nll_r / n, "nll_q": nll_q / n}


def load_model(name, dtype, device):
    from transformers import AutoModelForCausalLM
    if "qwen4" in os.path.basename(name.rstrip("/")).lower():
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import q4_stream
        return q4_stream.load_streaming(name, device, dtype)
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
    return model.to(device).eval()


def tiny_model(device):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    cfg = Qwen3_5TextConfig(
        vocab_size=2048, hidden_size=128, intermediate_size=256, num_hidden_layers=24,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64,
        linear_key_head_dim=32, linear_value_head_dim=32,
        linear_num_key_heads=4, linear_num_value_heads=4, tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    return Qwen3_5ForCausalLM(cfg).to(device).eval()


# --------------------------------------------------------------------------- recoverability
@torch.no_grad()
def linear_r2(X, Y, ridge=1e-3):
    """Fit Y ~ X on the first half of the rows, return held-out R^2 of (a) the fitted linear map
    and (b) using X as-is (identity). Both measured against the mean of Y on the held-out half."""
    X = X.detach().float().cpu().double()
    Y = Y.detach().float().cpu().double()
    h = X.shape[0] // 2
    Xtr, Xte, Ytr, Yte = X[:h], X[h:], Y[:h], Y[h:]
    mx, my = Xtr.mean(0), Ytr.mean(0)
    A, B = Xtr - mx, Ytr - my
    G = A.T @ A
    G = G + ridge * G.diagonal().mean() * torch.eye(G.shape[0], dtype=G.dtype)
    Wm = torch.linalg.solve(G, A.T @ B)
    pred = (Xte - mx) @ Wm + my
    sst = ((Yte - Yte.mean(0)) ** 2).sum().clamp_min(1e-12)
    return float(1 - ((Yte - pred) ** 2).sum() / sst), float(1 - ((Yte - Xte) ** 2).sum() / sst)


def flat(t, kind):
    t = t[0] if kind == "V" else t[0].transpose(0, 1)  # V: [T, H*D]; K: [H, T, D] -> [T, H, D]
    return t.reshape(t.shape[0], -1)


def similarity_table(kv):
    rows = []
    n = kv.n
    for s in range(n):
        for t in range(s + 1, n):
            kl_, ki = linear_r2(flat(kv.pre_k[s], "K"), flat(kv.pre_k[t], "K"))
            vl, vi = linear_r2(flat(kv.vraw[s], "V"), flat(kv.vraw[t], "V"))
            rows.append((s, t, kl_, ki, vl, vi))
    return rows


# --------------------------------------------------------------------------- self test
def selftest():
    ok = True

    def check(cond, msg):
        nonlocal ok
        if not cond:
            print("FAIL:", msg)
            ok = False

    check(resolve_plan("none", 6) == [0, 1, 2, 3, 4, 5], "none")
    check(resolve_plan("pair", 6) == [0, 0, 2, 2, 4, 4], "pair")
    check(resolve_plan("pair2", 6) == [0, 1, 1, 3, 3, 5], "pair2")
    check(resolve_plan("triple", 6) == [0, 0, 0, 3, 3, 3], "triple")
    check(resolve_plan("all", 6) == [0] * 6, "all")
    check(resolve_plan("early", 6) == [0, 0, 0, 3, 4, 5], "early")
    check(resolve_plan("late", 6) == [0, 1, 2, 3, 3, 3], "late")
    check(resolve_plan("0-0-1-3-3-5", 6) == [0, 0, 0, 3, 3, 5], "chain 2->1->0 resolves to 0")
    for bad in ("0-1-2", "0-2-2-3-4-5", "frob"):
        try:
            resolve_plan(bad, 6)
            check(False, f"'{bad}' should be rejected")
        except ValueError:
            pass
    c = parse_config("pair@k+nvfp4", 6)
    check(c["src_k"] == [0, 0, 2, 2, 4, 4] and c["src_v"] == list(range(6)) and c["fmt"] == "nvfp4", "parse @k+fmt")
    check(abs(kv_size_fraction(parse_config("pair", 6), 6, 16) - 0.5) < 1e-9, "pair keeps half the cache")
    check(abs(kv_size_fraction(parse_config("pair@k", 6), 6, 16) - 0.75) < 1e-9, "pair@k keeps 3/4")
    c2 = parse_config("none+q8_0/nvfp4", 6)
    check(c2["fmt"] == "q8_0" and c2["fmt_v"] == "nvfp4", "parse +K/V")
    check(abs(kv_size_fraction(c2, 6, (8.5, 4.5)) - (8.5 + 4.5) / 32) < 1e-9, "size with K/V formats")
    c3 = parse_config("none+fp8:fp8:fp8:fp8:fp8:fp8/nvfp4:nvfp4:nvfp4:nvfp4:nvfp4:q4_0", 6)
    check(c3["fmt"] == ["fp8"] * 6 and c3["fmt_v"][5] == "q4_0", "parse per-layer formats")
    check(abs(kv_size_fraction(c3, 6, ([8] * 6, [4.5] * 5 + [4.25])) - (48 + 22.5 + 4.25) / 192) < 1e-9, "per-layer size")
    check(abs(kv_size_fraction(parse_config("pair+nvfp4", 6), 6, 4.5) - 0.5 * 4.5 / 16) < 1e-9, "size with fmt")

    torch.manual_seed(0)
    X = torch.randn(4000, 64)
    M = torch.randn(64, 64)
    lin, ident = linear_r2(X, X @ M)
    check(lin > 0.99, f"linear map should be recovered, got R2={lin:.3f}")
    check(ident < 0.5, f"identity should be poor for a random map, got {ident:.3f}")
    lin2, ident2 = linear_r2(X, X.clone())
    check(lin2 > 0.99 and ident2 > 0.999, "identical layers: both R2 ~ 1")
    lin3, _ = linear_r2(X, torch.randn(4000, 64))
    check(lin3 < 0.1, f"unrelated data should give R2 near 0, got {lin3:.3f}")
    print("SELFTEST", "OK" if ok else "FAILED")
    return ok


# --------------------------------------------------------------------------- report
def write_report(path, meta, rows, sim, keep_notes):
    L = []
    L.append("# Cross-layer KV sharing findings\n")
    for k, v in meta.items():
        L.append(f"- **{k}:** {v}")
    L.append("")
    L.append("## 1. Damage from sharing K/V as-is (no training)\n")
    L.append("KL is measured against the normal model on the same text (nats per token, lower is better). "
             "Under ~0.01 is usually not noticeable. `KV size` is the cache size relative to the normal BF16 cache.\n")
    L.append("| config | KV size | KL | KL first 1/4 | KL last 1/4 | top-1 agree | PPL normal | PPL shared |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in rows:
        L.append(f"| {r['label']} | {100 * r['size']:.1f}% | {r['kl']:.5f} | {r['kl_q1']:.5f} | {r['kl_q4']:.5f} | "
                 f"{100 * r['top1']:.2f}% | {r['ppl_r']:.3f} | {r['ppl_q']:.3f} |")
    L.append("")
    if keep_notes:
        L.append("## 2. Observations\n")
        L.extend(f"- {x}" for x in keep_notes)
        L.append("")
    L.append("## 3. Could a trained map recover it?\n")
    L.append("For each pair of attention layers (source -> target) a linear map was fitted on the first half of the "
             "tokens and scored on the second half. `lin` = R^2 of the fitted map, `as-is` = R^2 when the source is "
             "simply copied. K is the value before RoPE (after k_norm); V is the raw v_proj output. The K numbers are an "
             "approximation, because in the real cache K is stored after RoPE. Near 1 means the target is predictable "
             "from the source; near 0 means it is not; negative as-is means copying is worse than predicting the mean.\n")
    L.append("| source -> target | K lin | K as-is | V lin | V as-is |")
    L.append("|---|---|---|---|---|")
    for s, t, kl_, ki, vl, vi in sim:
        L.append(f"| {s} -> {t} | {kl_:.3f} | {ki:.3f} | {vl:.3f} | {vi:.3f} |")
    L.append("")
    L.append("## 4. Notes to fill in\n")
    L.append("- What I expected:\n- What happened:\n- Next experiment:\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--text", help="plain-text file with at least seq-len*windows tokens")
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--windows", type=int, default=2)
    ap.add_argument("--configs", default="none,pair,pair2,triple,early,late,all,pair@k,pair@v,pair+nvfp4")
    ap.add_argument("--sweep", action="store_true",
                    help="also test every single-layer share (layer j takes layer j-1, and layer j takes layer 0)")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--report", default="kvs_findings.md")
    ap.add_argument("--freeze-routing", action="store_true", help="Qwen4 only: also replay the MoE expert choice of the reference pass")
    ap.add_argument("--idx-fmt", help="Qwen4 only: fake-quantize the indexer's compressed key cache with this format (selection stays live)")
    ap.add_argument("--freeze-selection", action="store_true", help="Qwen4 only: replay the reference pass's sparse-attention token selection in every config")
    ap.add_argument("--head-bf16", action="store_true", help="keep the output matrix in bf16 for the KL/top-1 comparison (saves memory on big-vocab models)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--tiny", action="store_true", help="random tiny Qwen3.5 model, checks the plumbing only")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(0 if selftest() else 1)

    dtype = getattr(torch, args.dtype)
    if args.tiny:
        model = tiny_model(args.device).to(dtype)
        g = torch.Generator().manual_seed(1)
        all_ids = torch.randint(0, model.config.vocab_size, (1, args.seq_len * args.windows), generator=g)
        model_name = "random tiny Qwen3.5 (plumbing test, numbers are meaningless)"
    else:
        if not args.text:
            sys.exit("--text is required (or use --selftest / --tiny)")
        from transformers import AutoTokenizer
        model = load_model(args.model, dtype, args.device)
        tok = AutoTokenizer.from_pretrained(args.model)
        all_ids = tok(open(args.text, encoding="utf-8", errors="ignore").read(), return_tensors="pt").input_ids
        need = args.seq_len * args.windows
        if all_ids.shape[1] < need:
            sys.exit(f"text has {all_ids.shape[1]} tokens, need {need}; lower --seq-len/--windows or use more text")
        model_name = args.model

    names = [c.strip() for c in args.configs.split(",") if c.strip()]
    fmts = {"none": lambda x: x}
    BITS = {"none": 16}
    if any("+" in c for c in names):
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        try:
            import kvq_eval
        except ImportError:
            sys.exit("'+FORMAT' needs kvq_eval.py in the same folder as this script.")
        fmts.update(kvq_eval.FORMATS)
        BITS.update(kvq_eval.BITS)

    kv = KVShare(model, fmts)
    n = kv.n
    sel = None
    if args.freeze_selection or args.freeze_routing or args.idx_fmt:
        import q4_stream
        sel = q4_stream.FreezeSelection(model, routing=args.freeze_routing, selection=args.freeze_selection,
                                        idx_fn=fmts[args.idx_fmt] if args.idx_fmt else None)
    if n < 2:
        sys.exit("Need at least 2 attention layers to share between.")
    print(f"attention layers with a KV cache: {n} (model layers {kv.abs_idx})  device={args.device} dtype={args.dtype}")

    if args.sweep:
        for j in range(1, n):
            names.append("-".join(str(i if i != j else j - 1) for i in range(n)))
        for j in range(2, n):
            names.append("-".join(str(i if i != j else 0) for i in range(n)))
    configs = []
    for c in names:
        cfg = parse_config(c, n)
        for f in sum([x if isinstance(x, list) else [x] for x in (cfg["fmt"], cfg["fmt_v"])], []):
            if f not in fmts:
                sys.exit(f"unknown format '{f}'; choose from {list(fmts)}")
        if args.sweep and c.replace("-", "").isdigit():
            moved = [i for i in range(n) if int(c.split("-")[i]) != i]
            if len(moved) == 1:
                cfg["label"] = f"layer {moved[0]} <- layer {c.split('-')[moved[0]]}"
        configs.append(cfg)
    for cfg in configs:
        for f in sum([x if isinstance(x, list) else [x] for x in (cfg["fmt"], cfg["fmt_v"])], []):
            if f not in BITS:
                sys.exit(f"no bit size known for format {f}")

    W = model.get_output_embeddings().weight.detach()
    if not args.head_bf16:
        W = W.float()
    keys = ("kl", "kl_q1", "kl_q4", "top1", "nll_r", "nll_q")
    sums = [{k: 0.0 for k in keys} for _ in configs]
    sim = None
    t0 = time.time()
    for w in range(args.windows):
        ids = all_ids[:, w * args.seq_len:(w + 1) * args.seq_len].to(args.device)
        kv.set(parse_config("none", n))
        kv.record = (w == 0)
        if sel:
            sel.set("record")
        h_ref = final_hidden(model, ids)
        if sel:
            sel.set("replay")
        kv.record = False
        if w == 0:
            sim = similarity_table(kv)
            kv.pre_k.clear()
            kv.vraw.clear()
        for ci, cfg in enumerate(configs):
            kv.set(cfg)
            h_q = final_hidden(model, ids)
            m = compare(h_ref, h_q, W, ids)
            if sel and sel.overlap:
                print(f"indexer selection overlap vs reference [{cfg['label'][:40]}]: {sum(sel.overlap) / len(sel.overlap):.4f}", flush=True)
                sel.overlap.clear()
            for k in keys:
                sums[ci][k] += m[k] / args.windows
        kv.set(parse_config("none", n))
        if sel:
            sel.set("off")
        print(f"window {w + 1}/{args.windows} done ({time.time() - t0:.0f}s)", flush=True)

    if kv.calls == 0:
        sys.exit("RoPE patch was never called - sharing was NOT applied. Aborting.")

    rows = []
    for cfg, s in zip(configs, sums):
        rows.append({
            "label": cfg["label"], "size": kv_size_fraction(cfg, n, tuple([BITS[f] for f in x] if isinstance(x, list) else BITS[x]
                                                                for x in (cfg["fmt"], cfg["fmt_v"]))),
            "kl": s["kl"], "kl_q1": s["kl_q1"], "kl_q4": s["kl_q4"], "top1": s["top1"],
            "ppl_r": float(torch.exp(torch.tensor(s["nll_r"]))), "ppl_q": float(torch.exp(torch.tensor(s["nll_q"]))),
        })

    notes = []
    for cfg, r in zip(configs, rows):
        if cfg["label"] == "none" and r["kl"] > 1e-4:
            notes.append(f"WARNING: the 'none' plan gave KL {r['kl']:.6f}, which should be 0. "
                         "Something is nondeterministic or the hooks changed the model; do not trust the other rows.")
    shared = [r for r in rows if r["label"] != "none"]
    if shared:
        best = min(shared, key=lambda r: r["kl"])
        worst = max(shared, key=lambda r: r["kl"])
        notes.append(f"Lowest damage: {best['label']} (KL {best['kl']:.5f}, cache {100 * best['size']:.1f}% of normal).")
        notes.append(f"Highest damage: {worst['label']} (KL {worst['kl']:.5f}).")
        drift = [r for r in shared if r["kl_q1"] > 0 and r["kl_q4"] / r["kl_q1"] > 1.5]
        if drift:
            notes.append("KL grows with position (last quarter > 1.5x first quarter) for: "
                         + ", ".join(r["label"] for r in drift) + ".")
        good = [r for r in shared if r["kl"] < 0.01]
        notes.append("Plans under 0.01 KL with no training: "
                     + (", ".join(f"{r['label']} ({100 * r['size']:.0f}% cache)" for r in good) if good else "none."))
    if sim and args.seq_len // 2 < 2048:
        notes.append(f"WARNING: the linear fit used only {args.seq_len // 2} tokens for a map with about 512 inputs; "
                     "with --seq-len under 8192 the R^2 table is unreliable (negative values are overfitting).")
    if sim:
        vlin = [x for x in sim if x[1] == x[0] + 1]
        if vlin:
            notes.append("Adjacent layers, held-out R^2 of a fitted linear map (K / V): "
                         + "; ".join(f"{s}->{t}: {kl_:.2f} / {vl:.2f}" for s, t, kl_, _, vl, _ in vlin) + ".")

    print(f"\n{'config':22s} {'KV size':>8s} {'KL':>9s} {'KL first1/4':>12s} {'KL last1/4':>11s} {'top1':>8s} {'PPL norm':>9s} {'PPL shared':>10s}")
    for r in rows:
        print(f"{r['label']:22s} {100 * r['size']:7.1f}% {r['kl']:9.5f} {r['kl_q1']:12.5f} {r['kl_q4']:11.5f} "
              f"{100 * r['top1']:7.2f}% {r['ppl_r']:9.3f} {r['ppl_q']:10.3f}")
    print("\nCan a linear map recover it? held-out R^2 (source -> target), 'as-is' = copy the source unchanged")
    print(f"{'src->tgt':9s} {'K lin':>7s} {'K as-is':>8s} {'V lin':>7s} {'V as-is':>8s}")
    for s, t, kl_, ki, vl, vi in sim:
        print(f"{s:3d}->{t:<4d} {kl_:7.3f} {ki:8.3f} {vl:7.3f} {vi:8.3f}")
    print()
    for x in notes:
        print("*", x)

    meta = {
        "model": model_name, "window": f"{args.seq_len} tokens x {args.windows}",
        "dtype": args.dtype, "attention layers": f"{n} (model layers {kv.abs_idx})",
        "torch": torch.__version__, "date": time.strftime("%Y-%m-%d %H:%M"),
    }
    try:
        import transformers
        meta["transformers"] = transformers.__version__
    except Exception:
        pass
    write_report(args.report, meta, rows, sim, notes)
    print(f"\nreport written to {args.report}")
    kv.remove()


if __name__ == "__main__":
    main()
