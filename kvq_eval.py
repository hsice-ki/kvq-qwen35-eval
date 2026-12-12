#!/usr/bin/env python3
"""
kvq_eval.py - simulate a low-bit KV cache on Qwen3.5 and measure the damage.

No training. For every formatted K/V pair it fake-quantizes (quantize -> dequantize)
the keys (after RoPE, as in DeepSeek-V4.1) and the values of the full-attention layers,
runs the model, and compares against the unquantized BF16 run:

  * mean KL(ref || quant) per token   (nats, lower is better)
  * KL on the first vs last quarter of the window (error growth with context)
  * top-1 agreement with the reference model
  * perplexity of reference vs quantized

Only the attention layers have a KV cache. The Gated DeltaNet layers keep a fixed
recurrent state, so this script does not touch them.

Usage
  python kvq_eval.py --selftest                       # quantizer unit tests, no model
  python kvq_eval.py --tiny                           # plumbing smoke test, random tiny model
  python kvq_eval.py --text long_text.txt --seq-len 8192 --windows 4
  python kvq_eval.py --text long_text.txt --seq-len 32768 --configs q8_0/q8_0,nvfp4/nvfp4

Needs: torch, transformers (with Qwen3.5 support). For speed install
flash-linear-attention and causal-conv1d, otherwise the DeltaNet layers use a slow fallback.

Config strings are K-format/V-format. Formats:
  none   no quantization
  fp8    FP8 E4M3, per element (DeepSeek-V4 main KV)
  q8_0   llama.cpp q8_0: blocks of 32, fp16 scale
  q4_0   llama.cpp q4_0: blocks of 32, fp16 scale
  nvfp4  FP4 E2M1, one FP8 E4M3 scale per 16 values, no global scale (DeepSeek-V4.1 main KV)
  nvfp4g same, with a per-tensor global scale (full NVFP4)
  mxfp4  FP4 E2M1, one power-of-two scale per 32 values (OCP MX)
"""
import argparse
import sys

import torch

E2M1_GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
E2M1_MIDS = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]


# --------------------------------------------------------------------------- quantizers
def _blocks(x, block):
    if x.shape[-1] % block:
        raise ValueError(f"last dim {x.shape[-1]} is not divisible by block size {block}")
    return x.float().reshape(-1, block)


def _round_e2m1(a):
    """Round non-negative values to the nearest E2M1 magnitude (saturates at 6)."""
    mids = torch.tensor(E2M1_MIDS, device=a.device, dtype=a.dtype)
    grid = torch.tensor(E2M1_GRID, device=a.device, dtype=a.dtype)
    return grid[torch.bucketize(a, mids)]


def fq_none(x):
    return x


def fq_fp8(x):
    return x.float().clamp(-448, 448).to(torch.float8_e4m3fn).float().to(x.dtype)


def fq_q8_0(x, block=32):
    xb = _blocks(x, block)
    d = (xb.abs().amax(-1, keepdim=True) / 127.0).half().float()
    safe = torch.where(d > 0, d, torch.ones_like(d))
    q = torch.round(xb / safe).clamp(-127, 127)
    return (q * d).reshape(x.shape).to(x.dtype)


def fq_q4_0(x, block=32):
    """llama.cpp q4_0: d = (signed value with the largest magnitude) / -8, q = clamp(x/d + 8.5, 0, 15)."""
    xb = _blocks(x, block)
    idx = xb.abs().argmax(-1, keepdim=True)
    maxv = xb.gather(-1, idx)
    d = (maxv / -8.0).half().float()
    safe = torch.where(d != 0, d, torch.ones_like(d))
    q = torch.floor(xb / safe + 8.5).clamp(0, 15)
    out = torch.where(d != 0, (q - 8.0) * d, torch.zeros_like(xb))
    return out.reshape(x.shape).to(x.dtype)


def _fq_fp4_e4m3_scale(x, block, global_scale):
    xb = _blocks(x, block)
    amax = xb.abs().amax(-1, keepdim=True)
    if global_scale:
        g = (xb.abs().amax() / (448.0 * 6.0)).clamp_min(1e-30)
    else:
        g = torch.ones((), device=x.device)
    scale = (amax / 6.0 / g).clamp(max=448.0).to(torch.float8_e4m3fn).float() * g
    ok = scale > 0
    safe = torch.where(ok, scale, torch.ones_like(scale))
    mag = _round_e2m1(xb.abs() / safe)
    out = torch.where(ok, torch.sign(xb) * mag * scale, torch.zeros_like(xb))
    return out.reshape(x.shape).to(x.dtype)


def fq_nvfp4(x, block=16):
    return _fq_fp4_e4m3_scale(x, block, global_scale=False)


def fq_nvfp4g(x, block=16):
    return _fq_fp4_e4m3_scale(x, block, global_scale=True)


def fq_mxfp4(x, block=32):
    xb = _blocks(x, block)
    amax = xb.abs().amax(-1, keepdim=True)
    ok = amax > 0
    safe_amax = torch.where(ok, amax, torch.ones_like(amax))
    scale = torch.pow(2.0, torch.floor(torch.log2(safe_amax)) - 2.0)  # emax of E2M1 is 2
    mag = _round_e2m1(xb.abs() / scale)
    out = torch.where(ok, torch.sign(xb) * mag * scale, torch.zeros_like(xb))
    return out.reshape(x.shape).to(x.dtype)


FORMATS = {
    "none": fq_none, "fp8": fq_fp8, "q8_0": fq_q8_0, "q4_0": fq_q4_0,
    "nvfp4": fq_nvfp4, "nvfp4g": fq_nvfp4g, "mxfp4": fq_mxfp4,
}
# stored bits per value, scales included
BITS = {"none": 16, "fp8": 8, "q8_0": 8.5, "q4_0": 4.5, "nvfp4": 4.5, "nvfp4g": 4.5, "mxfp4": 4.25}


# Variants: "h<fmt>" rotates every 256-wide head vector with a Hadamard matrix before quantizing and back after;
# "s4<fmt>" leaves the first 4 tokens unquantized (K is [B,H,T,D], V is [B,T,H*D]); "s4h<fmt>" does both.
# Teacher-forced eval only: the sink variants assume the whole sequence is one forward pass.
def _hadamard(n):
    H = torch.ones(1, 1)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H / n ** 0.5


_HAD = {}


def _rot(x, back=False):
    n = 256
    if x.shape[-1] % n:
        return x
    key = (x.device, back)
    if key not in _HAD:
        h = _hadamard(n).to(x.device)
        _HAD[key] = h.T if back else h
    y = x.float().reshape(*x.shape[:-1], -1, n) @ _HAD[key]
    return y.reshape(x.shape)


def _variant(base, had, sink):
    def f(x):
        y = base(_rot(x).to(x.dtype)) if had else base(x)
        if had:
            y = _rot(y, back=True).to(x.dtype)
        if sink:
            d = 2 if x.dim() == 4 else 1
            y = y.clone()
            idx = [slice(None)] * x.dim()
            idx[d] = slice(0, sink)
            y[tuple(idx)] = x[tuple(idx)]
        return y
    return f


for _b in ("fp8", "q8_0", "q4_0", "nvfp4", "mxfp4"):
    for _pre, _h, _s in (("h", True, 0), ("s4", False, 4), ("s4h", True, 4)):
        FORMATS[_pre + _b] = _variant(FORMATS[_b], _h, _s)
        BITS[_pre + _b] = BITS[_b]


# TurboQuant-style "tq<b>" (arXiv 2504.19874, stage 1 only): per 256-wide head vector, store its norm (fp16),
# rotate with a sign-randomized Hadamard matrix so every coordinate is ~N(0, 1/256), then round each coordinate
# to a b-bit Lloyd-Max codebook for a standard normal. Bits = b + 16/256.
def _lloyd_max_gauss(bits, iters=300):
    x = torch.linspace(-8, 8, 160001, dtype=torch.float64)
    p = torch.exp(-x * x / 2)
    k = 2 ** bits
    c = torch.linspace(-2.5, 2.5, k, dtype=torch.float64) * (1 if bits > 1 else 0.3)
    for _ in range(iters):
        idx = torch.bucketize(x, (c[1:] + c[:-1]) / 2)
        num = torch.zeros(k, dtype=torch.float64).index_add_(0, idx, p * x)
        den = torch.zeros(k, dtype=torch.float64).index_add_(0, idx, p)
        c = num / den
    return c.float()


_TQ = {}


def _tq_consts(n, bits, device):
    key = (n, bits, device)
    if key not in _TQ:
        g = torch.Generator().manual_seed(1234 + n)
        signs = (torch.randint(0, 2, (n,), generator=g) * 2 - 1).float()
        c = _lloyd_max_gauss(bits)
        _TQ[key] = ((_hadamard(n) * signs[:, None]).to(device), c.to(device), ((c[1:] + c[:-1]) / 2).to(device))
    return _TQ[key]


def fq_tq(x, bits, n=256):
    n = min(n, x.shape[-1])
    R, c, mids = _tq_consts(n, bits, x.device)  # rows of R: sign-flipped Hadamard, orthonormal
    xb = _blocks(x, n)
    r = xb.norm(dim=-1, keepdim=True).half().float()
    safe = torch.where(r > 0, r, torch.ones_like(r))
    u = (xb @ R) * (n ** 0.5 / safe)
    yq = c[torch.bucketize(u, mids)] * (safe / n ** 0.5)
    out = torch.where(r > 0, yq @ R.T, torch.zeros_like(xb))
    return out.reshape(x.shape).to(x.dtype)


for _bits in (2, 3, 4):
    FORMATS[f"tq{_bits}"] = (lambda b: lambda x: fq_tq(x, b))(_bits)
    BITS[f"tq{_bits}"] = _bits + 16 / 256


# "lm<b>" / "lm<b>_16": no rotation; per block of 32 (or 16) values store an FP8 E4M3 scale that maps the
# block's largest magnitude onto the top codeword (NF4-style, so outliers are not clipped), and round to the
# same b-bit Gaussian Lloyd-Max codebook. Bits = b + 8/32 (or b + 8/16, b + 8/64 for "_64").
def fq_lm(x, bits, block=32):
    _, c, mids = _tq_consts(256, bits, x.device)
    xb = _blocks(x, block)
    s = (xb.abs().amax(-1, keepdim=True) / c[-1]).clamp(max=448.0).to(torch.float8_e4m3fn).float()
    safe = torch.where(s > 0, s, torch.ones_like(s))
    out = torch.where(s > 0, c[torch.bucketize(xb / safe, mids)] * safe, torch.zeros_like(xb))
    return out.reshape(x.shape).to(x.dtype)


for _bits in (2, 3, 4):
    for _blk in (32, 16, 64):
        _n = f"lm{_bits}" + ("" if _blk == 32 else f"_{_blk}")
        FORMATS[_n] = (lambda b, k: lambda x: fq_lm(x, b, k))(_bits, _blk)
        BITS[_n] = _bits + 8 / _blk
        if _blk == 32:  # "hlm<b>": Hadamard-rotate the 256-wide head vector first, then lm (#83: rotation + per-32 scales)
            FORMATS["h" + _n] = _variant(FORMATS[_n], True, 0)
            BITS["h" + _n] = BITS[_n]


def fq_asym(x, bits, block=32, dt=torch.bfloat16):
    """Asymmetric uniform (KIVI): per block a minimum and a step stored in dt (bf16, or FP8 E4M3),
    2^bits levels from the minimum up; values outside the stored range clamp to the end levels."""
    xb = _blocks(x, block)
    lo = xb.amin(-1, keepdim=True).clamp(-448, 448).to(dt).float()
    s = ((xb.amax(-1, keepdim=True) - lo) / (2 ** bits - 1)).clamp(max=448).to(dt).float()
    safe = torch.where(s > 0, s, torch.ones_like(s))
    out = ((xb - lo) / safe).round().clamp(0, 2 ** bits - 1) * safe + lo
    return out.reshape(x.shape).to(x.dtype)


def fq_asym_lm(x, bits, block=32):
    """Like fq_asym with FP8 minimum and range, but the 2^bits levels are the Gaussian Lloyd-Max codebook
    stretched so its end codewords sit on the block's minimum and maximum (denser in the middle)."""
    _, c, _ = _tq_consts(256, bits, x.device)
    cn = (c - c[0]) / (c[-1] - c[0])
    mids = (cn[1:] + cn[:-1]) / 2
    xb = _blocks(x, block)
    lo = xb.amin(-1, keepdim=True).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    r = (xb.amax(-1, keepdim=True) - lo).clamp(max=448).to(torch.float8_e4m3fn).float()
    safe = torch.where(r > 0, r, torch.ones_like(r))
    out = cn[torch.bucketize(((xb - lo) / safe).clamp(0, 1), mids)] * safe + lo
    return torch.where(r > 0, out, lo.expand_as(xb)).reshape(x.shape).to(x.dtype)


def along_tokens(f, block):
    """Run block format f along the token axis (one block = `block` tokens of one channel) instead of along
    channels: K [B,H,T,D] and V [B,T,H*D] as the hooks pass them; a 2-D input is [tokens, channels].
    The token axis is zero-padded to a multiple of the block (zeros never raise a block max or lower a min
    below 0, and are cut off again). A real cache quantizes a block once its `block` tokens have arrived."""
    def g(x):
        ax = {4: 2, 3: 1, 2: 0}[x.dim()]
        y = x.movedim(ax, -1)
        T = y.shape[-1]
        y = torch.nn.functional.pad(y, (0, -T % block)).contiguous()
        return f(y)[..., :T].movedim(-1, ax).contiguous()
    return g


def token_scaled(f, n=256):
    """Divide each token's n-wide head vector by its own FP8 absmax scale, run f, multiply back.
    Takes the per-token magnitude out before per-channel (along-token) blocks; costs 8 bits per n values."""
    def g(x):
        xs = x.float().unflatten(-1, (-1, n))
        sc = xs.abs().amax(-1, keepdim=True).clamp(max=448.0).to(torch.float8_e4m3fn).float()
        safe = torch.where(sc > 0, sc, torch.ones_like(sc))
        y = f((xs / safe).flatten(-2).to(x.dtype)).float().unflatten(-1, (-1, n))
        return (y * safe).flatten(-2).to(x.dtype)
    return g


for _bits in (2, 3, 4):  # "tlm<b>[_blk]" / "ta<b>_<blk>": per channel, blocks along tokens (KIVI-style for K)
    for _blk in (32, 64, 128):
        _n = f"tlm{_bits}" + ("" if _blk == 32 else f"_{_blk}")
        FORMATS[_n] = along_tokens((lambda b, k: lambda x: fq_lm(x, b, k))(_bits, _blk), _blk)
        BITS[_n] = _bits + 8 / _blk
        FORMATS[f"ta{_bits}_{_blk}"] = along_tokens((lambda b, k: lambda x: fq_asym(x, b, k))(_bits, _blk), _blk)
        BITS[f"ta{_bits}_{_blk}"] = _bits + 32 / _blk
        FORMATS[f"taf{_bits}_{_blk}"] = along_tokens(
            (lambda b, k: lambda x: fq_asym(x, b, k, torch.float8_e4m3fn))(_bits, _blk), _blk)
        BITS[f"taf{_bits}_{_blk}"] = _bits + 16 / _blk
        FORMATS[f"tal{_bits}_{_blk}"] = along_tokens((lambda b, k: lambda x: fq_asym_lm(x, b, k))(_bits, _blk), _blk)
        BITS[f"tal{_bits}_{_blk}"] = _bits + 16 / _blk
        for _t in (_n, f"ta{_bits}_{_blk}"):  # "n<fmt>": per-token FP8 scale first
            FORMATS["n" + _t] = token_scaled(FORMATS[_t])
            BITS["n" + _t] = BITS[_t] + 8 / 256


# --------------------------------------------------------------------------- hooks
class KVQuant:
    """Fake-quantizes K (after RoPE) and V of every full-attention layer."""

    def __init__(self, model):
        self.kfmt = "none"
        self.vfmt = "none"
        self.record = False
        self.stats = {}
        self.cur_layer = None
        self.rope_calls = 0
        self.layers = [
            m for m in model.modules()
            if hasattr(m, "k_proj") and hasattr(m, "v_proj") and hasattr(m, "layer_idx")
        ]
        if not self.layers:
            sys.exit("No full-attention layers found (expected modules with k_proj/v_proj/layer_idx).")
        mod = sys.modules[type(self.layers[0]).__module__]
        if not hasattr(mod, "apply_rotary_pos_emb"):
            sys.exit(f"{mod.__name__} has no module-level apply_rotary_pos_emb to patch.")
        self._mod = mod
        self._orig_rope = mod.apply_rotary_pos_emb
        outer = self

        def rope(q, k, cos, sin, *a, **kw):
            q, k = outer._orig_rope(q, k, cos, sin, *a, **kw)
            outer.rope_calls += 1
            if outer.record:
                outer._stat(outer.cur_layer, "K", k)
            return q, outer.kq(k)

        mod.apply_rotary_pos_emb = rope
        self._handles = []
        for m in self.layers:
            self._handles.append(m.register_forward_pre_hook(self._make_pre(m.layer_idx)))
            self._handles.append(m.v_proj.register_forward_hook(self._make_vhook(m.layer_idx)))

    def _make_pre(self, idx):
        def pre(module, args, kwargs=None):
            self.cur_layer = idx
        return pre

    def _make_vhook(self, idx):
        def hook(module, args, output):
            if self.record:
                self._stat(idx, "V", output)
            return self.vq(output)
        return hook

    def kq(self, t):
        return FORMATS[self.kfmt](t)

    def vq(self, t):
        return FORMATS[self.vfmt](t)

    def _stat(self, layer, which, t):
        t = t.detach().float()
        flat = t.reshape(-1, t.shape[-1])
        chan_max = flat.abs().amax(0)
        s = self.stats.setdefault((layer, which), {"absmax": 0.0, "rms": 0.0, "n": 0, "chan_ratio": 0.0})
        s["absmax"] = max(s["absmax"], float(chan_max.max()))
        s["rms"] += float(flat.pow(2).mean().sqrt())
        s["n"] += 1
        med = float(chan_max.median().clamp_min(1e-12))
        s["chan_ratio"] = max(s["chan_ratio"], float(chan_max.max()) / med)

    def remove(self):
        self._mod.apply_rotary_pos_emb = self._orig_rope
        for h in self._handles:
            h.remove()


# --------------------------------------------------------------------------- model helpers
class _Capture(torch.nn.Module):
    """Stands in for lm_head: remembers the final hidden states, returns a tiny dummy."""

    def __init__(self):
        super().__init__()
        self.h = None

    def forward(self, h):
        self.h = h
        return h[..., :1]


@torch.no_grad()
def final_hidden(model, ids):
    head = model.lm_head
    cap = _Capture()
    model.lm_head = cap
    try:
        model(input_ids=ids, use_cache=False)
    finally:
        model.lm_head = head
    return cap.h[0]  # [T, H]


@torch.no_grad()
def compare(h_ref, h_q, W, ids, chunk=512):
    T = ids.shape[1]
    n = T - 1
    kl = torch.zeros(n, device=h_ref.device)
    top1 = 0
    nll_r = 0.0
    nll_q = 0.0
    tgt = ids[0, 1:]
    for i in range(0, n, chunk):
        j = min(i + chunk, n)
        lr = torch.log_softmax(h_ref[i:j].float() @ W.T, -1)
        lq = torch.log_softmax(h_q[i:j].float() @ W.T, -1)
        kl[i:j] = (lr.exp() * (lr - lq)).sum(-1)
        top1 += int((lr.argmax(-1) == lq.argmax(-1)).sum())
        t = tgt[i:j].unsqueeze(-1)
        nll_r += float(-lr.gather(-1, t).sum())
        nll_q += float(-lq.gather(-1, t).sum())
    q = n // 4
    return {
        "kl": float(kl.mean()), "kl_q1": float(kl[:q].mean()), "kl_q4": float(kl[-q:].mean()),
        "top1": top1 / n, "nll_r": nll_r / n, "nll_q": nll_q / n,
    }


def load_model(name, dtype, device):
    from transformers import AutoModelForCausalLM
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
    return model.to(device).eval()


def tiny_model(device):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    cfg = Qwen3_5TextConfig(
        vocab_size=2048, hidden_size=128, intermediate_size=256, num_hidden_layers=8,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64,
        linear_key_head_dim=32, linear_value_head_dim=32,
        linear_num_key_heads=4, linear_num_value_heads=4, tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    return Qwen3_5ForCausalLM(cfg).to(device).eval()


# --------------------------------------------------------------------------- self test
def selftest():
    torch.manual_seed(0)
    x = torch.randn(64, 256) * 2
    x[:, 7] *= 20  # an outlier channel
    ok = True
    print(f"{'format':8s} {'rel.err':>9s} {'idempotent':>11s} {'bits':>5s}")
    errs = {}
    for name, fn in FORMATS.items():
        y = fn(x)
        err = float((y - x).norm() / x.norm())
        again = fn(y)
        idem = bool(torch.allclose(again, y, atol=1e-5, rtol=1e-4))
        errs[name] = err
        print(f"{name:8s} {err:9.4f} {str(idem):>11s} {BITS[name]:5.2f}")
        # exempt: jit* add random noise; s4h* on this 2-D test input keep the first 4 *columns* (the sink axis is
        # tokens only for 3-D/4-D K/V), which the Hadamard then mixes, so a second pass differs; tq*/lm* store a new
        # norm / fp8 scale on the second pass (hlm*: after the rotation)
        if not idem and name not in ("none", "nvfp4g") and not name.startswith(("s4h", "jit", "tq", "lm", "hlm", "tlm", "ta", "ntlm", "nta", "taf", "tal")):
            print("not idempotent:", name)
            ok = False
    zero = torch.zeros(4, 256)  # one head: every block size (16, 32, 64, 256) divides it
    for name, fn in FORMATS.items():
        if not torch.equal(fn(zero), zero):
            print("zero input not preserved:", name)
            ok = False
    # sanity ordering: more bits must not be worse
    if not (errs["q8_0"] < errs["q4_0"] and errs["fp8"] < errs["nvfp4"]):
        print("unexpected error ordering")
        ok = False
    # E2M1 grid check: values on the grid with scale 1 survive exactly
    g = torch.tensor(E2M1_GRID + [-v for v in E2M1_GRID[1:]] + [0.0] * (16 - 15))
    g = g[:16].reshape(1, 16)
    if not torch.allclose(fq_nvfp4(g), g):
        print("E2M1 grid values not preserved")
        ok = False
    # tq on Gaussian vectors: per-coordinate MSE must match the Lloyd-Max distortion of N(0,1)
    # (0.1175, 0.03455, 0.00950 for 2, 3, 4 bits), and more bits must be better
    gx = torch.randn(4096, 256)
    for b, want in ((2, 0.1175), (3, 0.03455), (4, 0.00950)):
        mse = float(((fq_tq(gx, b) - gx) ** 2).mean())
        if abs(mse / want - 1) > 0.08:
            print(f"tq{b}: MSE {mse:.5f}, expected about {want}")
            ok = False
    lm = [float(((fq_lm(gx, b) - gx) ** 2).mean()) for b in (2, 3, 4)]
    if not (lm[0] > lm[1] > lm[2] and lm[2] < 0.02):  # absmax scaling of 32 Gaussians costs some MSE vs Lloyd-Max 0.0095
        print("lm MSE ordering/size unexpected:", lm)
        ok = False
    # the rotation spreads the outlier channel, so tq4 beats a plain 4-bit codebook on x
    if not errs["tq4"] < errs["q4_0"]:
        print("tq4 should beat q4_0 on input with an outlier channel")
        ok = False
    # bf16 in / bf16 out
    xb = x.bfloat16()
    for name, fn in FORMATS.items():
        if fn(xb).dtype != torch.bfloat16 or fn(xb).shape != xb.shape:
            print("dtype/shape problem:", name)
            ok = False
    print("SELFTEST", "OK" if ok else "FAILED")
    return ok


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--text", help="plain-text file with at least seq-len*windows tokens")
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--windows", type=int, default=2)
    ap.add_argument("--configs", default="q8_0/q8_0,fp8/fp8,nvfp4/nvfp4,nvfp4g/nvfp4g,mxfp4/mxfp4,"
                                         "q4_0/q4_0,q8_0/nvfp4,nvfp4/q8_0")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--tiny", action="store_true", help="random tiny Qwen3.5 model, checks the plumbing only")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(0 if selftest() else 1)

    dtype = getattr(torch, args.dtype)
    if args.tiny:
        model = tiny_model(args.device).to(dtype)
        vocab = model.config.vocab_size
        g = torch.Generator().manual_seed(1)
        all_ids = torch.randint(0, vocab, (1, args.seq_len * args.windows), generator=g)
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

    kv = KVQuant(model)
    W = model.get_output_embeddings().weight.detach().float()
    configs = [c.split("/") for c in args.configs.split(",")]
    for k, v in configs:
        if k not in FORMATS or v not in FORMATS:
            sys.exit(f"unknown format in {k}/{v}; choose from {list(FORMATS)}")
    print(f"attention layers with a KV cache: {len(kv.layers)}  device={args.device} dtype={args.dtype}")

    sums = {f"{k}/{v}": {"kl": 0, "kl_q1": 0, "kl_q4": 0, "top1": 0, "nll_r": 0, "nll_q": 0} for k, v in configs}
    for w in range(args.windows):
        ids = all_ids[:, w * args.seq_len:(w + 1) * args.seq_len].to(args.device)
        kv.kfmt = kv.vfmt = "none"
        kv.record = (w == 0)
        h_ref = final_hidden(model, ids)
        kv.record = False
        for k, v in configs:
            kv.kfmt, kv.vfmt = k, v
            h_q = final_hidden(model, ids)
            m = compare(h_ref, h_q, W, ids)
            for key in sums[f"{k}/{v}"]:
                sums[f"{k}/{v}"][key] += m[key] / args.windows
        kv.kfmt = kv.vfmt = "none"
        print(f"window {w + 1}/{args.windows} done", flush=True)

    if kv.rope_calls == 0:
        sys.exit("RoPE patch was never called - quantization was NOT applied. Aborting.")

    print("\nRange of the cached values (first window, unquantized). chan_ratio = biggest channel max / median channel max")
    print(f"{'layer':>5s} {'K absmax':>9s} {'K chan_ratio':>12s} {'V absmax':>9s} {'V chan_ratio':>12s}")
    for layer in sorted({l for l, _ in kv.stats}):
        ks, vs = kv.stats[(layer, "K")], kv.stats[(layer, "V")]
        print(f"{layer:5d} {ks['absmax']:9.2f} {ks['chan_ratio']:12.1f} {vs['absmax']:9.2f} {vs['chan_ratio']:12.1f}")

    print(f"\nResults vs unquantized, averaged over {args.windows} window(s) of {args.seq_len} tokens")
    print(f"{'K/V':16s} {'bits':>5s} {'KL':>9s} {'KL first1/4':>12s} {'KL last1/4':>11s} {'top1 agree':>11s} {'PPL ref':>8s} {'PPL quant':>9s}")
    for k, v in configs:
        s = sums[f"{k}/{v}"]
        bits = (BITS[k] + BITS[v]) / 2
        print(f"{k + '/' + v:16s} {bits:5.2f} {s['kl']:9.5f} {s['kl_q1']:12.5f} {s['kl_q4']:11.5f} "
              f"{100 * s['top1']:10.2f}% {torch.exp(torch.tensor(s['nll_r'])).item():8.3f} "
              f"{torch.exp(torch.tensor(s['nll_q'])).item():9.3f}")
    print("\nRule of thumb: KL under ~0.01 nats is usually invisible; compare KL last1/4 to first1/4 for drift.")
    kv.remove()


# Control formats for noise-floor checks: multiply every value by (1 + eps * N(0,1)). Not real storage formats.
def _jitter(eps):
    def f(x):
        return x * (1 + eps * torch.randn_like(x, dtype=torch.float32)).to(x.dtype)
    return f


for _n, _e in (("jit4", 1e-4), ("jit3", 1e-3), ("jit2", 1e-2)):
    FORMATS[_n] = _jitter(_e)
    BITS[_n] = 16


if __name__ == "__main__":
    main()
