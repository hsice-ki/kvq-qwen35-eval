"""Fused decode attention over the packed lm cache of kvrt.py (Triton).

One query token per sequence. The packed far tokens are read as codes and scales and dequantized in registers,
so no bf16 copy of the cache is ever built. The small bf16 part (sink + window) is attended with torch and merged
with the packed part through the usual log-sum-exp rescaling.
"""
import torch
import triton
import triton.language as tl

import kvrt

BT = 16        # tokens per tile
GP = 16        # q heads per kv head, padded to the tensor-core minimum


@triton.jit
def _dq(bq, bs, t, d, tm, cb, ROWQ: tl.constexpr, ROWS: tl.constexpr, BITS: tl.constexpr, BLK: tl.constexpr):
    """Dequantize rows t (tile of tokens) x columns d to fp32. bq/bs point at this head's code/scale rows."""
    row = bq + t[:, None] * ROWQ
    m = tm[:, None]
    if BITS == 4:
        b = tl.load(row + d[None, :] // 2, mask=m, other=0).to(tl.int32)
        code = (b >> ((d[None, :] % 2) * 4)) & 15
    elif BITS == 3:
        p = row + (d[None, :] // 8) * 3
        v = tl.load(p, mask=m, other=0).to(tl.int32) | (tl.load(p + 1, mask=m, other=0).to(tl.int32) << 8) \
            | (tl.load(p + 2, mask=m, other=0).to(tl.int32) << 16)
        code = (v >> ((d[None, :] % 8) * 3)) & 7
    else:
        b = tl.load(row + d[None, :] // 4, mask=m, other=0).to(tl.int32)
        code = (b >> ((d[None, :] % 4) * 2)) & 3
    sb = tl.load(bs + t[:, None] * ROWS + d[None, :] // BLK, mask=m, other=0).to(tl.int32)
    e = (sb >> 3) & 15
    man = (sb & 7).to(tl.float32)
    sc = tl.where(e == 0, man * 0.001953125, (1.0 + man * 0.125) * tl.exp2((e - 7).to(tl.float32)))  # FP8 E4M3, scale >= 0
    return tl.load(cb + code) * sc


@triton.jit
def _far_attn(Q, KQ, KS, VQ, VS, CBK, CBV, PO, PM, PL, nf, cap, scale,
              G: tl.constexpr, D: tl.constexpr, KBITS: tl.constexpr, KBLK: tl.constexpr,
              VBITS: tl.constexpr, VBLK: tl.constexpr, BT: tl.constexpr, GP: tl.constexpr):
    h = tl.program_id(0)
    sp = tl.program_id(1)
    nsplit = tl.num_programs(1)
    per = tl.cdiv(tl.cdiv(nf, nsplit), BT) * BT
    lo = sp * per
    hi = tl.minimum(lo + per, nf)
    d = tl.arange(0, D)
    g = tl.arange(0, GP)
    q = tl.load(Q + (h * G + g[:, None]) * D + d[None, :], mask=g[:, None] < G, other=0.0)
    ROWKQ: tl.constexpr = D * KBITS // 8
    ROWKS: tl.constexpr = D // KBLK
    ROWVQ: tl.constexpr = D * VBITS // 8
    ROWVS: tl.constexpr = D // VBLK
    kq = KQ + h * cap * ROWKQ
    ks = KS + h * cap * ROWKS
    vq = VQ + h * cap * ROWVQ
    vs = VS + h * cap * ROWVS
    m_i = tl.full([GP], float("-inf"), tl.float32)
    l_i = tl.zeros([GP], tl.float32)
    acc = tl.zeros([GP, D], tl.float32)
    for start in range(lo, hi, BT):
        t = start + tl.arange(0, BT)
        tm = t < hi
        k = _dq(kq, ks, t, d, tm, CBK, ROWKQ, ROWKS, KBITS, KBLK).to(tl.bfloat16)
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where(tm[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = _dq(vq, vs, t, d, tm, CBV, ROWVQ, ROWVS, VBITS, VBLK).to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    o = (h * nsplit + sp) * GP
    tl.store(PO + (o + g[:, None]) * D + d[None, :], acc)
    tl.store(PM + o + g, m_i)
    tl.store(PL + o + g, l_i)


_CB = {}


def _cb(bits, dev):
    if (bits, dev) not in _CB:
        _CB[(bits, dev)] = kvrt._codebook(bits, dev)[0].float().contiguous()
    return _CB[(bits, dev)]


def fused_decode(q, layer, scale):
    """q [1, Hq, 1, D] -> attention output [1, 1, Hq, D] over sink + packed + window of `layer`."""
    _, Hq, _, D = q.shape
    H = layer.wk.shape[1]
    G = Hq // H
    assert G <= GP and q.shape[0] == 1
    qf = q.reshape(H, G, D)
    # bf16 part: sink + window
    kw = torch.cat([layer.sk, layer.wk], -2)[0] if layer.sk is not None else layer.wk[0]
    vw = torch.cat([layer.sv, layer.wv], -2)[0] if layer.sv is not None else layer.wv[0]
    s = torch.einsum("hgd,hnd->hgn", qf.float(), kw.float()) * scale
    m_w = s.amax(-1)
    p = torch.exp(s - m_w[..., None])
    acc_w = torch.einsum("hgn,hnd->hgd", p, vw.float())
    parts = [(acc_w[:, None], m_w[:, None], p.sum(-1)[:, None])]  # [H, splits=1, G, ...]
    nf = layer.nf
    if nf:
        nsplit = max(1, min(64, nf // 512))
        po = torch.empty(H, nsplit, GP, D, device=q.device, dtype=torch.float32)
        pm = torch.empty(H, nsplit, GP, device=q.device, dtype=torch.float32)
        pl = torch.empty(H, nsplit, GP, device=q.device, dtype=torch.float32)
        kb, kblk = layer.kspec
        vb, vblk = layer.vspec
        _far_attn[(H, nsplit)](qf.contiguous(), layer.kq, layer.ks, layer.vq, layer.vs, _cb(kb, q.device), _cb(vb, q.device),
                               po, pm, pl, nf, layer.cap, scale, G=G, D=D, KBITS=kb, KBLK=kblk, VBITS=vb, VBLK=vblk,
                               BT=BT, GP=GP, num_warps=4)
        parts.append((po[:, :, :G], pm[:, :, :G], pl[:, :, :G]))
    M = torch.cat([m for _, m, _ in parts], 1).amax(1)                    # [H, G]
    num = sum((a * torch.exp(m - M[:, None])[..., None]).sum(1) for a, m, _ in parts)
    den = sum((l * torch.exp(m - M[:, None])).sum(1) for _, m, l in parts)
    return (num / den[..., None]).reshape(1, 1, Hq, D).to(q.dtype)


# --------------------------------------------------------------------------- hook into transformers attention
class Fused:
    """Routes decode steps (one query token) of packed layers to the fused kernel; everything else is unchanged."""

    def __init__(self, model, cache):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        self.cache = cache
        impl = model.config.get_text_config()._attn_implementation
        self.table, self.impl, self.orig = ALL_ATTENTION_FUNCTIONS, impl, ALL_ATTENTION_FUNCTIONS[impl]
        ALL_ATTENTION_FUNCTIONS[impl] = self.attend

    def attend(self, module, q, k, v, attention_mask, scaling=None, **kw):
        layer = self.cache.layers[module.layer_idx]
        if getattr(layer, "skip", False):
            out = fused_decode(q, layer, scaling if scaling is not None else q.shape[-1] ** -0.5)
            layer.after_fused()
            return out, None
        return self.orig(module, q, k, v, attention_mask, scaling=scaling, **kw)

    def remove(self):
        self.table[self.impl] = self.orig


def test():
    """Fused decode attention against dequantize + torch SDPA, on random K/V."""
    torch.manual_seed(0)
    dev = "cuda"
    H, Hq, D = 2, 8, 256
    worst = 0.0
    ok = True
    for kf, vf in (("lm3", "lm4"), ("lm3_16", "lm4_64"), ("lm4", "lm3_16")):
        for n in (40, 300, 5000):
            layers = []
            for fused in (False, True):
                L = type("L", (), {"is_initialized": True, "lazy_initialization": lambda s, *a: None})
                layer = type("P", (kvrt.PackedMixin, L), {})()
                layer._init_packed(kvrt.parse_spec(kf), kvrt.parse_spec(vf), 64, 4, 16, fused)
                layers.append(layer)
            K = (torch.randn(1, H, n + 1, D, device=dev) * 2).bfloat16()
            V = torch.randn(1, H, n + 1, D, device=dev).bfloat16()
            for layer in layers:
                for i in range(0, n, 64):
                    layer.update(K[:, :, i:min(i + 64, n)], V[:, :, i:min(i + 64, n)])
            q = torch.randn(1, Hq, 1, D, device=dev).bfloat16()
            k_all, v_all = layers[0].update(K[:, :, n:], V[:, :, n:])
            ref = torch.nn.functional.scaled_dot_product_attention(q.float(), k_all.float(), v_all.float(), enable_gqa=True, scale=D ** -0.5)
            layers[1].update(K[:, :, n:], V[:, :, n:])
            out = fused_decode(q, layers[1], D ** -0.5).float().reshape(1, 1, Hq, D).transpose(1, 2)
            err = float((out - ref).abs().max())
            worst = max(worst, err)
            good = err < 2e-2
            ok &= good
            print(f"{kf}/{vf} n={n:5d} packed={layers[1].nf:5d} max|fused-ref|={err:.2e} {'ok' if good else 'BAD'}")
    print("FUSED TEST", "OK" if ok else "FAILED", f"worst {worst:.2e}")
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if test() else 1)
