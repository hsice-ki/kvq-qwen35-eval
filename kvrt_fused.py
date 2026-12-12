"""Fused attention over the packed cache of kvrt.py (Triton), batch size 1, causal.

Decode (one query token): split-K over the packed tokens, the bf16 sink + window, then a log-sum-exp merge.
Prefill chunks: the packed tokens are dequantized once per segment into a bounded bf16 scratch, then tiles of query
rows attend each segment and finally the bf16 buffer.
No full-length bf16 copy of the cache (and no K/V expanded to the q heads) is ever built.
"""
import torch
import triton
import triton.language as tl

import kvrt

BT = 16        # tokens per tile
GP = 16        # q heads per kv head, padded to the tensor-core minimum


@triton.jit
def _fp8(b):
    """FP8 E4M3 byte (in an int32) to fp32; the formats never store NaN (values are clamped to 448)."""
    e = (b >> 3) & 15
    man = (b & 7).to(tl.float32)
    v = tl.where(e == 0, man * 0.001953125, (1.0 + man * 0.125) * tl.exp2((e - 7).to(tl.float32)))
    return tl.where((b & 128) != 0, -v, v)


@triton.jit
def _dq(bq, bs, t, d, tm, cb, ROWQ: tl.constexpr, ROWS: tl.constexpr, BITS: tl.constexpr, BLK: tl.constexpr,
        ASYM: tl.constexpr):
    """Dequantize rows t (tile of tokens) x columns d to fp32. bq/bs point at this head's code/scale rows.
    ASYM (taf): bs holds one row per group of BLK tokens: D FP8 minimums, then D FP8 steps; value = min + code*step."""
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
    if ASYM:
        pr = bs + (t[:, None] // BLK) * ROWS + d[None, :]
        lo = _fp8(tl.load(pr, mask=m, other=0).to(tl.int32))
        st = _fp8(tl.load(pr + ROWS // 2, mask=m, other=0).to(tl.int32))
        return code.to(tl.float32) * st + lo
    sb = tl.load(bs + t[:, None] * ROWS + d[None, :] // BLK, mask=m, other=0).to(tl.int32)
    return tl.load(cb + code) * _fp8(sb)


@triton.jit
def _far_attn(Q, KQ, KS, VQ, VS, CBK, CBV, PO, PM, PL, nf, cap, nslots, scale,
              G: tl.constexpr, D: tl.constexpr, KBITS: tl.constexpr, KBLK: tl.constexpr,
              VBITS: tl.constexpr, VBLK: tl.constexpr, BT: tl.constexpr, GP: tl.constexpr,
              KASYM: tl.constexpr, VASYM: tl.constexpr):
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
    ROWKS: tl.constexpr = 2 * D if KASYM else D // KBLK
    ROWVQ: tl.constexpr = D * VBITS // 8
    ROWVS: tl.constexpr = 2 * D if VASYM else D // VBLK
    kq = KQ + h * cap * ROWKQ
    vq = VQ + h * cap * ROWVQ
    if KASYM:  # taf: one scale row per token group
        ks = KS + h * (cap // KBLK) * ROWKS
    else:
        ks = KS + h * cap * ROWKS
    if VASYM:
        vs = VS + h * (cap // VBLK) * ROWVS
    else:
        vs = VS + h * cap * ROWVS
    m_i = tl.full([GP], float("-inf"), tl.float32)
    l_i = tl.zeros([GP], tl.float32)
    acc = tl.zeros([GP, D], tl.float32)
    for start in range(lo, hi, BT):
        t = start + tl.arange(0, BT)
        tm = t < hi
        k = _dq(kq, ks, t, d, tm, CBK, ROWKQ, ROWKS, KBITS, KBLK, KASYM).to(tl.bfloat16)
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where(tm[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = _dq(vq, vs, t, d, tm, CBV, ROWVQ, ROWVS, VBITS, VBLK, VASYM).to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    o = (h * nslots + sp) * GP
    tl.store(PO + (o + g[:, None]) * D + d[None, :], acc)
    tl.store(PM + o + g, m_i)
    tl.store(PL + o + g, l_i)


@triton.jit
def _win_attn(Q, BK, BV, PO, PM, PL, nb, bcap, slot, nslots, scale,
              G: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, GP: tl.constexpr):
    """Attention over the bf16 buffer (sink + window); writes its partial result into slot `slot`."""
    h = tl.program_id(0)
    d = tl.arange(0, D)
    g = tl.arange(0, GP)
    q = tl.load(Q + (h * G + g[:, None]) * D + d[None, :], mask=g[:, None] < G, other=0.0)
    m_i = tl.full([GP], float("-inf"), tl.float32)
    l_i = tl.zeros([GP], tl.float32)
    acc = tl.zeros([GP, D], tl.float32)
    for start in range(0, nb, BT):
        t = start + tl.arange(0, BT)
        tm = t < nb
        off = (h * bcap + t[:, None]) * D + d[None, :]
        k = tl.load(BK + off, mask=tm[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where(tm[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(BV + off, mask=tm[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    o = (h * nslots + slot) * GP
    tl.store(PO + (o + g[:, None]) * D + d[None, :], acc)
    tl.store(PM + o + g, m_i)
    tl.store(PL + o + g, l_i)


@triton.jit
def _merge(PO, PM, PL, OUT, nslots, G: tl.constexpr, D: tl.constexpr, GP: tl.constexpr):
    """Combine the partial results of all slots with log-sum-exp rescaling."""
    h = tl.program_id(0)
    d = tl.arange(0, D)
    g = tl.arange(0, GP)
    M = tl.full([GP], float("-inf"), tl.float32)
    for s in range(nslots):
        M = tl.maximum(M, tl.load(PM + (h * nslots + s) * GP + g))
    num = tl.zeros([GP, D], tl.float32)
    den = tl.zeros([GP], tl.float32)
    for s in range(nslots):
        o = (h * nslots + s) * GP
        w = tl.exp(tl.load(PM + o + g) - M)
        num += w[:, None] * tl.load(PO + (o + g[:, None]) * D + d[None, :])
        den += w * tl.load(PL + o + g)
    out = num / den[:, None]
    tl.store(OUT + (h * G + g[:, None]) * D + d[None, :], out.to(tl.bfloat16), mask=g[:, None] < G)


@triton.jit
def _dq_seg(KQ, KS, VQ, VS, CBK, CBV, SK, SV, t0, ns, cap, scap,
            D: tl.constexpr, KBITS: tl.constexpr, KBLK: tl.constexpr, VBITS: tl.constexpr, VBLK: tl.constexpr,
            KASYM: tl.constexpr, VASYM: tl.constexpr, BT: tl.constexpr):
    """Dequantize packed tokens t0 .. t0+ns of kv head h into the bf16 scratch rows 0 .. ns."""
    h = tl.program_id(0)
    i = tl.program_id(1) * BT + tl.arange(0, BT)
    tm = i < ns
    t = t0 + i
    d = tl.arange(0, D)
    ROWKQ: tl.constexpr = D * KBITS // 8
    ROWKS: tl.constexpr = 2 * D if KASYM else D // KBLK
    ROWVQ: tl.constexpr = D * VBITS // 8
    ROWVS: tl.constexpr = 2 * D if VASYM else D // VBLK
    ks = KS + h * ((cap // KBLK) if KASYM else cap) * ROWKS
    vs = VS + h * ((cap // VBLK) if VASYM else cap) * ROWVS
    off = (h * scap + i[:, None]) * D + d[None, :]
    k = _dq(KQ + h * cap * ROWKQ, ks, t, d, tm, CBK, ROWKQ, ROWKS, KBITS, KBLK, KASYM)
    tl.store(SK + off, k.to(tl.bfloat16), mask=tm[:, None])
    v = _dq(VQ + h * cap * ROWVQ, vs, t, d, tm, CBV, ROWVQ, ROWVS, VBITS, VBLK, VASYM)
    tl.store(SV + off, v.to(tl.bfloat16), mask=tm[:, None])


@triton.jit
def _step(q, k, v, vis, m_i, l_i, acc, scale):
    """One online-softmax update of rows q against a bf16 tile (k, v); vis masks what each row may see."""
    s = tl.where(vis, tl.dot(q, tl.trans(k)) * scale, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(s, 1))
    m_use = tl.where(m_new == float("-inf"), 0.0, m_new)  # rows with nothing visible yet stay at zero
    p = tl.exp(s - m_use[:, None])
    alpha = tl.exp(m_i - m_use)
    return m_new, l_i * alpha + tl.sum(p, 1), acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)


@triton.jit
def _prefill_attn(Q, SK, SV, BK, BV, OUT, ACC, ML, ns, scap, nb, bcap, sn, wn, n, C, scale,
                  G: tl.constexpr, D: tl.constexpr, FIRST: tl.constexpr, LAST: tl.constexpr,
                  BM: tl.constexpr, BT: tl.constexpr):
    """A chunk of C query tokens (rows g*C + c of kv head h) against one dequantized segment of packed tokens
    (ns rows of the bf16 scratch SK/SV; all older than the chunk, so visible to every query). Between segments
    the online-softmax state (acc, max, sum) is kept in ACC/ML. The LAST launch also attends the bf16 buffer
    [sink | window], which ends with the chunk itself, causal by absolute position (n tokens in total; query c
    sits at n - C + c): sink token t is at t, window token w at n - wn + w; then it writes the output."""
    h = tl.program_id(0)
    r = tl.program_id(1) * BM + tl.arange(0, BM)
    rm = r < G * C
    g = r // C
    c = r % C
    d = tl.arange(0, D)
    q = tl.load(Q + ((h * G + g) * C + c)[:, None] * D + d[None, :], mask=rm[:, None], other=0.0)
    sr = h * G * C + r
    if FIRST:
        m_i = tl.full([BM], float("-inf"), tl.float32)
        l_i = tl.zeros([BM], tl.float32)
        acc = tl.zeros([BM, D], tl.float32)
    else:
        m_i = tl.load(ML + sr, mask=rm, other=float("-inf"))
        l_i = tl.load(ML + tl.num_programs(0) * G * C + sr, mask=rm, other=0.0)
        acc = tl.load(ACC + sr[:, None] * D + d[None, :], mask=rm[:, None], other=0.0)
    for start in range(0, ns, BT):
        t = start + tl.arange(0, BT)
        tm = t < ns
        off = (h * scap + t[:, None]) * D + d[None, :]
        k = tl.load(SK + off, mask=tm[:, None], other=0.0)
        v = tl.load(SV + off, mask=tm[:, None], other=0.0)
        m_i, l_i, acc = _step(q, k, v, tm[None, :], m_i, l_i, acc, scale)
    if LAST:
        for start in range(0, nb, BT):  # bf16 buffer: sink always visible, window causal
            t = start + tl.arange(0, BT)
            tm = t < nb
            qa = n - C + c[:, None]
            ta = tl.where(t[None, :] < sn, t[None, :], n - wn + (t[None, :] - sn))
            off = (h * bcap + t[:, None]) * D + d[None, :]
            k = tl.load(BK + off, mask=tm[:, None], other=0.0)
            v = tl.load(BV + off, mask=tm[:, None], other=0.0)
            m_i, l_i, acc = _step(q, k, v, tm[None, :] & (ta <= qa), m_i, l_i, acc, scale)
        out = acc / l_i[:, None]
        tl.store(OUT + (c * (G * tl.num_programs(0)) + h * G + g)[:, None] * D + d[None, :], out.to(tl.bfloat16),
                 mask=rm[:, None])
    else:
        tl.store(ML + sr, m_i, mask=rm)
        tl.store(ML + tl.num_programs(0) * G * C + sr, l_i, mask=rm)
        tl.store(ACC + sr[:, None] * D + d[None, :], acc, mask=rm[:, None])


SEG = 4096     # packed tokens dequantized per prefill segment
DQ_BT = 32     # tokens per program of _dq_seg


def fused_prefill(q, layer, scale, BM=64, BT=32, warps=4, stages=1, seg=SEG):
    """q [1, Hq, C, D] (the chunk just appended to `layer`) -> [1, C, Hq, D].
    Each segment of `seg` packed tokens is dequantized once into a bf16 scratch (2 * H * seg * D * 2 bytes),
    then all query tiles read it, so no full-length bf16 copy is built and no tile repeats the dequantization.
    Tiles: BM64 BT32 4 warps one stage (RTX 3060, 2B shapes); BM128 does not fit the 3060's shared memory."""
    _, Hq, C, D = q.shape
    H = layer.bk.shape[1]
    G = Hq // H
    assert q.shape[0] == 1
    qf = q.contiguous()
    dev = q.device
    out = torch.empty(1, C, Hq, D, device=dev, dtype=q.dtype)
    nf = layer.nf
    nseg = triton.cdiv(nf, seg)
    scap = min(seg, nf)
    sk = sv = acc = ml = qf  # dummies when unused
    if nf:
        kb, kblk, kasym = layer.kspec
        vb, vblk, vasym = layer.vspec
        sk = torch.empty(H, scap, D, device=dev, dtype=torch.bfloat16)
        sv = torch.empty_like(sk)
    if nseg > 1:
        acc = torch.empty(Hq * C, D, device=dev, dtype=torch.float32)
        ml = torch.empty(2, Hq * C, device=dev, dtype=torch.float32)
    grid = (H, triton.cdiv(G * C, BM))
    for i in range(max(nseg, 1)):
        t0 = i * seg
        ns = min(seg, nf - t0) if nf else 0
        if ns:
            _dq_seg[(H, triton.cdiv(ns, DQ_BT))](layer.kq, layer.ks, layer.vq, layer.vs, _cb(kb, dev), _cb(vb, dev),
                                              sk, sv, t0, ns, layer.cap, scap, D=D, KBITS=kb, KBLK=kblk, VBITS=vb,
                                              VBLK=vblk, KASYM=kasym, VASYM=vasym, BT=DQ_BT, num_warps=4)
        _prefill_attn[grid](qf, sk, sv, layer.bk, layer.bv, out, acc, ml, ns, scap, layer.sn + layer.wn,
                            layer.bk.shape[2], layer.sn, layer.wn, layer.n, C, scale, G=G, D=D, FIRST=i == 0,
                            LAST=i == max(nseg, 1) - 1, BM=BM, BT=BT, num_warps=warps, num_stages=stages)
    return out


_CB = {}


def _cb(bits, dev):
    if (bits, dev) not in _CB:
        _CB[(bits, dev)] = kvrt._codebook(bits, dev)[0].float().contiguous()
    return _CB[(bits, dev)]


def fused_decode(q, layer, scale):
    """q [1, Hq, 1, D] -> attention output [1, 1, Hq, D] over sink + packed + window of `layer`.
    Three kernel launches: packed part, bf16 part, merge."""
    _, Hq, _, D = q.shape
    H = layer.bk.shape[1]
    G = Hq // H
    assert G <= GP and q.shape[0] == 1
    nf, nb = layer.nf, layer.sn + layer.wn
    nsplit = max(1, min(64, nf // 512)) if nf else 0
    nslots = nsplit + 1
    dev = q.device
    po = torch.empty(H * nslots * GP, D, device=dev, dtype=torch.float32)
    pm = torch.empty(H * nslots * GP, device=dev, dtype=torch.float32)
    pl = torch.empty_like(pm)
    qf = q if q.is_contiguous() else q.contiguous()
    if nf:
        kb, kblk, kasym = layer.kspec
        vb, vblk, vasym = layer.vspec
        _far_attn[(H, nsplit)](qf, layer.kq, layer.ks, layer.vq, layer.vs, _cb(kb, dev), _cb(vb, dev),
                               po, pm, pl, nf, layer.cap, nslots, scale, G=G, D=D, KBITS=kb, KBLK=kblk,
                               VBITS=vb, VBLK=vblk, BT=BT, GP=GP, KASYM=kasym, VASYM=vasym, num_warps=4)
    _win_attn[(H,)](qf, layer.bk, layer.bv, po, pm, pl, nb, layer.bk.shape[2], nsplit, nslots, scale,
                    G=G, D=D, BT=BT, GP=GP, num_warps=4)
    out = torch.empty(1, 1, Hq, D, device=dev, dtype=q.dtype)
    _merge[(H,)](po, pm, pl, out, nslots, G=G, D=D, GP=GP, num_warps=4)
    return out


# --------------------------------------------------------------------------- hook into transformers attention
class Fused:
    """Routes attention of packed layers to the fused kernels (decode steps and prefill chunks). The model's
    attention_mask is not used: valid for batch size 1 with plain causal attention only."""

    def __init__(self, model, cache):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        self.cache = cache
        impl = model.config.get_text_config()._attn_implementation
        self.table, self.impl, self.orig = ALL_ATTENTION_FUNCTIONS, impl, ALL_ATTENTION_FUNCTIONS[impl]
        ALL_ATTENTION_FUNCTIONS[impl] = self.attend

    def attend(self, module, q, k, v, attention_mask, scaling=None, **kw):
        layer = self.cache.layers[module.layer_idx]
        if getattr(layer, "skip", False):
            sc = scaling if scaling is not None else q.shape[-1] ** -0.5
            out = fused_decode(q, layer, sc) if q.shape[2] == 1 else fused_prefill(q, layer, sc)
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
    for kf, vf in (("lm3", "lm4"), ("lm3_16", "lm4_64"), ("lm4", "lm3_16"), ("taf3_128", "taf3_128"),
                   ("taf3_64", "lm4"), ("lm3_16", "taf4_128")):
        for n in (40, 300, 5000):
            layers = []
            for fused in (False, True):
                L = type("L", (), {"is_initialized": True, "lazy_initialization": lambda s, *a: None})
                layer = type("P", (kvrt.PackedMixin, L), {})()
                layer._init_packed(kvrt.parse_spec(kf), kvrt.parse_spec(vf), 64, 4, 16, fused)
                layers.append(layer)
            K = (torch.randn(1, H, n + 1, D, device=dev) * 2 + torch.randn(D, device=dev)).bfloat16()  # per-channel offsets
            V = (torch.randn(1, H, n + 1, D, device=dev) - 0.5).bfloat16()
            for layer in layers:
                for i in range(0, n, 64):
                    layer.update(K[:, :, i:min(i + 64, n)], V[:, :, i:min(i + 64, n)])
                    if layer.skip:  # fused prefill chunk: the attention hook would evict after reading
                        layer.after_fused()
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
    # prefill: chunks of queries against packed + sink + window, causal, vs SDPA over the unfused cache's K/V
    for kf, vf in (("lm3_16", "lm4"), ("taf3_128", "taf3_128"), ("taf3_64", "lm4")):
        layers = []
        for fused in (False, True):
            L = type("L", (), {"is_initialized": True, "lazy_initialization": lambda s, *a: None})
            layer = type("P", (kvrt.PackedMixin, L), {})()
            layer._init_packed(kvrt.parse_spec(kf), kvrt.parse_spec(vf), 64, 4, 16, fused)
            layers.append(layer)
        for C in (512, 3, 512, 700, 64, 1, 512):
            K = (torch.randn(1, H, C, D, device=dev) * 2 + 0.3).bfloat16()
            V = (torch.randn(1, H, C, D, device=dev) - 0.5).bfloat16()
            q = torch.randn(1, Hq, C, D, device=dev).bfloat16()
            k_all, v_all = layers[0].update(K, V)
            n = k_all.shape[-2]
            mask = torch.arange(n, device=dev)[None, :] <= (n - C + torch.arange(C, device=dev))[:, None]
            ref = torch.nn.functional.scaled_dot_product_attention(q.float(), k_all.float(), v_all.float(), attn_mask=mask,
                                                                   enable_gqa=True, scale=D ** -0.5).transpose(1, 2)
            fl = layers[1]
            fl.update(K, V)
            if fl.skip:
                out = (fused_prefill(q, fl, D ** -0.5, seg=256) if C > 1 else fused_decode(q, fl, D ** -0.5)).float()
                fl.after_fused()
            else:  # decode with nothing packed yet goes the unfused way
                out = ref
            err = float((out - ref).abs().max())
            worst = max(worst, err)
            good = err < 2e-2 and fl.nf == layers[0].nf
            ok &= good
            print(f"prefill {kf}/{vf} chunk={C:4d} n={n:5d} packed={fl.nf:5d} max|fused-ref|={err:.2e} {'ok' if good else 'BAD'}")
    print("FUSED TEST", "OK" if ok else "FAILED", f"worst {worst:.2e}")
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if test() else 1)
