"""Fused decode attention over the packed cache layouts of kvpack.py (issue #57).

One query token, GQA. K and V are packed with kvpack.pack on tensors shaped [Hkv, T, D] (blocks run along D).
The kernel reads the packed bytes and scales straight from memory, dequantizes in registers, and does an online
softmax per T-split; a small torch step combines the splits. `python kvattn.py` checks the output against
unpack-then-SDPA and times it against bf16 SDPA and the unfused path.
"""
import sys
import time

import torch
import triton
import triton.language as tl

import kvpack

FMT_ID = {"fp8": 0, "q4_0": 1, "nvfp4": 2, "mxfp4": 3}
SCALE_KEY = {"fp8": "c", "q4_0": "d", "nvfp4": "s", "mxfp4": "e"}


@triton.jit
def _deq(FMT: tl.constexpr, q_ptr, s_ptr, rows, e, D: tl.constexpr):
    """rows [BT,1] int64 row index (head*T + t), e [1,D] element index -> fp32 [BT,D]."""
    if FMT == 0:
        b = tl.load(q_ptr + rows * D + e).to(tl.int32)
        m = (b & 7).to(tl.float32)
        ex = (b >> 3) & 15
        v = tl.where(ex == 0, m * (1.0 / 512.0), (1.0 + m * 0.125) * tl.exp2((ex - 7).to(tl.float32)))
        return tl.where((b >> 7) == 1, -v, v)
    elif FMT == 1 or FMT == 3:
        b = tl.load(q_ptr + rows * (D // 2) + (e // 32) * 16 + (e % 16)).to(tl.int32)
        nib = (b >> (((e // 16) % 2) * 4)) & 15
        if FMT == 1:
            d = tl.load(s_ptr + rows * (D // 32) + e // 32).to(tl.float32)
            return (nib.to(tl.float32) - 8.0) * d
        else:
            eb = tl.load(s_ptr + rows * (D // 32) + e // 32).to(tl.int32)
            sc = tl.where(eb > 0, tl.exp2((eb - 127).to(tl.float32)), 0.0)
            c = nib & 7
            m = (c & 1).to(tl.float32)
            ex = c >> 1
            g = tl.where(ex == 0, m * 0.5, (1.0 + 0.5 * m) * tl.exp2((ex - 1).to(tl.float32)))
            return tl.where((nib & 8) > 0, -g, g) * sc
    else:
        b = tl.load(q_ptr + rows * (D // 2) + (e // 16) * 8 + (e % 8)).to(tl.int32)
        nib = (b >> (((e // 8) % 2) * 4)) & 15
        sb = tl.load(s_ptr + rows * (D // 16) + e // 16).to(tl.int32)
        sm = (sb & 7).to(tl.float32)
        sx = (sb >> 3) & 15
        sc = tl.where(sx == 0, sm * (1.0 / 512.0), (1.0 + sm * 0.125) * tl.exp2((sx - 7).to(tl.float32)))
        c = nib & 7
        m = (c & 1).to(tl.float32)
        ex = c >> 1
        g = tl.where(ex == 0, m * 0.5, (1.0 + 0.5 * m) * tl.exp2((ex - 1).to(tl.float32)))
        return tl.where((nib & 8) > 0, -g, g) * sc


@triton.jit
def _attn(Q, Kq, Ks, Vq, Vs, O, M, L, T, sm_scale, S,
          FMT: tl.constexpr, D: tl.constexpr, G: tl.constexpr, GP: tl.constexpr, BT: tl.constexpr, SPLIT_LEN: tl.constexpr):
    h = tl.program_id(0)
    sp = tl.program_id(1)
    g = tl.arange(0, GP)[:, None]
    d = tl.arange(0, D)[None, :]
    q = tl.load(Q + (h * G + g) * D + d, mask=g < G, other=0.0).to(tl.float32)
    m_i = tl.full([GP], float("-inf"), tl.float32)
    l_i = tl.zeros([GP], tl.float32)
    acc = tl.zeros([GP, D], tl.float32)
    t0 = sp * SPLIT_LEN
    for t in range(t0, tl.minimum(t0 + SPLIT_LEN, T), BT):
        tt = t + tl.arange(0, BT)
        tm = tt < T
        rows = (h * T + tt).to(tl.int64)[:, None]
        k = tl.where(tm[:, None], _deq(FMT, Kq, Ks, rows, d, D), 0.0)
        s = tl.dot(q.to(tl.bfloat16), tl.trans(k.to(tl.bfloat16))) * sm_scale
        s = tl.where(tm[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        v = tl.where(tm[:, None], _deq(FMT, Vq, Vs, rows, d, D), 0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v.to(tl.bfloat16))
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new
    base = (h * S + sp) * GP
    tl.store(O + (base + g) * D + d, acc)
    tl.store(M + base + tl.arange(0, GP), m_i)
    tl.store(L + base + tl.arange(0, GP), l_i)


@triton.jit
def _nib(FMT: tl.constexpr, q_ptr, s_ptr, rows, p, D: tl.constexpr):
    """Nibble formats: lane p holds element lo(p) in its low nibble and hi(p) in its high nibble. rows [BT,1], p [1,D/2]."""
    b = tl.load(q_ptr + rows * (D // 2) + p).to(tl.int32)
    if FMT == 2:
        blk = p // 8
        sb = tl.load(s_ptr + rows * (D // 16) + blk).to(tl.int32)
        sm = (sb & 7).to(tl.float32)
        sx = (sb >> 3) & 15
        sc = tl.where(sx == 0, sm * (1.0 / 512.0), (1.0 + sm * 0.125) * tl.exp2((sx - 7).to(tl.float32)))
    elif FMT == 3:
        eb = tl.load(s_ptr + rows * (D // 32) + p // 16).to(tl.int32)
        sc = tl.where(eb > 0, tl.exp2((eb - 127).to(tl.float32)), 0.0)
    else:
        sc = tl.load(s_ptr + rows * (D // 32) + p // 16).to(tl.float32)
    lo = b & 15
    hi = b >> 4
    if FMT == 1:
        return (lo.to(tl.float32) - 8.0) * sc, (hi.to(tl.float32) - 8.0) * sc
    else:
        cl = lo & 7
        ml = (cl & 1).to(tl.float32)
        gl = tl.where((cl >> 1) == 0, ml * 0.5, (1.0 + 0.5 * ml) * tl.exp2(((cl >> 1) - 1).to(tl.float32)))
        ch = hi & 7
        mh = (ch & 1).to(tl.float32)
        gh = tl.where((ch >> 1) == 0, mh * 0.5, (1.0 + 0.5 * mh) * tl.exp2(((ch >> 1) - 1).to(tl.float32)))
        return tl.where((lo & 8) > 0, -gl, gl) * sc, tl.where((hi & 8) > 0, -gh, gh) * sc


@triton.jit
def _attn4(Q, Kq, Ks, Vq, Vs, O, M, L, T, sm_scale, S,
           FMT: tl.constexpr, D: tl.constexpr, G: tl.constexpr, GP: tl.constexpr, BT: tl.constexpr, SPLIT_LEN: tl.constexpr):
    h = tl.program_id(0)
    sp = tl.program_id(1)
    HD: tl.constexpr = D // 2
    g = tl.arange(0, GP)[:, None]
    p = tl.arange(0, HD)[None, :]
    if FMT == 2:
        lo_i = (p // 8) * 16 + p % 8
        hi_i = lo_i + 8
    else:
        lo_i = (p // 16) * 32 + p % 16
        hi_i = lo_i + 16
    qb = Q + (h * G + g) * D
    q_lo = tl.load(qb + lo_i, mask=g < G, other=0.0).to(tl.bfloat16)
    q_hi = tl.load(qb + hi_i, mask=g < G, other=0.0).to(tl.bfloat16)
    m_i = tl.full([GP], float("-inf"), tl.float32)
    l_i = tl.zeros([GP], tl.float32)
    a_lo = tl.zeros([GP, HD], tl.float32)
    a_hi = tl.zeros([GP, HD], tl.float32)
    t0 = sp * SPLIT_LEN
    for t in range(t0, tl.minimum(t0 + SPLIT_LEN, T), BT):
        tt = t + tl.arange(0, BT)
        tm = tt < T
        rows = (h * T + tt).to(tl.int64)[:, None]
        k_lo, k_hi = _nib(FMT, Kq, Ks, rows, p, D)
        s = tl.dot(q_lo, tl.trans(tl.where(tm[:, None], k_lo, 0.0).to(tl.bfloat16)))
        s += tl.dot(q_hi, tl.trans(tl.where(tm[:, None], k_hi, 0.0).to(tl.bfloat16)))
        s = tl.where(tm[None, :], s * sm_scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        pr = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        v_lo, v_hi = _nib(FMT, Vq, Vs, rows, p, D)
        prb = pr.to(tl.bfloat16)
        a_lo = a_lo * alpha[:, None] + tl.dot(prb, tl.where(tm[:, None], v_lo, 0.0).to(tl.bfloat16))
        a_hi = a_hi * alpha[:, None] + tl.dot(prb, tl.where(tm[:, None], v_hi, 0.0).to(tl.bfloat16))
        l_i = l_i * alpha + tl.sum(pr, 1)
        m_i = m_new
    base = (h * S + sp) * GP
    tl.store(O + (base + g) * D + lo_i, a_lo)
    tl.store(O + (base + g) * D + hi_i, a_hi)
    tl.store(M + base + tl.arange(0, GP), m_i)
    tl.store(L + base + tl.arange(0, GP), l_i)


def attend(fmt, q, pk, pv, T, split_len=512, bt=32, nw=4):
    """q [Hq, D] (any float dtype); pk, pv from kvpack.pack on [Hkv, T, D]. Returns [Hq, D] float32."""
    Hq, D = q.shape
    Hkv = pk["shape"][0]
    G = Hq // Hkv
    GP = 16
    S = triton.cdiv(T, split_len)
    dev = q.device
    O = torch.empty(Hkv, S, GP, D, device=dev, dtype=torch.float32)
    M = torch.empty(Hkv, S, GP, device=dev, dtype=torch.float32)
    L = torch.empty(Hkv, S, GP, device=dev, dtype=torch.float32)
    kq, vq = pk["c" if fmt == "fp8" else "q"], pv["c" if fmt == "fp8" else "q"]
    ks, vs = pk.get(SCALE_KEY[fmt], kq), pv.get(SCALE_KEY[fmt], vq)
    (_attn if fmt == "fp8" else _attn4)[(Hkv, S)](q.contiguous(), kq, ks, vq, vs, O, M, L, T, D ** -0.5, S,
                    FMT=FMT_ID[fmt], D=D, G=G, GP=GP, BT=bt, SPLIT_LEN=split_len, num_warps=nw)
    Mf = M.max(1, keepdim=True).values
    w = torch.exp(M - Mf)
    out = (O * w[..., None]).sum(1) / (L * w).sum(1)[..., None]
    return out[:, :G].reshape(Hq, D)


def reference(fmt, q, pk, pv, T):
    k = kvpack.unpack(fmt, pk, torch.float32)
    v = kvpack.unpack(fmt, pv, torch.float32)
    Hq, D = q.shape
    o = torch.nn.functional.scaled_dot_product_attention(q.float()[None, :, None], k[None], v[None], enable_gqa=True)
    return o[0, :, 0]


def timeit(f, n=30):
    try:
        f()
    except triton.runtime.errors.OutOfResources:
        return float('inf')
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        f()
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


def main(T=32768, Hq=16, Hkv=2, D=256):
    dev = "cuda"
    torch.manual_seed(0)
    q = torch.randn(Hq, D, device=dev, dtype=torch.bfloat16)
    K = torch.randn(Hkv, T, D, device=dev, dtype=torch.bfloat16)
    V = torch.randn(Hkv, T, D, device=dev, dtype=torch.bfloat16)
    qb, Kb, Vb = q[None, :, None], K[None], V[None]
    print(f"{torch.cuda.get_device_name()}  T={T}  Hq={Hq} Hkv={Hkv} D={D}")
    print(f"bf16 SDPA: {timeit(lambda: torch.nn.functional.scaled_dot_product_attention(qb, Kb, Vb, enable_gqa=True)):.3f} ms, "
          f"{(K.numel() + V.numel()) * 2 / 2**20:.1f} MiB")
    for f in ("fp8", "q4_0", "nvfp4", "mxfp4"):
        pk, pv = kvpack.pack(f, K), kvpack.pack(f, V)
        ref = reference(f, q, pk, pv, T)
        out = attend(f, q, pk, pv, T)
        err = (out - ref).abs().max().item()
        rel = err / ref.abs().max().item()
        best = min(((timeit(lambda: attend(f, q, pk, pv, T, sl, bt, nw)), sl, bt, nw) for sl in (64, 128, 256, 512) for bt in (16, 32, 64) for nw in (4, 8)))
        un = timeit(lambda: reference(f, q, pk, pv, T))
        mb = (kvpack.nbytes(pk) + kvpack.nbytes(pv)) / 2**20
        print(f"  {f:6s} {mb:5.1f} MiB  max abs err vs unpack+SDPA {err:.2e} (rel {rel:.1e})  fused {best[0]:.3f} ms "
              f"(split {best[1]}, tile {best[2]}, warps {best[3]})  unfused {un:.3f} ms")
        assert rel < 2e-2, (f, err)


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:2]))
