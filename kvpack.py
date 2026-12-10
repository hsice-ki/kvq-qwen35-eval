"""Real packed storage for the cache formats in kvq_eval.py (issue #57).

pack(fmt, x) -> dict of uint8/fp16 tensors; unpack(fmt, p, dtype) -> tensor equal to kvq_eval.FORMATS[fmt](x).
Last dimension must be divisible by the block size. `python kvpack.py` checks bit-exactness against the fake
quantizers and prints real bytes per value; `--bench` times one decode-step attention (unpack then SDPA, not fused).
"""
import sys
import time

import torch

import kvq_eval as Q

GRID = torch.tensor(Q.E2M1_GRID)
MIDS = torch.tensor(Q.E2M1_MIDS)


def _blk(x, b):
    return x.float().reshape(-1, b)


def _nib(q):  # [n, b] uint8 0..15 -> [n, b/2]
    h = q.shape[-1] // 2
    return (q[:, :h] | (q[:, h:] << 4)).to(torch.uint8)


def _unnib(p):
    return torch.cat([p & 15, p >> 4], dim=-1)


def pack(fmt, x):
    shape = tuple(x.shape)
    if fmt == "fp8":
        return {"c": x.float().clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8), "shape": shape}
    if fmt == "q4_0":
        xb = _blk(x, 32)
        maxv = xb.gather(-1, xb.abs().argmax(-1, keepdim=True))
        d = (maxv / -8.0).half()
        df = d.float()
        safe = torch.where(df != 0, df, torch.ones_like(df))
        q = torch.floor(xb / safe + 8.5).clamp(0, 15).to(torch.uint8)
        return {"q": _nib(q), "d": d, "shape": shape}
    if fmt == "nvfp4":
        xb = _blk(x, 16)
        s = (xb.abs().amax(-1, keepdim=True) / 6.0).clamp(max=448.0).to(torch.float8_e4m3fn)
        sf = s.float()
        safe = torch.where(sf > 0, sf, torch.ones_like(sf))
        code = torch.bucketize(xb.abs() / safe, MIDS.to(x.device)).to(torch.uint8)
        code = code | ((xb < 0).to(torch.uint8) << 3)
        return {"q": _nib(code), "s": s.view(torch.uint8), "shape": shape}
    if fmt == "mxfp4":
        xb = _blk(x, 32)
        amax = xb.abs().amax(-1, keepdim=True)
        ok = amax > 0
        e = torch.floor(torch.log2(torch.where(ok, amax, torch.ones_like(amax)))) - 2.0
        scale = torch.pow(2.0, e)
        code = torch.bucketize(xb.abs() / scale, MIDS.to(x.device)).to(torch.uint8)
        code = code | ((xb < 0).to(torch.uint8) << 3)
        return {"q": _nib(code), "e": torch.where(ok, e + 127.0, torch.zeros_like(e)).to(torch.uint8), "shape": shape}
    raise ValueError(fmt)


def unpack(fmt, p, dtype=torch.bfloat16):
    shape = p["shape"]
    if fmt == "fp8":
        return p["c"].view(torch.float8_e4m3fn).float().to(dtype)
    q = _unnib(p["q"])
    if fmt == "q4_0":
        return ((q.float() - 8.0) * p["d"].float()).reshape(shape).to(dtype)
    grid = GRID.to(q.device)
    val = grid[(q & 7).long()] * torch.where((q & 8) > 0, -1.0, 1.0)
    if fmt == "nvfp4":
        return (val * p["s"].view(torch.float8_e4m3fn).float()).reshape(shape).to(dtype)
    if fmt == "mxfp4":
        e = p["e"].float()
        scale = torch.where(e > 0, torch.pow(2.0, e - 127.0), torch.zeros_like(e))
        return (val * scale).reshape(shape).to(dtype)
    raise ValueError(fmt)


def nbytes(p):
    return sum(v.numel() * v.element_size() for k, v in p.items() if k != "shape")


def selftest():
    torch.manual_seed(0)
    for dev in ("cpu",) + (("cuda",) if torch.cuda.is_available() else ()):
        for dt in (torch.float32, torch.bfloat16):
            x = (torch.randn(2, 64, 256, device=dev) * torch.rand(2, 64, 1, device=dev) * 5).to(dt)
            x[0, 0] = 0  # zero blocks
            x[1, 1, :40] *= 100  # outliers
            for f in ("fp8", "q4_0", "nvfp4", "mxfp4"):
                p = pack(f, x)
                ok = torch.equal(unpack(f, p, dt), Q.FORMATS[f](x))
                print(f"{dev} {str(dt)[6:]:9s} {f:6s} exact={ok}  bytes/value={nbytes(p) / x.numel():.4f}  (bits table {Q.BITS[f] / 8:.4f})")
                assert ok, (dev, dt, f)


def bench(T=32768, Hq=16, Hkv=2, D=256, n=30):
    dev = "cuda"
    torch.manual_seed(0)
    q = torch.randn(1, Hq, 1, D, device=dev, dtype=torch.bfloat16)
    K = torch.randn(1, Hkv, T, D, device=dev, dtype=torch.bfloat16)
    V = torch.randn(1, T, Hkv * D, device=dev, dtype=torch.bfloat16)

    def run(k, v):
        v = v.reshape(1, T, Hkv, D).transpose(1, 2)
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, enable_gqa=True)

    def t(f):
        f()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n):
            f()
        torch.cuda.synchronize()
        return (time.time() - t0) / n * 1000

    print(f"T={T}: bf16 cache {(K.numel() + V.numel()) * 2 / 2**20:.1f} MiB, decode attention {t(lambda: run(K, V)):.3f} ms")
    for f in ("fp8", "q4_0", "nvfp4", "mxfp4"):
        pk, pv = pack(f, K), pack(f, V)
        mb = (nbytes(pk) + nbytes(pv)) / 2**20
        ms = t(lambda: run(unpack(f, pk), unpack(f, pv)))
        print(f"  {f:6s} packed {mb:.1f} MiB ({mb * 2**20 / ((K.numel() + V.numel()) * 2) * 100:.1f}% of bf16), unpack+attention {ms:.3f} ms (unfused)")


if __name__ == "__main__":
    selftest()
    if "--bench" in sys.argv:
        bench()
