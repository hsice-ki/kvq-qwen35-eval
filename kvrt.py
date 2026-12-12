#!/usr/bin/env python3
"""
kvrt.py - a real packed KV cache for Qwen3.5 in Hugging Face transformers (option 1 of the runtime plan).

The full-attention layers keep their K/V as packed codes, plus a bf16 window: the first `sink` tokens and the
last `recent`..`recent+evict` tokens. Two kinds of format:
  lm<b>[_blk]   per token: b-bit Lloyd-Max codewords, one FP8 scale per `blk` channels of a token
  taf<b>_<blk>  per channel (KIVI-style): b-bit uniform levels, an FP8 minimum and FP8 step per channel for
                every group of `blk` tokens; tokens are packed only in whole groups, so the window holds
                recent..recent+blk tokens
Decode unpacks the packed part into a temporary bf16 tensor and runs normal attention (NOT fused, so it is
slower than a bf16 cache; the point of this file is real memory and real accuracy).

Use a model with the learned K/V scales already folded in (the `*-kvsmooth-HF` models); the cache itself
only quantizes whatever K (after RoPE) and V the model produces.

Usage
  python kvrt.py --selftest                              # packing and cache logic, no model
  python kvrt.py --model <dir> --text moby.txt --fmt "lm3:lm3:lm3_16:lm4:lm4:lm3_16/lm4_64" --recent 64 --sink 4 \
                 --ctx 8192,32768 --acc-ctx 8192
"""
import argparse
import re
import sys
import time

import torch

import kvq_eval as Q


# --------------------------------------------------------------------------- packing
def parse_spec(s):
    """'lm3' -> (3, 32, False), 'lm4_64' -> (4, 64, False), 'taf3_128' -> (3, 128, True)."""
    m = re.fullmatch(r"lm([234])(?:_(\d+))?", s)
    if m:
        return int(m.group(1)), int(m.group(2) or 32), False
    m = re.fullmatch(r"taf([234])_(\d+)", s)
    if m:
        return int(m.group(1)), int(m.group(2)), True
    raise ValueError(f"unsupported format {s!r}; use lm<2|3|4>[_<block>] or taf<2|3|4>_<tokens>")


def _codebook(bits, device):
    _, c, mids = Q._tq_consts(256, bits, device)
    return c, mids


def _pack_codes(code, bits):
    if bits == 4:
        c = code.reshape(-1, 2)
        return (c[:, 0] | (c[:, 1] << 4)).to(torch.uint8)
    if bits == 3:
        c = code.reshape(-1, 8).to(torch.int32)
        v = sum(c[:, i] << (3 * i) for i in range(8))
        return torch.stack([v & 255, (v >> 8) & 255, (v >> 16) & 255], -1).to(torch.uint8).reshape(-1)
    if bits == 2:
        c = code.reshape(-1, 4).to(torch.int32)
        return sum(c[:, i] << (2 * i) for i in range(4)).to(torch.uint8)
    raise ValueError(bits)


def _unpack_codes(p, bits):
    if bits == 4:
        return torch.stack([p & 15, p >> 4], -1).reshape(-1)
    if bits == 3:
        o = p.reshape(-1, 3).to(torch.int32)
        v = o[:, 0] | (o[:, 1] << 8) | (o[:, 2] << 16)
        return torch.stack([(v >> (3 * i)) & 7 for i in range(8)], -1).reshape(-1)
    if bits == 2:
        o = p.to(torch.int32)
        return torch.stack([(o >> (2 * i)) & 3 for i in range(4)], -1).reshape(-1)
    raise ValueError(bits)


def pack(x, spec):
    """x [..., T, D] -> dict of uint8 tensors. Matches kvq_eval lm<b> / taf<b>_<blk> exactly after unpack.
    taf needs T to be a multiple of the group size; "s" then holds [..., T/blk, 2 (min, step), D] FP8 bytes."""
    bits, blk, asym = spec
    if asym:
        T, D = x.shape[-2:]
        xs = x.float().reshape(*x.shape[:-2], T // blk, blk, D)
        lo = xs.amin(-2, keepdim=True).clamp(-448, 448).to(torch.float8_e4m3fn)
        st = ((xs.amax(-2, keepdim=True) - lo.float()) / (2 ** bits - 1)).clamp(max=448).to(torch.float8_e4m3fn)
        stf = st.float()
        safe = torch.where(stf > 0, stf, torch.ones_like(stf))
        code = ((xs - lo.float()) / safe).round().clamp(0, 2 ** bits - 1).to(torch.uint8)
        return {"q": _pack_codes(code.reshape(-1), bits), "s": torch.cat([lo, st], -2).view(torch.uint8).reshape(-1),
                "shape": tuple(x.shape)}
    c, mids = _codebook(bits, x.device)
    xb = x.float().reshape(-1, blk)
    s = (xb.abs().amax(-1, keepdim=True) / c[-1]).clamp(max=448.0).to(torch.float8_e4m3fn)
    sf = s.float()
    safe = torch.where(sf > 0, sf, torch.ones_like(sf))
    code = torch.bucketize(xb / safe, mids).to(torch.uint8)
    return {"q": _pack_codes(code.reshape(-1), bits), "s": s.view(torch.uint8).reshape(-1), "shape": tuple(x.shape)}


def unpack(p, spec, dtype=torch.bfloat16):
    bits, blk, asym = spec
    if asym:
        T, D = p["shape"][-2:]
        lead = p["shape"][:-2]
        code = _unpack_codes(p["q"], bits).float().reshape(*lead, T // blk, blk, D)
        ls = p["s"].view(torch.float8_e4m3fn).float().reshape(*lead, T // blk, 2, D)
        lo, st = ls[..., :1, :], ls[..., 1:, :]
        return (code * torch.where(st > 0, st, torch.ones_like(st)) + lo).reshape(p["shape"]).to(dtype)
    c, _ = _codebook(bits, p["q"].device)
    code = _unpack_codes(p["q"], bits).long().reshape(-1, blk)
    s = p["s"].view(torch.float8_e4m3fn).float().reshape(-1, 1)
    return (c[code] * s).reshape(p["shape"]).to(dtype)


def nbytes(p):
    return sum(v.numel() * v.element_size() for k, v in p.items() if k != "shape")


# --------------------------------------------------------------------------- cache layer
GROW = 4096  # packed buffers grow in steps of this many tokens


def _row_bytes(spec, D):
    """Bytes per token row of codes, and per row of the scale buffer (lm: one row per token; taf: one row of
    2*D bytes per group of blk tokens)."""
    bits, blk, asym = spec
    return D * bits // 8, (2 * D if asym else D // blk)


class PackedMixin:
    """Replaces the K/V storage of a full-attention cache layer. Mixed into the model's own layer class so the
    DeltaNet states of the hybrid layer keep working.

    Packed rows live in preallocated per-head buffers [1, Hkv, cap, row bytes], the layout the fused kernel reads.
    The bf16 part is one buffer [sink | window]: sn sink tokens (kept for good) followed by wn recent tokens."""

    def _init_packed(self, kspec, vspec, recent, sink, evict, fused=False):
        self.unit = max([sp[1] for sp in (kspec, vspec) if sp[2]] or [1])  # taf: pack whole token groups only
        evict = max(evict, self.unit)
        self.kspec, self.vspec, self.recent, self.sink_n, self.evict, self.fused = kspec, vspec, recent, sink, evict, fused
        self.n = 0
        self.nf = 0                   # tokens in packed storage
        self.sn = self.wn = 0         # sink and window tokens in the bf16 buffer
        self.bk = self.bv = None      # bf16 buffer [1, H, bcap, D]
        self.kq = self.ks = self.vq = self.vs = None
        self.cap = 0
        self.skip = False             # the fused attention reads this layer's cache directly for the current step
        self.packed_ready = True

    def _grow(self, need, k):
        if need <= self.cap:
            return
        B, H, _, D = k.shape
        cap = ((need + GROW - 1) // GROW) * GROW
        rq, rs = _row_bytes(self.kspec, D)
        vq, vs = _row_bytes(self.vspec, D)
        rows = lambda sp, c: c // sp[1] if sp[2] else c  # taf scale rows: one per token group
        shapes = ((cap, rq), (rows(self.kspec, cap), rs), (cap, vq), (rows(self.vspec, cap), vs))
        new = [torch.empty(B, H, c, r, dtype=torch.uint8, device=k.device) for c, r in shapes]
        if self.cap:
            for n_, o_ in zip(new, (self.kq, self.ks, self.vq, self.vs)):
                n_[:, :, :o_.shape[2]] = o_
        self.kq, self.ks, self.vq, self.vs = new
        self.cap = cap

    def _append(self, k, v):
        c = k.shape[-2]
        nb = self.sn + self.wn
        if self.bk is None or nb + c > self.bk.shape[-2]:
            B, H, _, D = k.shape
            bcap = max(nb + c, self.sink_n + self.recent + self.evict + c)
            nk = torch.empty(B, H, bcap, D, dtype=k.dtype, device=k.device)
            nv = torch.empty_like(nk)
            if nb:
                nk[:, :, :nb], nv[:, :, :nb] = self.bk[:, :, :nb], self.bv[:, :, :nb]
            self.bk, self.bv = nk, nv
        self.bk[:, :, nb:nb + c] = k
        self.bv[:, :, nb:nb + c] = v
        s = min(self.sink_n - self.sn, c) if self.n < self.sink_n else 0
        self.sn += s
        self.wn += c - s
        self.n += c

    def _evict(self, e):
        B, H, _, D = self.bk.shape
        self._grow(self.nf + e, self.bk)
        lo = self.sn
        for buf, spec, q, s in ((self.bk, self.kspec, self.kq, self.ks), (self.bv, self.vspec, self.vq, self.vs)):
            p = pack(buf[:, :, lo:lo + e], spec)
            q[:, :, self.nf:self.nf + e] = p["q"].view(B, H, e, -1)
            g = spec[1] if spec[2] else 1  # tokens per scale row
            s[:, :, self.nf // g:(self.nf + e) // g] = p["s"].view(B, H, e // g, -1)
            tail = buf[:, :, lo + e:lo + self.wn].clone()
            buf[:, :, lo:lo + self.wn - e] = tail
        self.nf += e
        self.wn -= e
        goal = self.sink_n + self.recent + self.evict + 1  # all a decode step needs; a big prefill chunk left more
        if self.bk.shape[-2] > goal + 32:
            self.bk, self.bv = self.bk[:, :, :goal].clone(), self.bv[:, :, :goal].clone()

    def far(self, q, s, spec, dtype):
        """Dequantize the packed tokens to [1, Hkv, nf, D]."""
        B, H, _, rq = q.shape
        D = rq * 8 // spec[0]
        ns = self.nf // spec[1] if spec[2] else self.nf
        p = {"q": q[:, :, :self.nf].contiguous().view(-1), "s": s[:, :, :ns].contiguous().view(-1), "shape": (B, H, self.nf, D)}
        return unpack(p, spec, dtype)

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        self._append(key_states, value_states)
        if self.fused and (key_states.shape[-2] > 1 or self.nf):
            # the fused kernels (decode: kvrt_fused.fused_decode, prefill chunks: fused_prefill) read the packed
            # buffers and the bf16 buffer directly, nothing is dequantized or concatenated here
            self.skip = True
            return key_states, value_states
        # attention sees: sink + dequantized packed tokens + the whole bf16 window (before eviction)
        sn, wn, dt = self.sn, self.wn, key_states.dtype
        parts_k, parts_v = [self.bk[:, :, :sn]], [self.bv[:, :, :sn]]
        if self.nf:
            parts_k.append(self.far(self.kq, self.ks, self.kspec, dt))
            parts_v.append(self.far(self.vq, self.vs, self.vspec, dt))
        parts_k.append(self.bk[:, :, sn:sn + wn])
        parts_v.append(self.bv[:, :, sn:sn + wn])
        out = torch.cat(parts_k, -2), torch.cat(parts_v, -2)
        if wn > self.recent + self.evict:
            self._evict((wn - self.recent) // self.unit * self.unit)
        return out

    def after_fused(self):
        """Called by the fused attention once it has read the cache: now move old window tokens into packed storage."""
        self.skip = False
        if self.wn > self.recent + self.evict:
            self._evict((self.wn - self.recent) // self.unit * self.unit)

    def get_seq_length(self):
        return self.n

    def kv_bytes(self):
        t = 0
        for x in (self.bk, self.bv, self.kq, self.ks, self.vq, self.vs):  # allocated size, including unused tails
            if x is not None:
                t += x.numel() * x.element_size()
        return t


def make_cache(model, kfmts, vfmts, recent, sink, evict=16, fused=False):
    """A DynamicCache whose full-attention layers store packed K/V. kfmts, vfmts: one spec string or one per
    full-attention layer."""
    from transformers import DynamicCache
    cfg = model.config.get_text_config()
    cache = DynamicCache(config=cfg)
    attn = [i for i, t in enumerate(cfg.layer_types) if t == "full_attention"]
    kf = kfmts if len(kfmts) == len(attn) else kfmts * len(attn)
    vf = vfmts if len(vfmts) == len(attn) else vfmts * len(attn)
    if len(kf) != len(attn) or len(vf) != len(attn):
        raise ValueError(f"need 1 or {len(attn)} formats per side, got {len(kfmts)} and {len(vfmts)}")
    for o, i in enumerate(attn):
        old = cache.layers[i]
        layer = type("Packed" + type(old).__name__, (PackedMixin, type(old)), {})()
        cache.layers[i] = layer
        layer._init_packed(parse_spec(kf[o]), parse_spec(vf[o]), recent, sink, evict, fused)
    return cache


def cache_bytes(cache):
    return sum(l.kv_bytes() for l in cache.layers if getattr(l, "packed_ready", False))


def bf16_cache_bytes(cache):
    t = 0
    for l in cache.layers:
        if getattr(l, "is_initialized", False) and getattr(l, "keys", None) is not None and not hasattr(l, "kspec"):
            t += l.keys.numel() * l.keys.element_size() + l.values.numel() * l.values.element_size()
    return t


# --------------------------------------------------------------------------- self test
def selftest():
    torch.manual_seed(0)
    ok = True
    x = torch.randn(1, 2, 100, 256) * 3
    x[0, 0, 5] *= 30
    x[0, 1, 7] = 0
    x = torch.cat([x, torch.randn(1, 2, 28, 256) - 2], 2)  # 128 tokens: whole taf groups of 32, 64 and 128
    x[0, 1, :, 9] += 40  # an offset channel
    for name in ("lm2", "lm3", "lm3_16", "lm4", "lm4_16", "lm4_64", "taf3_32", "taf3_128", "taf4_64", "taf2_128"):
        spec = parse_spec(name)
        p = pack(x, spec)
        same = torch.equal(unpack(p, spec, torch.float32), Q.FORMATS[name](x))
        bpv = nbytes(p) * 8 / x.numel()
        good = same and abs(bpv - Q.BITS[name]) < 1e-6
        ok &= good
        print(f"{name:7s} exact={same} bits/value={bpv:.3f} (table {Q.BITS[name]:.3f})")
    # bf16 in and out
    xb = x.bfloat16()
    ok &= torch.equal(unpack(pack(xb, (3, 32, False)), (3, 32, False)), Q.FORMATS["lm3"](xb))
    ok &= torch.equal(unpack(pack(xb, (3, 128, True)), (3, 128, True)), Q.FORMATS["taf3_128"](xb))

    class L:  # a stand-in for a cache layer
        is_initialized = True

        def lazy_initialization(self, *a):
            pass

    taf8 = Q.along_tokens(lambda t: Q.fq_asym(t, 3, 8, torch.float8_e4m3fn), 8)
    for kspec, vspec, fk, fv in (((3, 32, False), (4, 32, False), Q.FORMATS["lm3"], Q.FORMATS["lm4"]),
                                 ((3, 8, True), (3, 8, True), taf8, taf8)):
        layer = L()
        layer.__class__ = type("P", (PackedMixin, L), {})
        layer._init_packed(kspec, vspec, recent=8, sink=2, evict=4)
        k_all, v_all = torch.randn(1, 2, 60, 64), torch.randn(1, 2, 60, 64) + 1
        pos = 0
        for c in (7, 1, 1, 20, 1, 1, 1, 28):  # prefill-like chunks and decode steps
            nfar = layer.nf  # tokens already packed before this call
            k, v = layer.update(k_all[:, :, pos:pos + c], v_all[:, :, pos:pos + c])
            pos += c
            ok &= layer.get_seq_length() == pos and k.shape[-2] == pos and v.shape[-2] == pos
            ok &= nfar % layer.unit == 0
            # the returned tokens: the last `c` and the sink are bf16-exact, the packed ones are the quantized values
            ok &= torch.equal(k[..., -c:, :], k_all[:, :, pos - c:pos]) and torch.equal(k[..., :2, :], k_all[:, :, :2])
            if nfar:
                ok &= torch.equal(k[..., 2:2 + nfar, :], fk(k_all[:, :, 2:2 + nfar]))
                ok &= torch.equal(v[..., 2:2 + nfar, :], fv(v_all[:, :, 2:2 + nfar]))
        print("cache layer logic", kspec, "OK" if ok else "FAILED", f"| window held {layer.wn} tokens, {layer.nf} tokens packed")
    print("SELFTEST", "OK" if ok else "FAILED")
    return ok


# --------------------------------------------------------------------------- model run
def load(model_dir, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    try:
        m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16)
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
    return m.to(device).eval(), AutoTokenizer.from_pretrained(model_dir)


@torch.no_grad()
def run_once(model, ids, P, D, cache, chunk, dev):
    """Prefill ids[:P] in chunks, then teacher-forced decode of D tokens. Returns (log-probs [D,V] on CPU,
    memory dict, decode ms/token)."""
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = None
    tp = time.time()
    for i in range(0, P, chunk):
        out = model(input_ids=ids[:, i:min(i + chunk, P)].to(dev), cache=cache, use_cache=True, logits_to_keep=1)
    torch.cuda.synchronize()
    prefill_s = time.time() - tp
    after_prefill = torch.cuda.memory_allocated() - base
    prefill_peak = torch.cuda.max_memory_allocated() - base
    torch.cuda.reset_peak_memory_stats()
    lp = [torch.log_softmax(out.logits[0, -1].float(), -1).cpu()]
    t0 = time.time()
    for i in range(P, P + D - 1):
        out = model(input_ids=ids[:, i:i + 1].to(dev), cache=cache, use_cache=True, logits_to_keep=1)
        lp.append(torch.log_softmax(out.logits[0, -1].float(), -1).cpu())
    torch.cuda.synchronize()
    ms = (time.time() - t0) / max(D - 1, 1) * 1000
    return torch.stack(lp), {"steady": after_prefill, "peak": prefill_peak, "dpeak": torch.cuda.max_memory_allocated() - base,
                             "prefill_s": prefill_s}, ms


def compare(ref, q):
    kl = (ref.exp() * (ref - q)).sum(-1)
    return {"top1": float((ref.argmax(-1) == q.argmax(-1)).float().mean()) * 100, "kl": float(kl.mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--text")
    ap.add_argument("--fmt", default="lm3_16/lm4", help="K/V; each side one spec or one per attention layer, ':'-separated")
    ap.add_argument("--recent", type=int, default=64)
    ap.add_argument("--sink", type=int, default=4)
    ap.add_argument("--evict", type=int, default=16, help="window may hold up to recent+evict tokens before packing")
    ap.add_argument("--ctx", default="8192,32768", help="context lengths for the memory run")
    ap.add_argument("--acc-ctx", type=int, default=8192, help="context length for the accuracy run (small chunks)")
    ap.add_argument("--decode", type=int, default=128, help="teacher-forced decode steps compared against bf16")
    ap.add_argument("--chunk", type=int, default=512, help="prefill chunk for the memory run")
    ap.add_argument("--acc-chunk", type=int, default=64, help="prefill chunk for the accuracy run (<= recent)")
    ap.add_argument("--fused", action="store_true", help="also run the fused Triton decode attention (kvrt_fused.py)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if not (a.model and a.text):
        sys.exit("--model and --text are required (or --selftest)")
    dev = "cuda"
    model, tok = load(a.model, dev)
    ids = tok(open(a.text, encoding="utf-8", errors="ignore").read(), return_tensors="pt").input_ids
    ctxs = [int(c) for c in a.ctx.split(",") if c]
    need = max(ctxs + [a.acc_ctx]) + a.decode
    if ids.shape[1] < need:
        sys.exit(f"text has {ids.shape[1]} tokens, need {need}")
    ids = ids[:, :need]
    kf, vf = a.fmt.split("/")
    kfs, vfs = kf.split(":"), vf.split(":")
    mk = lambda: make_cache(model, kfs, vfs, a.recent, a.sink, a.evict)
    from transformers import DynamicCache
    bf = lambda: DynamicCache(config=model.config.get_text_config())
    weights = torch.cuda.memory_allocated() / 2**20
    print(f"model {a.model}  weights {weights:.0f} MiB  fmt {a.fmt} r{a.recent} s{a.sink} evict {a.evict}")

    mkf = lambda: make_cache(model, kfs, vfs, a.recent, a.sink, a.evict, fused=True)
    hooks = []

    def build(name):
        if name == "fused":
            import kvrt_fused
            c = mkf()
            hooks.append(kvrt_fused.Fused(model, c))
            return c
        return {"bf16": bf, "packed": mk}[name]()

    def release():
        while hooks:
            hooks.pop().remove()

    modes = ["bf16", "packed"] + (["fused"] if a.fused else [])
    print(f"\nAccuracy vs bf16 cache: prefill {a.acc_ctx} tokens in chunks of {a.acc_chunk}, then {a.decode} teacher-forced decode steps")
    ref, _, ms_ref = run_once(model, ids, a.acc_ctx, a.decode, bf(), a.acc_chunk, dev)
    for name in modes[1:]:
        lp, _, ms = run_once(model, ids, a.acc_ctx, a.decode, build(name), a.acc_chunk, dev)
        release()
        m = compare(ref, lp)
        print(f"  {name:7s} top-1 agreement {m['top1']:.2f}%   KL {m['kl']:.5f}   decode {ms:.1f} ms/token (bf16 {ms_ref:.1f})", flush=True)

    print("\nMemory (MiB above the weights; steady = after prefill, prefill peak and decode peak include temporaries)")
    print(f"{'ctx':>7s} {'cache':>8s} {'KV stored':>10s} {'steady':>8s} {'prefill pk':>10s} {'decode pk':>10s} {'decode ms/tok':>14s} {'prefill s':>10s}")
    for T in ctxs:
        res = {}
        for name in modes:
            c = build(name)
            _, mem, ms = run_once(model, ids, T, 16, c, a.chunk, dev)
            release()
            kvb = cache_bytes(c) if name != "bf16" else bf16_cache_bytes(c)
            res[name] = (kvb, mem, ms)
            print(f"{T:7d} {name:>8s} {kvb / 2**20:10.1f} {mem['steady'] / 2**20:8.1f} {mem['peak'] / 2**20:10.1f} "
                  f"{mem['dpeak'] / 2**20:10.1f} {ms:14.1f} {mem['prefill_s']:10.2f}", flush=True)
            del c
        b = res["bf16"]
        for name in modes[1:]:
            r = res[name]
            print(f"{'':7s} {name + ' saving':>8s} {100 * (1 - r[0] / b[0]):9.1f}% {100 * (1 - r[1]['steady'] / b[1]['steady']):7.1f}% "
                  f"{100 * (1 - r[1]['peak'] / b[1]['peak']):9.1f}% {100 * (1 - r[1]['dpeak'] / b[1]['dpeak']):9.1f}%")


if __name__ == "__main__":
    main()
