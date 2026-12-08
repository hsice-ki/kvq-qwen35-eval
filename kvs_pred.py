"""Cheap predictors of per-component K/V quantization sensitivity (issue #33).

One bf16 forward pass over one window records, for every full-attention layer, q and k (after RoPE), v and the
attention-output norm. For each component (K or V of layer l) and format f it computes, without running the model again:
  mse   relative MSE of the cached tensor
  kl    local attention KL(p || p') for K changes
  out   relative error of the attention output (p v) for the change
  outamp  out * (|o_proj output| / |layer input|)  -- error scaled by how much the layer writes into the residual stream
and compares each to the measured single-component KL (from a sensitivity-scan log or sens.json).

  python kvs_pred.py --model M --text moby.txt --sens-log sens_2B.log --report pred_2B.md --json pred_2B.json
"""
import argparse
import json
import re

import torch

import kvs_eval as E

FMT = ("fp8", "nvfp4", "q4_0", "mxfp4")


def ranks(x):
    o = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    for k, i in enumerate(o):
        r[i] = k
    return r


def corr(a, b):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5
    return num / den if den else 0.0


def load_measured(path, n):
    S = {}
    if path.endswith(".json"):
        for k, v in json.load(open(path)).items():
            c, l, f = k.split("|")
            S[(c, int(l), f)] = v
        return S
    for l in open(path, errors="ignore"):
        m = re.match(r"none\+(\S+)\s+([\d.]+)%\s+([\d.]+)", l)
        if not m or "/" not in m[1]:
            continue
        k, v = m[1].split("/")
        for comp, arr, other in (("K", k, v), ("V", v, k)):
            a = arr.split(":")
            nz = [(i, x) for i, x in enumerate(a) if x != "none"]
            if len(a) == n and len(nz) == 1 and set(other.split(":")) == {"none"}:
                S[(comp, nz[0][0], nz[0][1])] = float(m[3])
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--queries", type=int, default=384)
    ap.add_argument("--sens-log", required=True, help="scan log (kvs_eval output) or sens.json")
    ap.add_argument("--report", default="pred.md")
    ap.add_argument("--json", default="pred.json")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = E.load_model(a.model, torch.bfloat16, "cuda")
    ids = tok(open(a.text, encoding="utf-8", errors="ignore").read(), return_tensors="pt").input_ids[:, :a.seq_len].cuda()
    import kvq_eval
    fmts = {"none": lambda x: x}
    fmts.update(kvq_eval.FORMATS)
    kv = E.KVShare(model, fmts)
    n = kv.n
    cap = {o: {} for o in range(n)}

    base = kv._mod.apply_rotary_pos_emb

    def rope(q, k, cos, sin, *args, **kw):
        q2, k2 = base(q, k, cos, sin, *args, **kw)
        cap[kv.cur]["q"], cap[kv.cur]["k"] = q2.detach(), k2.detach()
        return q2, k2

    kv._mod.apply_rotary_pos_emb = rope
    hs = []
    for o, m in enumerate(kv.layers):
        hs.append(m.v_proj.register_forward_hook(lambda mod, i, out, o=o: cap[o].__setitem__("v", out.detach())))
        hs.append(m.o_proj.register_forward_hook(lambda mod, i, out, o=o: cap[o].__setitem__("onorm", float(out.float().norm()))))
        hs.append(m.register_forward_pre_hook(
            lambda mod, args, kwargs, o=o: cap[o].__setitem__("hnorm", float((args[0] if args else kwargs["hidden_states"]).float().norm())),
            with_kwargs=True))
    kv.set(E.parse_config("none", n))
    with torch.no_grad():
        E.final_hidden(model, ids)

    D = cap[0]["k"].shape[-1]
    scale = D ** -0.5
    g = torch.Generator(device="cpu").manual_seed(0)
    T = a.seq_len
    qi = torch.randint(64, T, (a.queries,), generator=g).sort().values.cuda()
    res = {}
    for o in range(n):
        q, k = cap[o]["q"].float(), cap[o]["k"].float()
        Hkv = k.shape[1]
        v = cap[o]["v"].float().reshape(1, T, Hkv, D).transpose(1, 2)
        rep = q.shape[1] // Hkv
        qs = q[:, :, qi]                                   # [1, Hq, Q, D]
        mask = torch.arange(T, device="cuda")[None, :] > qi[:, None]  # [Q, T] future keys

        def attn(kk):
            s = qs @ kk.repeat_interleave(rep, 1).transpose(-1, -2) * scale
            return torch.softmax(s.masked_fill(mask, float("-inf")), -1)

        vr = v.repeat_interleave(rep, 1)
        p0 = attn(k)
        o0 = p0 @ vr
        on = o0.norm()
        amp = cap[o]["onorm"] / max(cap[o]["hnorm"], 1e-9)
        for f in FMT:
            fn = kvq_eval.FORMATS[f]
            kq = fn(k)
            p1 = attn(kq)
            kl = float((p0 * (p0.clamp_min(1e-30).log() - p1.clamp_min(1e-30).log())).sum(-1).mean())
            outk = float((p1 @ vr - o0).norm() / on)
            msek = float(((kq - k) ** 2).sum() / (k ** 2).sum())
            res[("K", o, f)] = dict(mse=msek, kl=kl, out=outk ** 2, outamp=outk ** 2 * amp ** 2)
            vq = fn(v.transpose(1, 2).reshape(1, T, Hkv * D)).reshape(1, T, Hkv, D).transpose(1, 2)
            outv = float((p0 @ vq.repeat_interleave(rep, 1) - o0).norm() / on)
            msev = float(((vq - v) ** 2).sum() / (v ** 2).sum())
            res[("V", o, f)] = dict(mse=msev, kl=0.0, out=outv ** 2, outamp=outv ** 2 * amp ** 2)
        print(f"layer {o}: attn-out/input norm {amp:.3f}", flush=True)

    S = load_measured(a.sens_log, n)
    keys = [k for k in res if k in S]
    meas = [S[k] for k in keys]
    out = [f"model {a.model}, {len(keys)} components x formats, {a.queries} sampled queries, one {T}-token window", "",
           "| predictor | Pearson (log) | Spearman |", "|---|---|---|"]
    import math
    for name in ("mse", "kl", "out", "outamp"):
        pr = [res[k][name] for k in keys]
        if name == "kl":  # only defined for K
            sel = [i for i, k in enumerate(keys) if k[0] == "K"]
        else:
            sel = list(range(len(keys)))
        x = [math.log(max(pr[i], 1e-12)) for i in sel]
        y = [math.log(max(meas[i], 1e-9)) for i in sel]
        out.append(f"| {name}{' (K only)' if name == 'kl' else ''} | {corr(x, y):.3f} | {corr(ranks(x), ranks(y)):.3f} |")
    # layer-position baseline: last layer vs others
    pos = [float(k[1]) for k in keys]
    out.append(f"| layer index (baseline) | {corr(pos, [math.log(max(m, 1e-9)) for m in meas]):.3f} | {corr(ranks(pos), ranks(meas)):.3f} |")
    # does the predictor find the worst component?
    for name in ("out", "outamp"):
        top = sorted(keys, key=lambda k: -res[k][name])[:5]
        out.append("")
        out.append(f"top-5 by {name}: " + ", ".join(f"{c}{l}/{f}" for c, l, f in top))
    out.append("top-5 measured: " + ", ".join(f"{c}{l}/{f}" for c, l, f in sorted(keys, key=lambda k: -S[k])[:5]))
    open(a.report, "w").write("\n".join(out) + "\n")
    json.dump({f"{c}|{l}|{f}": v for (c, l, f), v in res.items()}, open(a.json, "w"))
    print("\n".join(out))


if __name__ == "__main__":
    main()
