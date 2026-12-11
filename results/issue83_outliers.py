#!/usr/bin/env python3
"""#83: does Qwen3.5's K (after RoPE) and V have outliers for a Hadamard rotation to spread?

Per attention layer, on one window of real text, with and without the 256-wide Hadamard rotation that hnvfp4/hlm use:
  kurt   mean / max excess kurtosis per (head, channel) over tokens (Gaussian = 0; big = outlier channels)
  crest  mean over blocks of max|x| / rms(x) in blocks of 32 (what a per-32 absmax scale sees; Gaussian about 2.4)
Rotation should help when it lowers crest. Run on a GPU:
  python results/issue83_outliers.py --model ~/Desktop/models/Qwen3.5-0.8B-HF --text ~/Desktop/kvq/moby.txt
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import kvq_eval  # noqa: E402
import kvs_eval as E  # noqa: E402


def stats(x):  # x: (tokens, heads, 256) float32
    z = x - x.mean(0)
    kurt = (z ** 4).mean(0) / (z ** 2).mean(0).clamp_min(1e-12) ** 2 - 3
    b = x.reshape(-1, 32)
    crest = b.abs().amax(-1) / b.pow(2).mean(-1).sqrt().clamp_min(1e-12)
    return kurt.mean().item(), kurt.max().item(), crest.mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--seq-len", type=int, default=8192)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    model = E.load_model(a.model, torch.bfloat16, "cuda")
    text = open(a.text, encoding="utf-8", errors="ignore").read()
    ids = AutoTokenizer.from_pretrained(a.model)(text, return_tensors="pt").input_ids[:, :a.seq_len].cuda()
    seen = {"k": [], "v": []}
    calls = [0]

    def probe_k(x):  # called twice per layer: pre-RoPE (prestore), then post-RoPE; keep the second
        calls[0] += 1
        if calls[0] % 2 == 0:
            seen["k"].append(x[0].transpose(0, 1).float())  # (B,H,T,D) -> (T,H,D)
        return x

    def probe_v(x):  # v_proj output (B,T,H*D)
        seen["v"].append(x[0].float().reshape(x.shape[1], -1, 256))
        return x

    kv = E.KVShare(model, {"none": lambda x: x, "pk": probe_k, "pv": probe_v})
    kv.set(E.parse_config("none+pk/pv", kv.n))
    with torch.no_grad():
        E.final_hidden(model, ids)
    kv.remove()
    assert len(seen["k"]) == len(seen["v"]) == kv.n, (len(seen["k"]), len(seen["v"]), kv.n)
    rot = kvq_eval._rot
    # self-check: the rotation is orthonormal, so it keeps each vector's norm
    x0 = seen["k"][0]
    assert torch.allclose(rot(x0).norm(dim=-1), x0.norm(dim=-1), rtol=1e-3, atol=1e-3)
    print(f"{os.path.basename(a.model.rstrip('/'))}, {a.seq_len} tokens of {os.path.basename(a.text)}")
    print("| layer | K kurt mean/max | K crest | K crest rotated | V kurt mean/max | V crest | V crest rotated |")
    print("|---|---|---|---|---|---|---|")
    for o in range(kv.n):
        k, v = seen["k"][o], seen["v"][o]
        km, kx, kc = stats(k)
        vm, vx, vc = stats(v)
        kr, vr = stats(rot(k))[2], stats(rot(v))[2]
        print(f"| {o} | {km:.2f} / {kx:.1f} | {kc:.2f} | {kr:.2f} | {vm:.2f} / {vx:.1f} | {vc:.2f} | {vr:.2f} |")
    g = torch.randn(a.seq_len, 2, 256, device="cuda")
    print(f"Gaussian reference: kurt {stats(g)[0]:.2f}, crest {stats(g)[2]:.2f}")


if __name__ == "__main__":
    main()
