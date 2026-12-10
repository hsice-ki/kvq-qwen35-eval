"""Paired exact McNemar test of each config against the first (unquantized) config, from kvs_mc.py --preds files."""
import json, sys
from math import comb

def p_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n)

for path in sys.argv[1:]:
    for name, d in json.load(open(path)).items():
        gold = d["gold"]; cfgs = list(d["cfgs"]); ref = cfgs[0]
        for key in ("acc_norm", "acc"):
            r = d["cfgs"][ref][key]
            for c in cfgs[1:]:
                x = d["cfgs"][c][key]
                lost = sum(a == g and b != g for a, b, g in zip(r, x, gold))   # right unquantized, wrong quantized
                gain = sum(a != g and b == g for a, b, g in zip(r, x, gold))
                flips = sum(a != b for a, b in zip(r, x))
                print(f"{name:10s} {key:8s} cfg{cfgs.index(c)}  n={len(gold)}  answers changed {flips:3d}  lost {lost:3d}  gained {gain:3d}  net {gain-lost:+d} ({100*(gain-lost)/len(gold):+.1f} pts)  p={p_exact(lost, gain):.3f}")
