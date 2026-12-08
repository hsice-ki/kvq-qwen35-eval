"""Allocate formats from predictor values only (no measured scan on the target model).
Calibration (one scale and exponent per component type) is fitted on the --calib model's measured scan,
then applied to every target model's predictor json.

  python kvs_pred_alloc.py --calib pred_08B.json --calib-sens sens.json --targets pred_2B.json:6,pred_4B.json:8 --out cfgs
"""
import argparse, json, math
import kvs_pred as P

BITS = {"none": 16, "fp8": 8, "nvfp4": 4.5, "q4_0": 4.5, "mxfp4": 4.25}
FEAT = {"K": "kl", "V": "out"}


def fit(xs, ys):
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True)
    ap.add_argument("--calib-sens", required=True)
    ap.add_argument("--targets", required=True)
    ap.add_argument("--feat-k", default="kl")
    ap.add_argument("--feat-v", default="out")
    ap.add_argument("--sizes", default="0.45,0.41,0.38,0.36,0.34,0.32")
    ap.add_argument("--out", default="cfgs")
    a = ap.parse_args()
    feat = {"K": a.feat_k, "V": a.feat_v}
    cal = json.load(open(a.calib))
    S = P.load_measured(a.calib_sens, 6)
    coef = {}
    for c in "KV":
        pts = [(math.log(max(cal[f"{c}|{l}|{f}"][feat[c]], 1e-12)), math.log(max(S[(c, l, f)], 1e-9)))
               for (cc, l, f) in S if cc == c]
        coef[c] = fit([p[0] for p in pts], [p[1] for p in pts])
        print(f"calib {c}: log KL = {coef[c][0]:.2f} + {coef[c][1]:.2f} log {feat[c]} (n={len(pts)})")
    for spec in a.targets.split(","):
        path, n = spec.split(":"); n = int(n)
        pr = json.load(open(path))
        cost = {}
        for key, v in pr.items():
            c, l, f = key.split("|")
            cost[(c, int(l), f)] = math.exp(coef[c][0] + coef[c][1] * math.log(max(v[feat[c]], 1e-12)))
        comps = [(c, l) for c in "KV" for l in range(n)]
        U = 2e-5
        res = {}
        for B in [0.002 * 1.12 ** i for i in range(0, 40)]:
            cap = int(B / U); dp = {0: (0.0, [])}
            for c, l in comps:
                nd = {}
                for used, (bits, ch) in dp.items():
                    for f in BITS:
                        kl = 0 if f == "none" else cost[(c, l, f)]
                        u = used + int(round(kl / U))
                        if u > cap: continue
                        nb = bits + BITS[f]
                        if u not in nd or nb < nd[u][0]: nd[u] = (nb, ch + [f])
                dp = nd
            bits, ch = min(dp.values(), key=lambda x: x[0])
            size = bits / (2 * n * 16)
            res[round(size, 3)] = f"none+{':'.join(ch[:n])}/{':'.join(ch[n:])}"
        out = []
        for t in [float(x) for x in a.sizes.split(",")]:
            s = min(res, key=lambda z: abs(z - t))
            out.append(res[s]); print(path, f"target {t:.2f} -> size {100*s:.1f}%", res[s])
        open(f"{a.out}_{path.split('_')[-1].split('.')[0]}.txt", "w").write(",".join(out))


if __name__ == "__main__":
    main()
