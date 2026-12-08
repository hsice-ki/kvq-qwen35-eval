# Cheap predictor of per-component sensitivity (issue #33)

`kvs_pred.py` runs one 8192-token forward (moby, first window) and, from the captured q, k, v of each attention layer and 384 sampled queries, computes for every component (K or V of a layer) and format (fp8, nvfp4, q4_0, mxfp4):
- `mse`: relative MSE of the cached tensor
- `kl`: local attention KL(p || p') (K only)
- `out`: relative squared error of the attention output p·v (K and V)
- `outamp`: `out` times the squared ratio |o_proj output| / |layer input| (how much the layer writes into the residual stream)

Compared to the measured single-component KL from the scan (24 components x 4 formats on 0.8B and 2B, 32/64 on 4B; log-log). Raw: `results/predictor/`.

## Correlation with the measured scan (Pearson on logs / Spearman)
| predictor | 0.8B | 2B | 4B |
|---|---|---|---|
| mse | 0.67 / 0.76 | 0.58 / 0.64 | 0.60 / 0.61 |
| kl (K only) | 0.86 / 0.87 | 0.85 / 0.92 | 0.70 / 0.80 |
| out | 0.67 / 0.69 | 0.63 / 0.66 | 0.68 / 0.67 |
| outamp | 0.74 / 0.72 | 0.59 / 0.48 | 0.31 / 0.33 |
| layer index only | -0.03 / 0.02 | -0.10 / -0.16 | -0.54 / -0.44 |
The best single predictor is the attention-score KL for K (0.7-0.86). Nothing predicts V well; `outamp` ranks the last-layer V as most sensitive on 0.8B and 2B (the main thing the scan finds) but not on 4B, where it ranks K of layer 4 first. The measured top-5 on 4B are K0/K1/V0 (early layers), which none of the predictors rank high.

## Decision test: allocations built from predictions only
Per-type scale and exponent fitted on the 0.8B scan (K: `kl`, V: `out` or `outamp`), applied to 2B and 4B with no scan on them; knapsack at several budgets; each allocation measured on 4 chunks (moby 0, moby 4, mix 3, mix 5; 2x8192 each) next to the scan-based allocations from `results/models_2b_4b.md` on the same chunks. Mean top-1 vs bf16:

| model | size | predictor allocation | scan allocation | gap |
|---|---|---|---|---|
| 0.8B | ~35% | 97.39 (35.4%) | 97.76 (35.4%) | -0.37 |
| 0.8B | ~38-39% | 97.66 (38.9%) | 98.05 (37.2%) | -0.39 (and bigger) |
| 2B | ~37% | 97.60 (37.1%) | 97.84 (37.2%) | -0.24 |
| 2B | ~35% | 97.44 (35.3%) | 97.85 (35.4%) | -0.41 |
| 2B | ~33.5% | 97.40 (33.5%) | 97.64 (33.5%) | -0.24 |
| 4B | ~36% | 97.56 (35.0%) | 97.85 (36.3%) | -0.29 |
| 4B | ~37.7% | 97.75 (37.7%) | 97.85 (36.3%) | -0.10 (and bigger) |
Uniform nvfp4 K / fp8 V (39.1%): 97.60 / 97.68 / 97.44 on 0.8B / 2B / 4B, so predictor allocations at 37-38% are about equal to the uniform baseline or 0.1-0.3 better, while scan allocations are 0.2-0.5 better and smaller. Several predictor allocations give the last-layer V a 4-bit format (2B 38.9% and 35.4%: 97.10 and 96.94 with min 95.3), which is the failure the scan avoids.

## Conclusion
No cheap predictor tried matches the scan. The attention KL predicts K ranking fairly well, V poorly, and allocations from predictions lose about 0.2-0.4 points at equal size. The scan costs 6-10 minutes per model, so keep it. Cheap fixes not tried: always pin last-layer V to fp8 and use predictions only for the rest; fit the scale on 2B+4B instead of 0.8B alone.
Caveats: 4 chunks only (noise about 0.2); the 0.8B scan numbers use the fp32 output matrix and the predictor ones the bf16 one (#41 tracks the consistency check).
