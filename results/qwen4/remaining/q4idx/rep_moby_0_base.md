# Cross-layer KV sharing findings

- **model:** ~/Desktop/models/Qwen4-35B-A3B-FP8
- **window:** 8192 tokens x 1
- **dtype:** float32
- **attention layers:** 10 (model layers [3, 7, 11, 15, 19, 23, 27, 31, 35, 39])
- **torch:** 2.15.0+cu132
- **date:** 2026-12-09 13:09
- **transformers:** 5.27.0

## 1. Damage from sharing K/V as-is (no training)

KL is measured against the normal model on the same text (nats per token, lower is better). Under ~0.01 is usually not noticeable. `KV size` is the cache size relative to the normal BF16 cache.

| config | KV size | KL | KL first 1/4 | KL last 1/4 | top-1 agree | PPL normal | PPL shared |
|---|---|---|---|---|---|---|---|
| none | 100.0% | 0.00000 | 0.00000 | 0.00000 | 100.00% | 1.941 | 1.941 |
| none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 | 30.1% | 0.00409 | 0.00119 | 0.00558 | 98.45% | 1.941 | 1.939 |
| none+q4_0:mxfp4:q4_0:q4_0:q4_0:q4_0:mxfp4:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:q4_0:nvfp4:nvfp4:q4_0:mxfp4:mxfp4 | 27.7% | 0.00606 | 0.00170 | 0.00804 | 97.99% | 1.941 | 1.944 |
| none+nvfp4/fp8 | 39.1% | 0.00445 | 0.00116 | 0.00515 | 98.40% | 1.941 | 1.942 |
| none+nvfp4/nvfp4 | 28.1% | 0.00703 | 0.00217 | 0.00903 | 98.03% | 1.941 | 1.948 |

## 2. Observations

- Lowest damage: none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 (KL 0.00409, cache 30.1% of normal).
- Highest damage: none+nvfp4/nvfp4 (KL 0.00703).
- KL grows with position (last quarter > 1.5x first quarter) for: none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0, none+q4_0:mxfp4:q4_0:q4_0:q4_0:q4_0:mxfp4:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:q4_0:nvfp4:nvfp4:q4_0:mxfp4:mxfp4, none+nvfp4/fp8, none+nvfp4/nvfp4.
- Plans under 0.01 KL with no training: none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 (30% cache), none+q4_0:mxfp4:q4_0:q4_0:q4_0:q4_0:mxfp4:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:q4_0:nvfp4:nvfp4:q4_0:mxfp4:mxfp4 (28% cache), none+nvfp4/fp8 (39% cache), none+nvfp4/nvfp4 (28% cache)
- Adjacent layers, held-out R^2 of a fitted linear map (K / V): 0->1: 0.41 / 0.40; 1->2: 0.50 / 0.34; 2->3: 0.60 / 0.52; 3->4: 0.69 / 0.29; 4->5: 0.64 / 0.33; 5->6: 0.55 / 0.20; 6->7: 0.73 / 0.38; 7->8: 0.68 / 0.03; 8->9: 0.37 / 0.08.

## 3. Could a trained map recover it?

For each pair of attention layers (source -> target) a linear map was fitted on the first half of the tokens and scored on the second half. `lin` = R^2 of the fitted map, `as-is` = R^2 when the source is simply copied. K is the value before RoPE (after k_norm); V is the raw v_proj output. The K numbers are an approximation, because in the real cache K is stored after RoPE. Near 1 means the target is predictable from the source; near 0 means it is not; negative as-is means copying is worse than predicting the mean.

| source -> target | K lin | K as-is | V lin | V as-is |
|---|---|---|---|---|
| 0 -> 1 | 0.406 | -1.602 | 0.395 | -2.156 |
| 0 -> 2 | 0.209 | -1.525 | 0.095 | -2.825 |
| 0 -> 3 | 0.165 | -1.331 | 0.087 | -2.696 |
| 0 -> 4 | 0.089 | -1.512 | -0.040 | -3.736 |
| 0 -> 5 | 0.101 | -1.345 | 0.056 | -1.231 |
| 0 -> 6 | 0.272 | -1.175 | 0.277 | -1.512 |
| 0 -> 7 | 0.140 | -1.322 | 0.112 | -1.061 |
| 0 -> 8 | 0.166 | -1.284 | -0.074 | -0.781 |
| 0 -> 9 | 0.188 | -1.084 | 0.020 | -1.231 |
| 1 -> 2 | 0.496 | -1.669 | 0.344 | -2.559 |
| 1 -> 3 | 0.390 | -1.441 | 0.262 | -2.716 |
| 1 -> 4 | 0.314 | -1.623 | 0.138 | -3.436 |
| 1 -> 5 | 0.273 | -1.490 | 0.181 | -1.126 |
| 1 -> 6 | 0.406 | -1.217 | 0.268 | -1.367 |
| 1 -> 7 | 0.298 | -1.315 | 0.165 | -1.031 |
| 1 -> 8 | 0.283 | -1.355 | -0.111 | -0.715 |
| 1 -> 9 | 0.236 | -1.239 | -0.033 | -1.166 |
| 2 -> 3 | 0.596 | -1.466 | 0.522 | -2.966 |
| 2 -> 4 | 0.539 | -1.648 | 0.270 | -3.872 |
| 2 -> 5 | 0.439 | -1.502 | 0.311 | -1.178 |
| 2 -> 6 | 0.407 | -1.238 | 0.127 | -1.558 |
| 2 -> 7 | 0.401 | -1.371 | 0.098 | -1.163 |
| 2 -> 8 | 0.324 | -1.463 | -0.185 | -0.819 |
| 2 -> 9 | 0.179 | -1.295 | -0.117 | -1.260 |
| 3 -> 4 | 0.690 | -1.909 | 0.294 | -4.720 |
| 3 -> 5 | 0.575 | -1.665 | 0.411 | -1.443 |
| 3 -> 6 | 0.513 | -1.472 | 0.120 | -1.947 |
| 3 -> 7 | 0.480 | -1.535 | 0.080 | -1.356 |
| 3 -> 8 | 0.389 | -1.704 | -0.234 | -1.049 |
| 3 -> 9 | 0.220 | -1.453 | -0.152 | -1.226 |
| 4 -> 5 | 0.637 | -1.650 | 0.331 | -1.043 |
| 4 -> 6 | 0.441 | -1.414 | 0.033 | -1.299 |
| 4 -> 7 | 0.494 | -1.573 | 0.096 | -0.912 |
| 4 -> 8 | 0.360 | -1.645 | -0.208 | -0.616 |
| 4 -> 9 | 0.154 | -1.499 | -0.165 | -1.148 |
| 5 -> 6 | 0.554 | -1.441 | 0.200 | -3.993 |
| 5 -> 7 | 0.573 | -1.664 | 0.152 | -2.740 |
| 5 -> 8 | 0.428 | -1.724 | -0.211 | -2.212 |
| 5 -> 9 | 0.190 | -1.525 | -0.123 | -2.237 |
| 6 -> 7 | 0.732 | -1.745 | 0.377 | -1.185 |
| 6 -> 8 | 0.659 | -1.768 | 0.294 | -0.874 |
| 6 -> 9 | 0.385 | -1.637 | 0.178 | -1.234 |
| 7 -> 8 | 0.679 | -1.834 | 0.034 | -1.206 |
| 7 -> 9 | 0.315 | -1.521 | 0.013 | -1.474 |
| 8 -> 9 | 0.370 | -1.511 | 0.084 | -1.471 |

## 4. Notes to fill in

- What I expected:
- What happened:
- Next experiment:
