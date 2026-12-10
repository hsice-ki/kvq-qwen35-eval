# Cross-layer KV sharing findings

- **model:** ~/Desktop/models/Qwen4-35B-A3B-FP8
- **window:** 4096 tokens x 1
- **dtype:** float32
- **attention layers:** 10 (model layers [3, 7, 11, 15, 19, 23, 27, 31, 35, 39])
- **torch:** 2.15.0+cu132
- **date:** 2026-12-09 11:15
- **transformers:** 5.27.0

## 1. Damage from sharing K/V as-is (no training)

KL is measured against the normal model on the same text (nats per token, lower is better). Under ~0.01 is usually not noticeable. `KV size` is the cache size relative to the normal BF16 cache.

| config | KV size | KL | KL first 1/4 | KL last 1/4 | top-1 agree | PPL normal | PPL shared |
|---|---|---|---|---|---|---|---|
| none+s4fp8:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0/s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4nvfp4:s4nvfp4:s4q4_0:s4nvfp4:s4q4_0 | 33.5% | 0.00579 | 0.00475 | 0.00634 | 97.56% | 3.367 | 3.366 |
| none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4fp8:s4nvfp4:s4q4_0:s4q4_0:s4mxfp4:s4q4_0 | 30.1% | 0.00747 | 0.00612 | 0.00759 | 97.34% | 3.367 | 3.386 |
| none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4nvfp4:s4nvfp4:s4q4_0:s4mxfp4:s4mxfp4 | 27.7% | 0.01073 | 0.00882 | 0.01114 | 96.65% | 3.367 | 3.383 |
| none+s4nvfp4/s4fp8 | 39.1% | 0.00741 | 0.00698 | 0.00797 | 97.63% | 3.367 | 3.384 |
| none+s4nvfp4/s4nvfp4 | 28.1% | 0.01212 | 0.01231 | 0.01171 | 96.75% | 3.367 | 3.405 |
| none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 | 30.1% | 0.00791 | 0.00738 | 0.00819 | 97.24% | 3.367 | 3.386 |

## 2. Observations

- Lowest damage: none+s4fp8:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0/s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4nvfp4:s4nvfp4:s4q4_0:s4nvfp4:s4q4_0 (KL 0.00579, cache 33.5% of normal).
- Highest damage: none+s4nvfp4/s4nvfp4 (KL 0.01212).
- Plans under 0.01 KL with no training: none+s4fp8:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0/s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4nvfp4:s4nvfp4:s4q4_0:s4nvfp4:s4q4_0 (34% cache), none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4fp8:s4nvfp4:s4q4_0:s4q4_0:s4mxfp4:s4q4_0 (30% cache), none+s4nvfp4/s4fp8 (39% cache), none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 (30% cache)
- Adjacent layers, held-out R^2 of a fitted linear map (K / V): 0->1: 0.33 / 0.31; 1->2: 0.38 / 0.19; 2->3: 0.48 / 0.37; 3->4: 0.58 / 0.09; 4->5: 0.54 / 0.25; 5->6: 0.40 / 0.05; 6->7: 0.66 / 0.29; 7->8: 0.60 / -0.15; 8->9: 0.29 / -0.06.

## 3. Could a trained map recover it?

For each pair of attention layers (source -> target) a linear map was fitted on the first half of the tokens and scored on the second half. `lin` = R^2 of the fitted map, `as-is` = R^2 when the source is simply copied. K is the value before RoPE (after k_norm); V is the raw v_proj output. The K numbers are an approximation, because in the real cache K is stored after RoPE. Near 1 means the target is predictable from the source; near 0 means it is not; negative as-is means copying is worse than predicting the mean.

| source -> target | K lin | K as-is | V lin | V as-is |
|---|---|---|---|---|
| 0 -> 1 | 0.333 | -1.703 | 0.305 | -2.093 |
| 0 -> 2 | 0.078 | -1.624 | -0.090 | -2.654 |
| 0 -> 3 | 0.013 | -1.248 | -0.078 | -2.518 |
| 0 -> 4 | -0.084 | -1.427 | -0.262 | -3.296 |
| 0 -> 5 | -0.081 | -1.164 | -0.086 | -1.088 |
| 0 -> 6 | 0.158 | -1.105 | 0.189 | -1.410 |
| 0 -> 7 | 0.017 | -1.169 | 0.005 | -1.015 |
| 0 -> 8 | 0.060 | -1.126 | -0.224 | -0.699 |
| 0 -> 9 | 0.051 | -1.046 | -0.107 | -1.202 |
| 1 -> 2 | 0.383 | -1.744 | 0.191 | -2.501 |
| 1 -> 3 | 0.241 | -1.306 | 0.084 | -2.575 |
| 1 -> 4 | 0.132 | -1.576 | -0.105 | -3.133 |
| 1 -> 5 | 0.078 | -1.311 | 0.016 | -1.045 |
| 1 -> 6 | 0.282 | -1.136 | 0.137 | -1.296 |
| 1 -> 7 | 0.169 | -1.206 | 0.041 | -0.982 |
| 1 -> 8 | 0.152 | -1.200 | -0.315 | -0.668 |
| 1 -> 9 | 0.085 | -1.211 | -0.222 | -1.153 |
| 2 -> 3 | 0.476 | -1.357 | 0.373 | -2.816 |
| 2 -> 4 | 0.386 | -1.526 | 0.063 | -3.561 |
| 2 -> 5 | 0.266 | -1.332 | 0.154 | -1.068 |
| 2 -> 6 | 0.257 | -1.141 | -0.041 | -1.524 |
| 2 -> 7 | 0.259 | -1.189 | -0.059 | -1.143 |
| 2 -> 8 | 0.159 | -1.241 | -0.456 | -0.779 |
| 2 -> 9 | -0.007 | -1.246 | -0.351 | -1.252 |
| 3 -> 4 | 0.578 | -1.846 | 0.087 | -4.154 |
| 3 -> 5 | 0.436 | -1.511 | 0.278 | -1.293 |
| 3 -> 6 | 0.350 | -1.356 | -0.088 | -1.792 |
| 3 -> 7 | 0.324 | -1.394 | -0.107 | -1.270 |
| 3 -> 8 | 0.198 | -1.469 | -0.545 | -0.938 |
| 3 -> 9 | -0.001 | -1.380 | -0.424 | -1.219 |
| 4 -> 5 | 0.536 | -1.441 | 0.253 | -0.951 |
| 4 -> 6 | 0.261 | -1.291 | -0.116 | -1.279 |
| 4 -> 7 | 0.343 | -1.419 | -0.046 | -0.900 |
| 4 -> 8 | 0.160 | -1.441 | -0.422 | -0.598 |
| 4 -> 9 | -0.068 | -1.413 | -0.375 | -1.138 |
| 5 -> 6 | 0.396 | -1.409 | 0.050 | -3.895 |
| 5 -> 7 | 0.440 | -1.531 | -0.015 | -2.637 |
| 5 -> 8 | 0.245 | -1.522 | -0.477 | -2.080 |
| 5 -> 9 | -0.030 | -1.521 | -0.365 | -2.300 |
| 6 -> 7 | 0.662 | -1.569 | 0.294 | -1.118 |
| 6 -> 8 | 0.572 | -1.563 | 0.180 | -0.803 |
| 6 -> 9 | 0.275 | -1.579 | 0.052 | -1.221 |
| 7 -> 8 | 0.599 | -1.656 | -0.154 | -1.165 |
| 7 -> 9 | 0.199 | -1.499 | -0.156 | -1.491 |
| 8 -> 9 | 0.292 | -1.468 | -0.056 | -1.523 |

## 4. Notes to fill in

- What I expected:
- What happened:
- Next experiment:
