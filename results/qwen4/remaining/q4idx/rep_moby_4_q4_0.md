# Cross-layer KV sharing findings

- **model:** ~/Desktop/models/Qwen4-35B-A3B-FP8
- **window:** 8192 tokens x 1
- **dtype:** float32
- **attention layers:** 10 (model layers [3, 7, 11, 15, 19, 23, 27, 31, 35, 39])
- **torch:** 2.15.0+cu132
- **date:** 2026-12-09 12:56
- **transformers:** 5.27.0

## 1. Damage from sharing K/V as-is (no training)

KL is measured against the normal model on the same text (nats per token, lower is better). Under ~0.01 is usually not noticeable. `KV size` is the cache size relative to the normal BF16 cache.

| config | KV size | KL | KL first 1/4 | KL last 1/4 | top-1 agree | PPL normal | PPL shared |
|---|---|---|---|---|---|---|---|
| none | 100.0% | 0.00010 | 0.00000 | 0.00018 | 99.52% | 13.776 | 13.776 |
| none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 | 30.1% | 0.00774 | 0.01041 | 0.00731 | 95.74% | 13.776 | 13.819 |
| none+q4_0:mxfp4:q4_0:q4_0:q4_0:q4_0:mxfp4:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:q4_0:nvfp4:nvfp4:q4_0:mxfp4:mxfp4 | 27.7% | 0.01079 | 0.01521 | 0.00978 | 94.68% | 13.776 | 13.807 |
| none+nvfp4/fp8 | 39.1% | 0.00708 | 0.00916 | 0.00667 | 95.74% | 13.776 | 13.807 |
| none+nvfp4/nvfp4 | 28.1% | 0.01109 | 0.01487 | 0.01013 | 94.60% | 13.776 | 13.818 |

## 2. Observations

- Lowest damage: none+nvfp4/fp8 (KL 0.00708, cache 39.1% of normal).
- Highest damage: none+nvfp4/nvfp4 (KL 0.01109).
- Plans under 0.01 KL with no training: none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 (30% cache), none+nvfp4/fp8 (39% cache)
- Adjacent layers, held-out R^2 of a fitted linear map (K / V): 0->1: 0.45 / 0.42; 1->2: 0.46 / 0.34; 2->3: 0.54 / 0.45; 3->4: 0.64 / 0.25; 4->5: 0.60 / 0.35; 5->6: 0.50 / 0.23; 6->7: 0.72 / 0.42; 7->8: 0.67 / 0.07; 8->9: 0.48 / 0.19.

## 3. Could a trained map recover it?

For each pair of attention layers (source -> target) a linear map was fitted on the first half of the tokens and scored on the second half. `lin` = R^2 of the fitted map, `as-is` = R^2 when the source is simply copied. K is the value before RoPE (after k_norm); V is the raw v_proj output. The K numbers are an approximation, because in the real cache K is stored after RoPE. Near 1 means the target is predictable from the source; near 0 means it is not; negative as-is means copying is worse than predicting the mean.

| source -> target | K lin | K as-is | V lin | V as-is |
|---|---|---|---|---|
| 0 -> 1 | 0.453 | -1.700 | 0.418 | -2.053 |
| 0 -> 2 | 0.215 | -1.638 | 0.131 | -2.613 |
| 0 -> 3 | 0.143 | -1.287 | 0.070 | -2.451 |
| 0 -> 4 | 0.043 | -1.424 | -0.065 | -3.278 |
| 0 -> 5 | 0.054 | -1.185 | 0.064 | -1.048 |
| 0 -> 6 | 0.276 | -1.142 | 0.309 | -1.340 |
| 0 -> 7 | 0.152 | -1.191 | 0.175 | -0.979 |
| 0 -> 8 | 0.208 | -1.144 | 0.020 | -0.598 |
| 0 -> 9 | 0.267 | -1.121 | 0.147 | -1.208 |
| 1 -> 2 | 0.463 | -1.774 | 0.344 | -2.458 |
| 1 -> 3 | 0.319 | -1.342 | 0.207 | -2.502 |
| 1 -> 4 | 0.187 | -1.554 | 0.067 | -3.151 |
| 1 -> 5 | 0.162 | -1.316 | 0.151 | -1.001 |
| 1 -> 6 | 0.353 | -1.169 | 0.291 | -1.250 |
| 1 -> 7 | 0.247 | -1.203 | 0.213 | -0.950 |
| 1 -> 8 | 0.268 | -1.228 | -0.021 | -0.568 |
| 1 -> 9 | 0.286 | -1.266 | 0.069 | -1.175 |
| 2 -> 3 | 0.536 | -1.377 | 0.448 | -2.727 |
| 2 -> 4 | 0.429 | -1.526 | 0.207 | -3.473 |
| 2 -> 5 | 0.343 | -1.367 | 0.276 | -1.029 |
| 2 -> 6 | 0.352 | -1.173 | 0.160 | -1.445 |
| 2 -> 7 | 0.350 | -1.182 | 0.136 | -1.110 |
| 2 -> 8 | 0.291 | -1.271 | -0.116 | -0.653 |
| 2 -> 9 | 0.209 | -1.340 | -0.052 | -1.266 |
| 3 -> 4 | 0.635 | -1.826 | 0.251 | -4.117 |
| 3 -> 5 | 0.512 | -1.539 | 0.383 | -1.241 |
| 3 -> 6 | 0.451 | -1.386 | 0.145 | -1.725 |
| 3 -> 7 | 0.437 | -1.398 | 0.121 | -1.225 |
| 3 -> 8 | 0.354 | -1.493 | -0.157 | -0.797 |
| 3 -> 9 | 0.254 | -1.443 | -0.084 | -1.227 |
| 4 -> 5 | 0.599 | -1.500 | 0.351 | -0.928 |
| 4 -> 6 | 0.367 | -1.327 | 0.069 | -1.221 |
| 4 -> 7 | 0.437 | -1.422 | 0.128 | -0.891 |
| 4 -> 8 | 0.310 | -1.500 | -0.128 | -0.511 |
| 4 -> 9 | 0.166 | -1.515 | -0.108 | -1.146 |
| 5 -> 6 | 0.498 | -1.421 | 0.228 | -3.811 |
| 5 -> 7 | 0.540 | -1.557 | 0.179 | -2.594 |
| 5 -> 8 | 0.396 | -1.551 | -0.144 | -1.800 |
| 5 -> 9 | 0.236 | -1.605 | -0.056 | -2.325 |
| 6 -> 7 | 0.722 | -1.589 | 0.423 | -1.106 |
| 6 -> 8 | 0.654 | -1.576 | 0.335 | -0.704 |
| 6 -> 9 | 0.494 | -1.696 | 0.292 | -1.234 |
| 7 -> 8 | 0.674 | -1.635 | 0.073 | -1.030 |
| 7 -> 9 | 0.424 | -1.605 | 0.100 | -1.566 |
| 8 -> 9 | 0.484 | -1.537 | 0.193 | -1.655 |

## 4. Notes to fill in

- What I expected:
- What happened:
- Next experiment:
