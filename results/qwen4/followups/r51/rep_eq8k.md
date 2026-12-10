# Cross-layer KV sharing findings

- **model:** ~/Desktop/models/Qwen4-35B-A3B-FP8
- **window:** 8192 tokens x 1
- **dtype:** float32
- **attention layers:** 10 (model layers [3, 7, 11, 15, 19, 23, 27, 31, 35, 39])
- **torch:** 2.15.0+cu132
- **date:** 2026-12-09 15:16
- **transformers:** 5.27.0

## 1. Damage from sharing K/V as-is (no training)

KL is measured against the normal model on the same text (nats per token, lower is better). Under ~0.01 is usually not noticeable. `KV size` is the cache size relative to the normal BF16 cache.

| config | KV size | KL | KL first 1/4 | KL last 1/4 | top-1 agree | PPL normal | PPL shared |
|---|---|---|---|---|---|---|---|
| none | 100.0% | 0.00000 | 0.00000 | 0.00000 | 100.00% | 13.766 | 13.766 |
| none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 | 30.1% | 0.00753 | 0.01068 | 0.00709 | 95.85% | 13.766 | 13.791 |
| none+q4_0:mxfp4:q4_0:q4_0:q4_0:q4_0:mxfp4:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:q4_0:nvfp4:nvfp4:q4_0:mxfp4:mxfp4 | 27.7% | 0.01081 | 0.01565 | 0.00943 | 94.82% | 13.766 | 13.785 |
| none+nvfp4/fp8 | 39.1% | 0.00701 | 0.00940 | 0.00648 | 96.11% | 13.766 | 13.813 |
| none+nvfp4/nvfp4 | 28.1% | 0.01116 | 0.01490 | 0.01016 | 94.70% | 13.766 | 13.836 |

## 2. Observations

- Lowest damage: none+nvfp4/fp8 (KL 0.00701, cache 39.1% of normal).
- Highest damage: none+nvfp4/nvfp4 (KL 0.01116).
- Plans under 0.01 KL with no training: none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 (30% cache), none+nvfp4/fp8 (39% cache)
- Adjacent layers, held-out R^2 of a fitted linear map (K / V): 0->1: 0.45 / 0.42; 1->2: 0.46 / 0.34; 2->3: 0.54 / 0.45; 3->4: 0.63 / 0.25; 4->5: 0.60 / 0.35; 5->6: 0.50 / 0.23; 6->7: 0.72 / 0.42; 7->8: 0.67 / 0.07; 8->9: 0.48 / 0.19.

## 3. Could a trained map recover it?

For each pair of attention layers (source -> target) a linear map was fitted on the first half of the tokens and scored on the second half. `lin` = R^2 of the fitted map, `as-is` = R^2 when the source is simply copied. K is the value before RoPE (after k_norm); V is the raw v_proj output. The K numbers are an approximation, because in the real cache K is stored after RoPE. Near 1 means the target is predictable from the source; near 0 means it is not; negative as-is means copying is worse than predicting the mean.

| source -> target | K lin | K as-is | V lin | V as-is |
|---|---|---|---|---|
| 0 -> 1 | 0.453 | -1.700 | 0.418 | -2.053 |
| 0 -> 2 | 0.215 | -1.638 | 0.131 | -2.613 |
| 0 -> 3 | 0.143 | -1.287 | 0.070 | -2.451 |
| 0 -> 4 | 0.043 | -1.423 | -0.064 | -3.278 |
| 0 -> 5 | 0.054 | -1.185 | 0.065 | -1.049 |
| 0 -> 6 | 0.276 | -1.141 | 0.310 | -1.339 |
| 0 -> 7 | 0.152 | -1.191 | 0.175 | -0.980 |
| 0 -> 8 | 0.208 | -1.144 | 0.020 | -0.597 |
| 0 -> 9 | 0.266 | -1.121 | 0.147 | -1.209 |
| 1 -> 2 | 0.463 | -1.774 | 0.344 | -2.458 |
| 1 -> 3 | 0.319 | -1.342 | 0.207 | -2.502 |
| 1 -> 4 | 0.187 | -1.553 | 0.067 | -3.151 |
| 1 -> 5 | 0.162 | -1.316 | 0.152 | -1.001 |
| 1 -> 6 | 0.353 | -1.169 | 0.292 | -1.250 |
| 1 -> 7 | 0.247 | -1.202 | 0.213 | -0.951 |
| 1 -> 8 | 0.267 | -1.229 | -0.021 | -0.568 |
| 1 -> 9 | 0.286 | -1.266 | 0.070 | -1.176 |
| 2 -> 3 | 0.536 | -1.377 | 0.448 | -2.727 |
| 2 -> 4 | 0.429 | -1.525 | 0.207 | -3.472 |
| 2 -> 5 | 0.342 | -1.367 | 0.276 | -1.029 |
| 2 -> 6 | 0.352 | -1.172 | 0.160 | -1.445 |
| 2 -> 7 | 0.350 | -1.181 | 0.135 | -1.111 |
| 2 -> 8 | 0.291 | -1.271 | -0.117 | -0.653 |
| 2 -> 9 | 0.209 | -1.340 | -0.052 | -1.267 |
| 3 -> 4 | 0.635 | -1.825 | 0.251 | -4.116 |
| 3 -> 5 | 0.512 | -1.539 | 0.383 | -1.242 |
| 3 -> 6 | 0.451 | -1.386 | 0.145 | -1.725 |
| 3 -> 7 | 0.437 | -1.397 | 0.121 | -1.225 |
| 3 -> 8 | 0.353 | -1.493 | -0.157 | -0.797 |
| 3 -> 9 | 0.253 | -1.444 | -0.085 | -1.228 |
| 4 -> 5 | 0.598 | -1.500 | 0.351 | -0.928 |
| 4 -> 6 | 0.367 | -1.327 | 0.070 | -1.221 |
| 4 -> 7 | 0.437 | -1.421 | 0.128 | -0.891 |
| 4 -> 8 | 0.311 | -1.500 | -0.128 | -0.511 |
| 4 -> 9 | 0.165 | -1.515 | -0.109 | -1.146 |
| 5 -> 6 | 0.498 | -1.421 | 0.228 | -3.809 |
| 5 -> 7 | 0.540 | -1.557 | 0.178 | -2.594 |
| 5 -> 8 | 0.396 | -1.552 | -0.144 | -1.800 |
| 5 -> 9 | 0.235 | -1.606 | -0.057 | -2.325 |
| 6 -> 7 | 0.722 | -1.588 | 0.422 | -1.106 |
| 6 -> 8 | 0.654 | -1.577 | 0.335 | -0.704 |
| 6 -> 9 | 0.494 | -1.696 | 0.292 | -1.235 |
| 7 -> 8 | 0.675 | -1.635 | 0.073 | -1.030 |
| 7 -> 9 | 0.424 | -1.605 | 0.100 | -1.567 |
| 8 -> 9 | 0.484 | -1.537 | 0.193 | -1.656 |

## 4. Notes to fill in

- What I expected:
- What happened:
- Next experiment:
