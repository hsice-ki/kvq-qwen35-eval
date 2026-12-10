# Cross-layer KV sharing findings

- **model:** ~/Desktop/models/Qwen4-35B-A3B-FP8
- **window:** 16384 tokens x 1
- **dtype:** bfloat16
- **attention layers:** 10 (model layers [3, 7, 11, 15, 19, 23, 27, 31, 35, 39])
- **torch:** 2.15.0+cu132
- **date:** 2026-12-09 11:43
- **transformers:** 5.27.0

## 1. Damage from sharing K/V as-is (no training)

KL is measured against the normal model on the same text (nats per token, lower is better). Under ~0.01 is usually not noticeable. `KV size` is the cache size relative to the normal BF16 cache.

| config | KV size | KL | KL first 1/4 | KL last 1/4 | top-1 agree | PPL normal | PPL shared |
|---|---|---|---|---|---|---|---|
| none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 | 30.1% | 0.00909 | 0.01144 | 0.00764 | 95.21% | 12.580 | 12.601 |
| none+q4_0:mxfp4:q4_0:q4_0:q4_0:q4_0:mxfp4:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:q4_0:nvfp4:nvfp4:q4_0:mxfp4:mxfp4 | 27.7% | 0.01156 | 0.01441 | 0.00989 | 94.49% | 12.580 | 12.596 |
| none+nvfp4/fp8 | 39.1% | 0.00888 | 0.01048 | 0.00766 | 95.14% | 12.580 | 12.579 |
| none+nvfp4/nvfp4 | 28.1% | 0.01275 | 0.01582 | 0.01057 | 94.34% | 12.580 | 12.599 |

## 2. Observations

- Lowest damage: none+nvfp4/fp8 (KL 0.00888, cache 39.1% of normal).
- Highest damage: none+nvfp4/nvfp4 (KL 0.01275).
- Plans under 0.01 KL with no training: none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 (30% cache), none+nvfp4/fp8 (39% cache)
- Adjacent layers, held-out R^2 of a fitted linear map (K / V): 0->1: 0.51 / 0.49; 1->2: 0.54 / 0.44; 2->3: 0.62 / 0.53; 3->4: 0.70 / 0.35; 4->5: 0.66 / 0.43; 5->6: 0.58 / 0.32; 6->7: 0.76 / 0.48; 7->8: 0.71 / 0.17; 8->9: 0.53 / 0.27.

## 3. Could a trained map recover it?

For each pair of attention layers (source -> target) a linear map was fitted on the first half of the tokens and scored on the second half. `lin` = R^2 of the fitted map, `as-is` = R^2 when the source is simply copied. K is the value before RoPE (after k_norm); V is the raw v_proj output. The K numbers are an approximation, because in the real cache K is stored after RoPE. Near 1 means the target is predictable from the source; near 0 means it is not; negative as-is means copying is worse than predicting the mean.

| source -> target | K lin | K as-is | V lin | V as-is |
|---|---|---|---|---|
| 0 -> 1 | 0.508 | -1.710 | 0.485 | -2.041 |
| 0 -> 2 | 0.312 | -1.641 | 0.253 | -2.574 |
| 0 -> 3 | 0.255 | -1.261 | 0.182 | -2.430 |
| 0 -> 4 | 0.176 | -1.399 | 0.054 | -3.330 |
| 0 -> 5 | 0.181 | -1.183 | 0.176 | -1.053 |
| 0 -> 6 | 0.365 | -1.179 | 0.385 | -1.369 |
| 0 -> 7 | 0.261 | -1.206 | 0.265 | -0.978 |
| 0 -> 8 | 0.294 | -1.184 | 0.107 | -0.603 |
| 0 -> 9 | 0.336 | -1.141 | 0.222 | -1.187 |
| 1 -> 2 | 0.544 | -1.758 | 0.444 | -2.431 |
| 1 -> 3 | 0.431 | -1.323 | 0.312 | -2.476 |
| 1 -> 4 | 0.340 | -1.528 | 0.183 | -3.149 |
| 1 -> 5 | 0.312 | -1.311 | 0.265 | -0.993 |
| 1 -> 6 | 0.455 | -1.181 | 0.374 | -1.268 |
| 1 -> 7 | 0.372 | -1.205 | 0.313 | -0.949 |
| 1 -> 8 | 0.370 | -1.269 | 0.084 | -0.566 |
| 1 -> 9 | 0.370 | -1.290 | 0.161 | -1.161 |
| 2 -> 3 | 0.617 | -1.351 | 0.528 | -2.723 |
| 2 -> 4 | 0.539 | -1.514 | 0.308 | -3.513 |
| 2 -> 5 | 0.458 | -1.347 | 0.375 | -1.033 |
| 2 -> 6 | 0.451 | -1.191 | 0.256 | -1.473 |
| 2 -> 7 | 0.454 | -1.204 | 0.243 | -1.115 |
| 2 -> 8 | 0.389 | -1.312 | 0.000 | -0.654 |
| 2 -> 9 | 0.307 | -1.355 | 0.060 | -1.258 |
| 3 -> 4 | 0.701 | -1.790 | 0.355 | -4.159 |
| 3 -> 5 | 0.592 | -1.523 | 0.477 | -1.254 |
| 3 -> 6 | 0.540 | -1.435 | 0.255 | -1.755 |
| 3 -> 7 | 0.529 | -1.406 | 0.242 | -1.230 |
| 3 -> 8 | 0.450 | -1.530 | -0.023 | -0.798 |
| 3 -> 9 | 0.355 | -1.459 | 0.047 | -1.214 |
| 4 -> 5 | 0.665 | -1.496 | 0.435 | -0.923 |
| 4 -> 6 | 0.463 | -1.357 | 0.179 | -1.240 |
| 4 -> 7 | 0.526 | -1.413 | 0.235 | -0.874 |
| 4 -> 8 | 0.408 | -1.514 | -0.006 | -0.509 |
| 4 -> 9 | 0.278 | -1.543 | 0.014 | -1.131 |
| 5 -> 6 | 0.576 | -1.445 | 0.317 | -3.857 |
| 5 -> 7 | 0.611 | -1.534 | 0.281 | -2.590 |
| 5 -> 8 | 0.482 | -1.567 | -0.020 | -1.803 |
| 5 -> 9 | 0.335 | -1.620 | 0.060 | -2.308 |
| 6 -> 7 | 0.760 | -1.600 | 0.482 | -1.102 |
| 6 -> 8 | 0.698 | -1.591 | 0.402 | -0.705 |
| 6 -> 9 | 0.549 | -1.729 | 0.357 | -1.221 |
| 7 -> 8 | 0.713 | -1.693 | 0.166 | -1.025 |
| 7 -> 9 | 0.486 | -1.607 | 0.188 | -1.537 |
| 8 -> 9 | 0.530 | -1.563 | 0.270 | -1.640 |

## 4. Notes to fill in

- What I expected:
- What happened:
- Next experiment:
