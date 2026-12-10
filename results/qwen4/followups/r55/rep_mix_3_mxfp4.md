# Cross-layer KV sharing findings

- **model:** ~/Desktop/models/Qwen4-35B-A3B-FP8
- **window:** 8192 tokens x 1
- **dtype:** float32
- **attention layers:** 10 (model layers [3, 7, 11, 15, 19, 23, 27, 31, 35, 39])
- **torch:** 2.15.0+cu132
- **date:** 2026-12-09 16:48
- **transformers:** 5.27.0

## 1. Damage from sharing K/V as-is (no training)

KL is measured against the normal model on the same text (nats per token, lower is better). Under ~0.01 is usually not noticeable. `KV size` is the cache size relative to the normal BF16 cache.

| config | KV size | KL | KL first 1/4 | KL last 1/4 | top-1 agree | PPL normal | PPL shared |
|---|---|---|---|---|---|---|---|
| none | 100.0% | 0.00001 | 0.00000 | 0.00001 | 100.00% | 1.282 | 1.282 |
| none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 | 30.1% | 0.00168 | 0.00176 | 0.00060 | 99.48% | 1.282 | 1.284 |
| none+q4_0:mxfp4:q4_0:q4_0:q4_0:q4_0:mxfp4:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:q4_0:nvfp4:nvfp4:q4_0:mxfp4:mxfp4 | 27.7% | 0.00227 | 0.00267 | 0.00081 | 99.45% | 1.282 | 1.286 |

## 2. Observations

- Lowest damage: none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 (KL 0.00168, cache 30.1% of normal).
- Highest damage: none+q4_0:mxfp4:q4_0:q4_0:q4_0:q4_0:mxfp4:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:q4_0:nvfp4:nvfp4:q4_0:mxfp4:mxfp4 (KL 0.00227).
- Plans under 0.01 KL with no training: none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 (30% cache), none+q4_0:mxfp4:q4_0:q4_0:q4_0:q4_0:mxfp4:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:q4_0:nvfp4:nvfp4:q4_0:mxfp4:mxfp4 (28% cache)
- Adjacent layers, held-out R^2 of a fitted linear map (K / V): 0->1: 0.32 / 0.31; 1->2: 0.37 / 0.25; 2->3: 0.49 / 0.40; 3->4: 0.62 / 0.27; 4->5: 0.64 / 0.41; 5->6: 0.59 / 0.27; 6->7: 0.79 / 0.45; 7->8: 0.77 / 0.15; 8->9: 0.50 / 0.16.

## 3. Could a trained map recover it?

For each pair of attention layers (source -> target) a linear map was fitted on the first half of the tokens and scored on the second half. `lin` = R^2 of the fitted map, `as-is` = R^2 when the source is simply copied. K is the value before RoPE (after k_norm); V is the raw v_proj output. The K numbers are an approximation, because in the real cache K is stored after RoPE. Near 1 means the target is predictable from the source; near 0 means it is not; negative as-is means copying is worse than predicting the mean.

| source -> target | K lin | K as-is | V lin | V as-is |
|---|---|---|---|---|
| 0 -> 1 | 0.316 | -1.955 | 0.313 | -2.366 |
| 0 -> 2 | 0.029 | -1.711 | -0.061 | -2.855 |
| 0 -> 3 | -0.060 | -1.336 | -0.105 | -2.825 |
| 0 -> 4 | -0.187 | -1.308 | -0.188 | -4.114 |
| 0 -> 5 | -0.148 | -1.204 | -0.103 | -1.102 |
| 0 -> 6 | 0.032 | -1.191 | 0.127 | -1.632 |
| 0 -> 7 | -0.078 | -1.244 | 0.051 | -1.123 |
| 0 -> 8 | -0.029 | -1.299 | -0.035 | -0.876 |
| 0 -> 9 | 0.159 | -1.168 | 0.076 | -1.390 |
| 1 -> 2 | 0.368 | -1.766 | 0.245 | -2.343 |
| 1 -> 3 | 0.191 | -1.428 | 0.092 | -2.481 |
| 1 -> 4 | 0.071 | -1.382 | -0.035 | -3.522 |
| 1 -> 5 | 0.062 | -1.296 | 0.034 | -0.979 |
| 1 -> 6 | 0.210 | -1.235 | 0.167 | -1.326 |
| 1 -> 7 | 0.130 | -1.265 | 0.125 | -0.974 |
| 1 -> 8 | 0.146 | -1.395 | -0.041 | -0.710 |
| 1 -> 9 | 0.241 | -1.294 | 0.012 | -1.230 |
| 2 -> 3 | 0.488 | -1.453 | 0.398 | -2.998 |
| 2 -> 4 | 0.349 | -1.452 | 0.154 | -4.065 |
| 2 -> 5 | 0.269 | -1.357 | 0.178 | -1.062 |
| 2 -> 6 | 0.298 | -1.216 | 0.098 | -1.633 |
| 2 -> 7 | 0.283 | -1.259 | 0.091 | -1.135 |
| 2 -> 8 | 0.237 | -1.477 | -0.136 | -0.892 |
| 2 -> 9 | 0.193 | -1.321 | -0.105 | -1.388 |
| 3 -> 4 | 0.616 | -1.623 | 0.270 | -4.930 |
| 3 -> 5 | 0.507 | -1.523 | 0.338 | -1.224 |
| 3 -> 6 | 0.465 | -1.386 | 0.134 | -1.979 |
| 3 -> 7 | 0.443 | -1.435 | 0.109 | -1.347 |
| 3 -> 8 | 0.376 | -1.606 | -0.188 | -1.142 |
| 3 -> 9 | 0.278 | -1.440 | -0.146 | -1.328 |
| 4 -> 5 | 0.636 | -1.475 | 0.411 | -0.945 |
| 4 -> 6 | 0.441 | -1.407 | 0.134 | -1.450 |
| 4 -> 7 | 0.498 | -1.497 | 0.148 | -1.009 |
| 4 -> 8 | 0.388 | -1.606 | -0.106 | -0.772 |
| 4 -> 9 | 0.179 | -1.532 | -0.111 | -1.270 |
| 5 -> 6 | 0.593 | -1.444 | 0.272 | -5.098 |
| 5 -> 7 | 0.614 | -1.552 | 0.224 | -3.241 |
| 5 -> 8 | 0.504 | -1.757 | -0.140 | -3.041 |
| 5 -> 9 | 0.282 | -1.571 | -0.091 | -2.873 |
| 6 -> 7 | 0.793 | -1.637 | 0.455 | -1.275 |
| 6 -> 8 | 0.761 | -1.762 | 0.331 | -1.020 |
| 6 -> 9 | 0.551 | -1.668 | 0.263 | -1.395 |
| 7 -> 8 | 0.768 | -1.799 | 0.153 | -1.543 |
| 7 -> 9 | 0.455 | -1.544 | 0.101 | -1.723 |
| 8 -> 9 | 0.498 | -1.547 | 0.165 | -1.587 |

## 4. Notes to fill in

- What I expected:
- What happened:
- Next experiment:
