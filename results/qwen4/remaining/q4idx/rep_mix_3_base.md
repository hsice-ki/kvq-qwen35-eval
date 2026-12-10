# Cross-layer KV sharing findings

- **model:** ~/Desktop/models/Qwen4-35B-A3B-FP8
- **window:** 8192 tokens x 1
- **dtype:** float32
- **attention layers:** 10 (model layers [3, 7, 11, 15, 19, 23, 27, 31, 35, 39])
- **torch:** 2.15.0+cu132
- **date:** 2026-12-09 13:22
- **transformers:** 5.27.0

## 1. Damage from sharing K/V as-is (no training)

KL is measured against the normal model on the same text (nats per token, lower is better). Under ~0.01 is usually not noticeable. `KV size` is the cache size relative to the normal BF16 cache.

| config | KV size | KL | KL first 1/4 | KL last 1/4 | top-1 agree | PPL normal | PPL shared |
|---|---|---|---|---|---|---|---|
| none | 100.0% | 0.00000 | 0.00000 | 0.00000 | 100.00% | 1.283 | 1.283 |
| none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 | 30.1% | 0.00159 | 0.00172 | 0.00063 | 99.56% | 1.283 | 1.284 |
| none+q4_0:mxfp4:q4_0:q4_0:q4_0:q4_0:mxfp4:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:q4_0:nvfp4:nvfp4:q4_0:mxfp4:mxfp4 | 27.7% | 0.00224 | 0.00268 | 0.00088 | 99.34% | 1.283 | 1.287 |
| none+nvfp4/fp8 | 39.1% | 0.00149 | 0.00223 | 0.00049 | 99.40% | 1.283 | 1.282 |
| none+nvfp4/nvfp4 | 28.1% | 0.00209 | 0.00221 | 0.00060 | 99.39% | 1.283 | 1.283 |

## 2. Observations

- Lowest damage: none+nvfp4/fp8 (KL 0.00149, cache 39.1% of normal).
- Highest damage: none+q4_0:mxfp4:q4_0:q4_0:q4_0:q4_0:mxfp4:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:q4_0:nvfp4:nvfp4:q4_0:mxfp4:mxfp4 (KL 0.00224).
- Plans under 0.01 KL with no training: none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 (30% cache), none+q4_0:mxfp4:q4_0:q4_0:q4_0:q4_0:mxfp4:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:q4_0:nvfp4:nvfp4:q4_0:mxfp4:mxfp4 (28% cache), none+nvfp4/fp8 (39% cache), none+nvfp4/nvfp4 (28% cache)
- Adjacent layers, held-out R^2 of a fitted linear map (K / V): 0->1: 0.32 / 0.31; 1->2: 0.37 / 0.25; 2->3: 0.49 / 0.40; 3->4: 0.62 / 0.27; 4->5: 0.64 / 0.41; 5->6: 0.59 / 0.27; 6->7: 0.79 / 0.45; 7->8: 0.77 / 0.15; 8->9: 0.50 / 0.17.

## 3. Could a trained map recover it?

For each pair of attention layers (source -> target) a linear map was fitted on the first half of the tokens and scored on the second half. `lin` = R^2 of the fitted map, `as-is` = R^2 when the source is simply copied. K is the value before RoPE (after k_norm); V is the raw v_proj output. The K numbers are an approximation, because in the real cache K is stored after RoPE. Near 1 means the target is predictable from the source; near 0 means it is not; negative as-is means copying is worse than predicting the mean.

| source -> target | K lin | K as-is | V lin | V as-is |
|---|---|---|---|---|
| 0 -> 1 | 0.316 | -1.955 | 0.313 | -2.366 |
| 0 -> 2 | 0.029 | -1.711 | -0.061 | -2.855 |
| 0 -> 3 | -0.060 | -1.336 | -0.105 | -2.825 |
| 0 -> 4 | -0.187 | -1.308 | -0.188 | -4.114 |
| 0 -> 5 | -0.148 | -1.204 | -0.103 | -1.098 |
| 0 -> 6 | 0.033 | -1.191 | 0.127 | -1.648 |
| 0 -> 7 | -0.078 | -1.244 | 0.051 | -1.123 |
| 0 -> 8 | -0.028 | -1.299 | -0.036 | -0.876 |
| 0 -> 9 | 0.159 | -1.168 | 0.076 | -1.390 |
| 1 -> 2 | 0.368 | -1.766 | 0.245 | -2.343 |
| 1 -> 3 | 0.191 | -1.429 | 0.092 | -2.481 |
| 1 -> 4 | 0.071 | -1.382 | -0.035 | -3.522 |
| 1 -> 5 | 0.062 | -1.296 | 0.034 | -0.975 |
| 1 -> 6 | 0.210 | -1.235 | 0.168 | -1.339 |
| 1 -> 7 | 0.130 | -1.265 | 0.125 | -0.974 |
| 1 -> 8 | 0.147 | -1.395 | -0.041 | -0.710 |
| 1 -> 9 | 0.241 | -1.293 | 0.012 | -1.230 |
| 2 -> 3 | 0.488 | -1.453 | 0.398 | -2.998 |
| 2 -> 4 | 0.349 | -1.452 | 0.154 | -4.066 |
| 2 -> 5 | 0.269 | -1.357 | 0.177 | -1.058 |
| 2 -> 6 | 0.298 | -1.215 | 0.098 | -1.649 |
| 2 -> 7 | 0.283 | -1.259 | 0.091 | -1.135 |
| 2 -> 8 | 0.237 | -1.477 | -0.136 | -0.891 |
| 2 -> 9 | 0.193 | -1.320 | -0.105 | -1.388 |
| 3 -> 4 | 0.616 | -1.623 | 0.270 | -4.930 |
| 3 -> 5 | 0.507 | -1.523 | 0.337 | -1.220 |
| 3 -> 6 | 0.465 | -1.386 | 0.134 | -1.998 |
| 3 -> 7 | 0.443 | -1.435 | 0.109 | -1.347 |
| 3 -> 8 | 0.376 | -1.606 | -0.188 | -1.142 |
| 3 -> 9 | 0.278 | -1.440 | -0.147 | -1.328 |
| 4 -> 5 | 0.636 | -1.475 | 0.409 | -0.941 |
| 4 -> 6 | 0.441 | -1.407 | 0.134 | -1.463 |
| 4 -> 7 | 0.498 | -1.497 | 0.148 | -1.009 |
| 4 -> 8 | 0.388 | -1.606 | -0.106 | -0.772 |
| 4 -> 9 | 0.180 | -1.532 | -0.111 | -1.270 |
| 5 -> 6 | 0.593 | -1.444 | 0.273 | -5.157 |
| 5 -> 7 | 0.614 | -1.551 | 0.224 | -3.247 |
| 5 -> 8 | 0.505 | -1.757 | -0.140 | -3.047 |
| 5 -> 9 | 0.282 | -1.571 | -0.091 | -2.877 |
| 6 -> 7 | 0.793 | -1.637 | 0.454 | -1.269 |
| 6 -> 8 | 0.760 | -1.762 | 0.331 | -1.013 |
| 6 -> 9 | 0.552 | -1.668 | 0.264 | -1.391 |
| 7 -> 8 | 0.768 | -1.799 | 0.153 | -1.542 |
| 7 -> 9 | 0.456 | -1.544 | 0.102 | -1.724 |
| 8 -> 9 | 0.499 | -1.546 | 0.165 | -1.587 |

## 4. Notes to fill in

- What I expected:
- What happened:
- Next experiment:
