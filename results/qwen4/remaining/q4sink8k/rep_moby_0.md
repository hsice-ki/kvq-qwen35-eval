# Cross-layer KV sharing findings

- **model:** ~/Desktop/models/Qwen4-35B-A3B-FP8
- **window:** 8192 tokens x 1
- **dtype:** float32
- **attention layers:** 10 (model layers [3, 7, 11, 15, 19, 23, 27, 31, 35, 39])
- **torch:** 2.15.0+cu132
- **date:** 2026-12-09 11:16
- **transformers:** 5.27.0

## 1. Damage from sharing K/V as-is (no training)

KL is measured against the normal model on the same text (nats per token, lower is better). Under ~0.01 is usually not noticeable. `KV size` is the cache size relative to the normal BF16 cache.

| config | KV size | KL | KL first 1/4 | KL last 1/4 | top-1 agree | PPL normal | PPL shared |
|---|---|---|---|---|---|---|---|
| none+s4fp8:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0/s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4nvfp4:s4nvfp4:s4q4_0:s4nvfp4:s4q4_0 | 33.5% | 0.00290 | 0.00084 | 0.00409 | 98.64% | 1.948 | 1.951 |
| none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4fp8:s4nvfp4:s4q4_0:s4q4_0:s4mxfp4:s4q4_0 | 30.1% | 0.00374 | 0.00111 | 0.00506 | 98.44% | 1.948 | 1.948 |
| none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4nvfp4:s4nvfp4:s4q4_0:s4mxfp4:s4mxfp4 | 27.7% | 0.00544 | 0.00125 | 0.00775 | 97.96% | 1.948 | 1.952 |
| none+s4nvfp4/s4fp8 | 39.1% | 0.00400 | 0.00110 | 0.00496 | 98.55% | 1.948 | 1.950 |
| none+s4nvfp4/s4nvfp4 | 28.1% | 0.00660 | 0.00182 | 0.00890 | 98.22% | 1.948 | 1.953 |
| none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 | 30.1% | 0.00405 | 0.00117 | 0.00558 | 98.46% | 1.948 | 1.949 |

## 2. Observations

- Lowest damage: none+s4fp8:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0/s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4nvfp4:s4nvfp4:s4q4_0:s4nvfp4:s4q4_0 (KL 0.00290, cache 33.5% of normal).
- Highest damage: none+s4nvfp4/s4nvfp4 (KL 0.00660).
- KL grows with position (last quarter > 1.5x first quarter) for: none+s4fp8:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0/s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4nvfp4:s4nvfp4:s4q4_0:s4nvfp4:s4q4_0, none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4fp8:s4nvfp4:s4q4_0:s4q4_0:s4mxfp4:s4q4_0, none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4nvfp4:s4nvfp4:s4q4_0:s4mxfp4:s4mxfp4, none+s4nvfp4/s4fp8, none+s4nvfp4/s4nvfp4, none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0.
- Plans under 0.01 KL with no training: none+s4fp8:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0/s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4nvfp4:s4nvfp4:s4q4_0:s4nvfp4:s4q4_0 (34% cache), none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4fp8:s4nvfp4:s4q4_0:s4q4_0:s4mxfp4:s4q4_0 (30% cache), none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4nvfp4:s4nvfp4:s4q4_0:s4mxfp4:s4mxfp4 (28% cache), none+s4nvfp4/s4fp8 (39% cache), none+s4nvfp4/s4nvfp4 (28% cache), none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 (30% cache)
- Adjacent layers, held-out R^2 of a fitted linear map (K / V): 0->1: 0.41 / 0.40; 1->2: 0.50 / 0.34; 2->3: 0.60 / 0.52; 3->4: 0.69 / 0.29; 4->5: 0.64 / 0.33; 5->6: 0.55 / 0.20; 6->7: 0.73 / 0.38; 7->8: 0.68 / 0.03; 8->9: 0.37 / 0.08.

## 3. Could a trained map recover it?

For each pair of attention layers (source -> target) a linear map was fitted on the first half of the tokens and scored on the second half. `lin` = R^2 of the fitted map, `as-is` = R^2 when the source is simply copied. K is the value before RoPE (after k_norm); V is the raw v_proj output. The K numbers are an approximation, because in the real cache K is stored after RoPE. Near 1 means the target is predictable from the source; near 0 means it is not; negative as-is means copying is worse than predicting the mean.

| source -> target | K lin | K as-is | V lin | V as-is |
|---|---|---|---|---|
| 0 -> 1 | 0.406 | -1.602 | 0.395 | -2.156 |
| 0 -> 2 | 0.209 | -1.525 | 0.095 | -2.825 |
| 0 -> 3 | 0.165 | -1.330 | 0.087 | -2.695 |
| 0 -> 4 | 0.089 | -1.512 | -0.041 | -3.736 |
| 0 -> 5 | 0.101 | -1.345 | 0.056 | -1.231 |
| 0 -> 6 | 0.272 | -1.175 | 0.279 | -1.512 |
| 0 -> 7 | 0.140 | -1.323 | 0.112 | -1.062 |
| 0 -> 8 | 0.166 | -1.285 | -0.074 | -0.781 |
| 0 -> 9 | 0.188 | -1.085 | 0.020 | -1.233 |
| 1 -> 2 | 0.496 | -1.669 | 0.344 | -2.559 |
| 1 -> 3 | 0.391 | -1.441 | 0.262 | -2.715 |
| 1 -> 4 | 0.314 | -1.623 | 0.138 | -3.436 |
| 1 -> 5 | 0.273 | -1.489 | 0.180 | -1.126 |
| 1 -> 6 | 0.406 | -1.217 | 0.269 | -1.367 |
| 1 -> 7 | 0.297 | -1.315 | 0.165 | -1.032 |
| 1 -> 8 | 0.283 | -1.355 | -0.111 | -0.715 |
| 1 -> 9 | 0.236 | -1.240 | -0.033 | -1.168 |
| 2 -> 3 | 0.596 | -1.465 | 0.522 | -2.965 |
| 2 -> 4 | 0.539 | -1.647 | 0.270 | -3.872 |
| 2 -> 5 | 0.439 | -1.501 | 0.310 | -1.178 |
| 2 -> 6 | 0.407 | -1.238 | 0.128 | -1.559 |
| 2 -> 7 | 0.401 | -1.371 | 0.098 | -1.164 |
| 2 -> 8 | 0.324 | -1.463 | -0.185 | -0.819 |
| 2 -> 9 | 0.179 | -1.296 | -0.117 | -1.262 |
| 3 -> 4 | 0.690 | -1.909 | 0.293 | -4.720 |
| 3 -> 5 | 0.574 | -1.665 | 0.409 | -1.443 |
| 3 -> 6 | 0.513 | -1.472 | 0.119 | -1.947 |
| 3 -> 7 | 0.480 | -1.536 | 0.079 | -1.357 |
| 3 -> 8 | 0.389 | -1.704 | -0.234 | -1.049 |
| 3 -> 9 | 0.220 | -1.453 | -0.152 | -1.228 |
| 4 -> 5 | 0.637 | -1.649 | 0.331 | -1.042 |
| 4 -> 6 | 0.441 | -1.414 | 0.035 | -1.299 |
| 4 -> 7 | 0.494 | -1.573 | 0.095 | -0.913 |
| 4 -> 8 | 0.361 | -1.645 | -0.208 | -0.616 |
| 4 -> 9 | 0.154 | -1.500 | -0.164 | -1.150 |
| 5 -> 6 | 0.554 | -1.441 | 0.204 | -3.994 |
| 5 -> 7 | 0.573 | -1.664 | 0.152 | -2.743 |
| 5 -> 8 | 0.428 | -1.724 | -0.211 | -2.212 |
| 5 -> 9 | 0.189 | -1.525 | -0.123 | -2.240 |
| 6 -> 7 | 0.732 | -1.745 | 0.376 | -1.185 |
| 6 -> 8 | 0.659 | -1.768 | 0.294 | -0.874 |
| 6 -> 9 | 0.385 | -1.638 | 0.177 | -1.236 |
| 7 -> 8 | 0.679 | -1.835 | 0.034 | -1.205 |
| 7 -> 9 | 0.314 | -1.522 | 0.013 | -1.476 |
| 8 -> 9 | 0.370 | -1.512 | 0.084 | -1.473 |

## 4. Notes to fill in

- What I expected:
- What happened:
- Next experiment:
