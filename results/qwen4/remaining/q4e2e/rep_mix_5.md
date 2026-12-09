# Cross-layer KV sharing findings

- **model:** ~/Desktop/models/Qwen4-35B-A3B-FP8
- **window:** 8192 tokens x 1
- **dtype:** float32
- **attention layers:** 10 (model layers [3, 7, 11, 15, 19, 23, 27, 31, 35, 39])
- **torch:** 2.15.0+cu132
- **date:** 2026-12-09 12:37
- **transformers:** 5.27.0

## 1. Damage from sharing K/V as-is (no training)

KL is measured against the normal model on the same text (nats per token, lower is better). Under ~0.01 is usually not noticeable. `KV size` is the cache size relative to the normal BF16 cache.

| config | KV size | KL | KL first 1/4 | KL last 1/4 | top-1 agree | PPL normal | PPL shared |
|---|---|---|---|---|---|---|---|
| none | 100.0% | 0.00000 | 0.00000 | 0.00000 | 100.00% | 1.029 | 1.029 |
| none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 | 30.1% | 0.00161 | 0.00524 | 0.00018 | 99.84% | 1.029 | 1.030 |
| none+q4_0:mxfp4:q4_0:q4_0:q4_0:q4_0:mxfp4:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:q4_0:nvfp4:nvfp4:q4_0:mxfp4:mxfp4 | 27.7% | 0.00150 | 0.00458 | 0.00020 | 99.85% | 1.029 | 1.030 |
| none+nvfp4/fp8 | 39.1% | 0.00091 | 0.00236 | 0.00042 | 99.84% | 1.029 | 1.029 |
| none+nvfp4/nvfp4 | 28.1% | 0.00113 | 0.00286 | 0.00024 | 99.84% | 1.029 | 1.030 |

## 2. Observations

- Lowest damage: none+nvfp4/fp8 (KL 0.00091, cache 39.1% of normal).
- Highest damage: none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 (KL 0.00161).
- Plans under 0.01 KL with no training: none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 (30% cache), none+q4_0:mxfp4:q4_0:q4_0:q4_0:q4_0:mxfp4:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:q4_0:nvfp4:nvfp4:q4_0:mxfp4:mxfp4 (28% cache), none+nvfp4/fp8 (39% cache), none+nvfp4/nvfp4 (28% cache)
- Adjacent layers, held-out R^2 of a fitted linear map (K / V): 0->1: 0.47 / 0.52; 1->2: 0.51 / 0.38; 2->3: 0.48 / 0.37; 3->4: 0.59 / 0.25; 4->5: 0.67 / 0.46; 5->6: 0.60 / 0.26; 6->7: 0.85 / 0.56; 7->8: 0.80 / 0.37; 8->9: 0.56 / 0.44.

## 3. Could a trained map recover it?

For each pair of attention layers (source -> target) a linear map was fitted on the first half of the tokens and scored on the second half. `lin` = R^2 of the fitted map, `as-is` = R^2 when the source is simply copied. K is the value before RoPE (after k_norm); V is the raw v_proj output. The K numbers are an approximation, because in the real cache K is stored after RoPE. Near 1 means the target is predictable from the source; near 0 means it is not; negative as-is means copying is worse than predicting the mean.

| source -> target | K lin | K as-is | V lin | V as-is |
|---|---|---|---|---|
| 0 -> 1 | 0.473 | -2.292 | 0.520 | -2.729 |
| 0 -> 2 | 0.226 | -2.020 | 0.060 | -3.207 |
| 0 -> 3 | 0.084 | -1.575 | -0.036 | -3.381 |
| 0 -> 4 | -0.009 | -1.488 | -0.106 | -4.896 |
| 0 -> 5 | 0.005 | -1.426 | -0.017 | -1.057 |
| 0 -> 6 | 0.138 | -1.404 | 0.240 | -1.543 |
| 0 -> 7 | 0.063 | -1.479 | 0.136 | -1.063 |
| 0 -> 8 | 0.135 | -1.576 | 0.228 | -0.886 |
| 0 -> 9 | 0.384 | -1.616 | 0.386 | -1.387 |
| 1 -> 2 | 0.506 | -2.078 | 0.379 | -2.581 |
| 1 -> 3 | 0.263 | -1.689 | 0.132 | -2.954 |
| 1 -> 4 | 0.162 | -1.601 | 0.029 | -4.039 |
| 1 -> 5 | 0.134 | -1.498 | 0.062 | -0.921 |
| 1 -> 6 | 0.248 | -1.390 | 0.251 | -1.242 |
| 1 -> 7 | 0.190 | -1.446 | 0.190 | -0.901 |
| 1 -> 8 | 0.221 | -1.604 | 0.209 | -0.693 |
| 1 -> 9 | 0.415 | -1.667 | 0.339 | -1.249 |
| 2 -> 3 | 0.485 | -1.687 | 0.374 | -3.520 |
| 2 -> 4 | 0.344 | -1.626 | 0.117 | -4.480 |
| 2 -> 5 | 0.272 | -1.570 | 0.154 | -0.957 |
| 2 -> 6 | 0.331 | -1.506 | 0.179 | -1.477 |
| 2 -> 7 | 0.311 | -1.427 | 0.150 | -1.085 |
| 2 -> 8 | 0.309 | -1.701 | 0.102 | -0.841 |
| 2 -> 9 | 0.355 | -1.696 | 0.187 | -1.395 |
| 3 -> 4 | 0.594 | -1.886 | 0.253 | -5.464 |
| 3 -> 5 | 0.491 | -1.718 | 0.322 | -1.093 |
| 3 -> 6 | 0.477 | -1.658 | 0.202 | -1.810 |
| 3 -> 7 | 0.468 | -1.609 | 0.161 | -1.233 |
| 3 -> 8 | 0.422 | -1.909 | 0.029 | -1.083 |
| 3 -> 9 | 0.358 | -1.872 | 0.122 | -1.334 |
| 4 -> 5 | 0.669 | -1.770 | 0.457 | -0.898 |
| 4 -> 6 | 0.502 | -1.677 | 0.214 | -1.271 |
| 4 -> 7 | 0.550 | -1.706 | 0.236 | -0.871 |
| 4 -> 8 | 0.463 | -1.890 | 0.072 | -0.664 |
| 4 -> 9 | 0.266 | -1.938 | 0.090 | -1.258 |
| 5 -> 6 | 0.602 | -1.729 | 0.256 | -5.484 |
| 5 -> 7 | 0.645 | -1.691 | 0.225 | -3.618 |
| 5 -> 8 | 0.538 | -1.920 | -0.042 | -3.443 |
| 5 -> 9 | 0.293 | -1.947 | 0.036 | -3.098 |
| 6 -> 7 | 0.848 | -1.862 | 0.561 | -1.249 |
| 6 -> 8 | 0.803 | -2.057 | 0.546 | -1.059 |
| 6 -> 9 | 0.572 | -2.021 | 0.474 | -1.419 |
| 7 -> 8 | 0.803 | -2.132 | 0.368 | -1.499 |
| 7 -> 9 | 0.474 | -1.954 | 0.305 | -1.728 |
| 8 -> 9 | 0.561 | -1.993 | 0.439 | -1.602 |

## 4. Notes to fill in

- What I expected:
- What happened:
- Next experiment:
