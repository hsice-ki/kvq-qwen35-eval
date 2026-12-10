# Cross-layer KV sharing findings

- **model:** ~/Desktop/models/Qwen4-35B-A3B-FP8
- **window:** 4096 tokens x 1
- **dtype:** float32
- **attention layers:** 10 (model layers [3, 7, 11, 15, 19, 23, 27, 31, 35, 39])
- **torch:** 2.15.0+cu132
- **date:** 2026-12-09 11:28
- **transformers:** 5.27.0

## 1. Damage from sharing K/V as-is (no training)

KL is measured against the normal model on the same text (nats per token, lower is better). Under ~0.01 is usually not noticeable. `KV size` is the cache size relative to the normal BF16 cache.

| config | KV size | KL | KL first 1/4 | KL last 1/4 | top-1 agree | PPL normal | PPL shared |
|---|---|---|---|---|---|---|---|
| none+s4fp8:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0/s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4nvfp4:s4nvfp4:s4q4_0:s4nvfp4:s4q4_0 | 33.5% | 0.00086 | 0.00116 | 0.00104 | 99.71% | 1.334 | 1.333 |
| none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4fp8:s4nvfp4:s4q4_0:s4q4_0:s4mxfp4:s4q4_0 | 30.1% | 0.00104 | 0.00113 | 0.00121 | 99.49% | 1.334 | 1.334 |
| none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4nvfp4:s4nvfp4:s4q4_0:s4mxfp4:s4mxfp4 | 27.7% | 0.00132 | 0.00159 | 0.00126 | 99.49% | 1.334 | 1.336 |
| none+s4nvfp4/s4fp8 | 39.1% | 0.00070 | 0.00076 | 0.00095 | 99.58% | 1.334 | 1.332 |
| none+s4nvfp4/s4nvfp4 | 28.1% | 0.00125 | 0.00128 | 0.00164 | 99.46% | 1.334 | 1.332 |
| none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 | 30.1% | 0.00098 | 0.00113 | 0.00113 | 99.51% | 1.334 | 1.335 |

## 2. Observations

- Lowest damage: none+s4nvfp4/s4fp8 (KL 0.00070, cache 39.1% of normal).
- Highest damage: none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4nvfp4:s4nvfp4:s4q4_0:s4mxfp4:s4mxfp4 (KL 0.00132).
- Plans under 0.01 KL with no training: none+s4fp8:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0/s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4nvfp4:s4nvfp4:s4q4_0:s4nvfp4:s4q4_0 (34% cache), none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4fp8:s4nvfp4:s4q4_0:s4q4_0:s4mxfp4:s4q4_0 (30% cache), none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4nvfp4:s4nvfp4:s4q4_0:s4mxfp4:s4mxfp4 (28% cache), none+s4nvfp4/s4fp8 (39% cache), none+s4nvfp4/s4nvfp4 (28% cache), none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 (30% cache)
- Adjacent layers, held-out R^2 of a fitted linear map (K / V): 0->1: 0.44 / 0.43; 1->2: 0.47 / 0.33; 2->3: 0.49 / 0.41; 3->4: 0.55 / 0.19; 4->5: 0.61 / 0.39; 5->6: 0.47 / 0.22; 6->7: 0.79 / 0.52; 7->8: 0.76 / 0.24; 8->9: 0.44 / 0.25.

## 3. Could a trained map recover it?

For each pair of attention layers (source -> target) a linear map was fitted on the first half of the tokens and scored on the second half. `lin` = R^2 of the fitted map, `as-is` = R^2 when the source is simply copied. K is the value before RoPE (after k_norm); V is the raw v_proj output. The K numbers are an approximation, because in the real cache K is stored after RoPE. Near 1 means the target is predictable from the source; near 0 means it is not; negative as-is means copying is worse than predicting the mean.

| source -> target | K lin | K as-is | V lin | V as-is |
|---|---|---|---|---|
| 0 -> 1 | 0.440 | -2.115 | 0.430 | -2.630 |
| 0 -> 2 | 0.199 | -1.831 | 0.044 | -3.072 |
| 0 -> 3 | 0.079 | -1.599 | 0.028 | -3.046 |
| 0 -> 4 | -0.032 | -1.484 | -0.012 | -3.962 |
| 0 -> 5 | 0.023 | -1.397 | -0.018 | -1.127 |
| 0 -> 6 | 0.201 | -1.350 | 0.302 | -1.436 |
| 0 -> 7 | 0.109 | -1.480 | 0.232 | -1.036 |
| 0 -> 8 | 0.182 | -1.440 | 0.171 | -0.744 |
| 0 -> 9 | 0.357 | -1.366 | 0.277 | -1.384 |
| 1 -> 2 | 0.468 | -1.926 | 0.330 | -2.557 |
| 1 -> 3 | 0.232 | -1.616 | 0.143 | -2.693 |
| 1 -> 4 | 0.097 | -1.589 | 0.068 | -3.321 |
| 1 -> 5 | 0.110 | -1.525 | 0.040 | -0.953 |
| 1 -> 6 | 0.258 | -1.388 | 0.233 | -1.170 |
| 1 -> 7 | 0.171 | -1.514 | 0.226 | -0.959 |
| 1 -> 8 | 0.210 | -1.508 | 0.064 | -0.582 |
| 1 -> 9 | 0.332 | -1.480 | 0.138 | -1.203 |
| 2 -> 3 | 0.489 | -1.716 | 0.413 | -3.201 |
| 2 -> 4 | 0.319 | -1.608 | 0.174 | -3.971 |
| 2 -> 5 | 0.265 | -1.553 | 0.133 | -1.076 |
| 2 -> 6 | 0.235 | -1.431 | 0.100 | -1.424 |
| 2 -> 7 | 0.228 | -1.471 | 0.108 | -1.075 |
| 2 -> 8 | 0.197 | -1.642 | -0.083 | -0.755 |
| 2 -> 9 | 0.160 | -1.450 | -0.046 | -1.367 |
| 3 -> 4 | 0.552 | -1.833 | 0.187 | -4.932 |
| 3 -> 5 | 0.435 | -1.732 | 0.193 | -1.299 |
| 3 -> 6 | 0.300 | -1.672 | 0.006 | -1.797 |
| 3 -> 7 | 0.289 | -1.662 | 0.009 | -1.333 |
| 3 -> 8 | 0.226 | -1.817 | -0.241 | -1.019 |
| 3 -> 9 | 0.112 | -1.706 | -0.194 | -1.353 |
| 4 -> 5 | 0.605 | -1.769 | 0.387 | -0.949 |
| 4 -> 6 | 0.261 | -1.660 | 0.070 | -1.168 |
| 4 -> 7 | 0.322 | -1.705 | 0.139 | -0.923 |
| 4 -> 8 | 0.209 | -1.787 | -0.054 | -0.583 |
| 4 -> 9 | 0.035 | -1.740 | -0.063 | -1.219 |
| 5 -> 6 | 0.469 | -1.644 | 0.219 | -4.325 |
| 5 -> 7 | 0.497 | -1.761 | 0.177 | -3.088 |
| 5 -> 8 | 0.380 | -1.914 | -0.125 | -2.489 |
| 5 -> 9 | 0.130 | -1.753 | -0.066 | -2.588 |
| 6 -> 7 | 0.792 | -1.919 | 0.522 | -1.275 |
| 6 -> 8 | 0.750 | -1.948 | 0.471 | -0.948 |
| 6 -> 9 | 0.490 | -1.824 | 0.373 | -1.395 |
| 7 -> 8 | 0.755 | -1.986 | 0.240 | -1.251 |
| 7 -> 9 | 0.384 | -1.708 | 0.196 | -1.650 |
| 8 -> 9 | 0.441 | -1.704 | 0.252 | -1.640 |

## 4. Notes to fill in

- What I expected:
- What happened:
- Next experiment:
