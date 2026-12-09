# Cross-layer KV sharing findings

- **model:** ~/Desktop/models/Qwen4-35B-A3B-FP8
- **window:** 8192 tokens x 1
- **dtype:** float32
- **attention layers:** 10 (model layers [3, 7, 11, 15, 19, 23, 27, 31, 35, 39])
- **torch:** 2.15.0+cu132
- **date:** 2026-12-09 11:25
- **transformers:** 5.27.0

## 1. Damage from sharing K/V as-is (no training)

KL is measured against the normal model on the same text (nats per token, lower is better). Under ~0.01 is usually not noticeable. `KV size` is the cache size relative to the normal BF16 cache.

| config | KV size | KL | KL first 1/4 | KL last 1/4 | top-1 agree | PPL normal | PPL shared |
|---|---|---|---|---|---|---|---|
| none+s4fp8:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0/s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4nvfp4:s4nvfp4:s4q4_0:s4nvfp4:s4q4_0 | 33.5% | 0.00123 | 0.00181 | 0.00052 | 99.56% | 1.281 | 1.283 |
| none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4fp8:s4nvfp4:s4q4_0:s4q4_0:s4mxfp4:s4q4_0 | 30.1% | 0.00170 | 0.00192 | 0.00063 | 99.48% | 1.281 | 1.282 |
| none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4nvfp4:s4nvfp4:s4q4_0:s4mxfp4:s4mxfp4 | 27.7% | 0.00211 | 0.00269 | 0.00090 | 99.49% | 1.281 | 1.285 |
| none+s4nvfp4/s4fp8 | 39.1% | 0.00149 | 0.00192 | 0.00041 | 99.55% | 1.281 | 1.280 |
| none+s4nvfp4/s4nvfp4 | 28.1% | 0.00222 | 0.00242 | 0.00066 | 99.32% | 1.281 | 1.282 |
| none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 | 30.1% | 0.00170 | 0.00201 | 0.00064 | 99.43% | 1.281 | 1.283 |

## 2. Observations

- Lowest damage: none+s4fp8:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0/s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4nvfp4:s4nvfp4:s4q4_0:s4nvfp4:s4q4_0 (KL 0.00123, cache 33.5% of normal).
- Highest damage: none+s4nvfp4/s4nvfp4 (KL 0.00222).
- Plans under 0.01 KL with no training: none+s4fp8:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0/s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4nvfp4:s4nvfp4:s4q4_0:s4nvfp4:s4q4_0 (34% cache), none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4fp8:s4nvfp4:s4q4_0:s4q4_0:s4mxfp4:s4q4_0 (30% cache), none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4nvfp4:s4nvfp4:s4q4_0:s4mxfp4:s4mxfp4 (28% cache), none+s4nvfp4/s4fp8 (39% cache), none+s4nvfp4/s4nvfp4 (28% cache), none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 (30% cache)
- Adjacent layers, held-out R^2 of a fitted linear map (K / V): 0->1: 0.32 / 0.31; 1->2: 0.37 / 0.25; 2->3: 0.49 / 0.40; 3->4: 0.62 / 0.27; 4->5: 0.64 / 0.41; 5->6: 0.59 / 0.27; 6->7: 0.79 / 0.45; 7->8: 0.77 / 0.15; 8->9: 0.50 / 0.17.

## 3. Could a trained map recover it?

For each pair of attention layers (source -> target) a linear map was fitted on the first half of the tokens and scored on the second half. `lin` = R^2 of the fitted map, `as-is` = R^2 when the source is simply copied. K is the value before RoPE (after k_norm); V is the raw v_proj output. The K numbers are an approximation, because in the real cache K is stored after RoPE. Near 1 means the target is predictable from the source; near 0 means it is not; negative as-is means copying is worse than predicting the mean.

| source -> target | K lin | K as-is | V lin | V as-is |
|---|---|---|---|---|
| 0 -> 1 | 0.316 | -1.955 | 0.313 | -2.366 |
| 0 -> 2 | 0.029 | -1.711 | -0.061 | -2.855 |
| 0 -> 3 | -0.060 | -1.336 | -0.105 | -2.825 |
| 0 -> 4 | -0.187 | -1.308 | -0.188 | -4.118 |
| 0 -> 5 | -0.148 | -1.204 | -0.104 | -1.096 |
| 0 -> 6 | 0.032 | -1.191 | 0.126 | -1.637 |
| 0 -> 7 | -0.078 | -1.245 | 0.052 | -1.122 |
| 0 -> 8 | -0.028 | -1.300 | -0.036 | -0.876 |
| 0 -> 9 | 0.159 | -1.168 | 0.075 | -1.391 |
| 1 -> 2 | 0.368 | -1.766 | 0.245 | -2.343 |
| 1 -> 3 | 0.191 | -1.429 | 0.092 | -2.481 |
| 1 -> 4 | 0.071 | -1.382 | -0.035 | -3.525 |
| 1 -> 5 | 0.061 | -1.296 | 0.034 | -0.973 |
| 1 -> 6 | 0.210 | -1.235 | 0.166 | -1.331 |
| 1 -> 7 | 0.131 | -1.266 | 0.126 | -0.973 |
| 1 -> 8 | 0.147 | -1.396 | -0.041 | -0.710 |
| 1 -> 9 | 0.242 | -1.294 | 0.012 | -1.230 |
| 2 -> 3 | 0.488 | -1.453 | 0.398 | -2.998 |
| 2 -> 4 | 0.349 | -1.452 | 0.154 | -4.070 |
| 2 -> 5 | 0.269 | -1.356 | 0.176 | -1.056 |
| 2 -> 6 | 0.299 | -1.215 | 0.103 | -1.639 |
| 2 -> 7 | 0.283 | -1.260 | 0.095 | -1.134 |
| 2 -> 8 | 0.238 | -1.477 | -0.136 | -0.891 |
| 2 -> 9 | 0.193 | -1.321 | -0.105 | -1.388 |
| 3 -> 4 | 0.616 | -1.623 | 0.271 | -4.935 |
| 3 -> 5 | 0.507 | -1.523 | 0.337 | -1.217 |
| 3 -> 6 | 0.464 | -1.386 | 0.134 | -1.986 |
| 3 -> 7 | 0.442 | -1.436 | 0.110 | -1.346 |
| 3 -> 8 | 0.376 | -1.607 | -0.187 | -1.142 |
| 3 -> 9 | 0.278 | -1.440 | -0.146 | -1.329 |
| 4 -> 5 | 0.636 | -1.475 | 0.408 | -0.939 |
| 4 -> 6 | 0.440 | -1.407 | 0.131 | -1.454 |
| 4 -> 7 | 0.497 | -1.497 | 0.148 | -1.007 |
| 4 -> 8 | 0.388 | -1.607 | -0.106 | -0.772 |
| 4 -> 9 | 0.180 | -1.532 | -0.112 | -1.270 |
| 5 -> 6 | 0.593 | -1.444 | 0.267 | -5.131 |
| 5 -> 7 | 0.613 | -1.552 | 0.224 | -3.247 |
| 5 -> 8 | 0.504 | -1.757 | -0.139 | -3.050 |
| 5 -> 9 | 0.282 | -1.571 | -0.091 | -2.882 |
| 6 -> 7 | 0.793 | -1.637 | 0.455 | -1.271 |
| 6 -> 8 | 0.760 | -1.763 | 0.331 | -1.017 |
| 6 -> 9 | 0.552 | -1.668 | 0.264 | -1.394 |
| 7 -> 8 | 0.768 | -1.800 | 0.153 | -1.544 |
| 7 -> 9 | 0.456 | -1.544 | 0.102 | -1.725 |
| 8 -> 9 | 0.499 | -1.547 | 0.166 | -1.588 |

## 4. Notes to fill in

- What I expected:
- What happened:
- Next experiment:
