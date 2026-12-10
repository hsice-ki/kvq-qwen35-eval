# Cross-layer KV sharing findings

- **model:** ~/Desktop/models/Qwen4-35B-A3B-FP8
- **window:** 8192 tokens x 1
- **dtype:** float32
- **attention layers:** 10 (model layers [3, 7, 11, 15, 19, 23, 27, 31, 35, 39])
- **torch:** 2.15.0+cu132
- **date:** 2026-12-09 16:31
- **transformers:** 5.27.0

## 1. Damage from sharing K/V as-is (no training)

KL is measured against the normal model on the same text (nats per token, lower is better). Under ~0.01 is usually not noticeable. `KV size` is the cache size relative to the normal BF16 cache.

| config | KV size | KL | KL first 1/4 | KL last 1/4 | top-1 agree | PPL normal | PPL shared |
|---|---|---|---|---|---|---|---|
| none | 100.0% | 0.00010 | 0.00000 | 0.00017 | 99.58% | 11.858 | 11.857 |
| none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 | 30.1% | 0.00890 | 0.01018 | 0.00763 | 95.60% | 11.858 | 11.905 |
| none+q4_0:mxfp4:q4_0:q4_0:q4_0:q4_0:mxfp4:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:q4_0:nvfp4:nvfp4:q4_0:mxfp4:mxfp4 | 27.7% | 0.01266 | 0.01467 | 0.01076 | 95.09% | 11.858 | 11.886 |

## 2. Observations

- WARNING: the 'none' plan gave KL 0.000101, which should be 0. Something is nondeterministic or the hooks changed the model; do not trust the other rows.
- Lowest damage: none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 (KL 0.00890, cache 30.1% of normal).
- Highest damage: none+q4_0:mxfp4:q4_0:q4_0:q4_0:q4_0:mxfp4:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:q4_0:nvfp4:nvfp4:q4_0:mxfp4:mxfp4 (KL 0.01266).
- Plans under 0.01 KL with no training: none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 (30% cache)
- Adjacent layers, held-out R^2 of a fitted linear map (K / V): 0->1: 0.43 / 0.40; 1->2: 0.45 / 0.31; 2->3: 0.52 / 0.42; 3->4: 0.62 / 0.24; 4->5: 0.59 / 0.34; 5->6: 0.48 / 0.21; 6->7: 0.71 / 0.40; 7->8: 0.67 / 0.06; 8->9: 0.47 / 0.17.

## 3. Could a trained map recover it?

For each pair of attention layers (source -> target) a linear map was fitted on the first half of the tokens and scored on the second half. `lin` = R^2 of the fitted map, `as-is` = R^2 when the source is simply copied. K is the value before RoPE (after k_norm); V is the raw v_proj output. The K numbers are an approximation, because in the real cache K is stored after RoPE. Near 1 means the target is predictable from the source; near 0 means it is not; negative as-is means copying is worse than predicting the mean.

| source -> target | K lin | K as-is | V lin | V as-is |
|---|---|---|---|---|
| 0 -> 1 | 0.427 | -1.667 | 0.404 | -2.026 |
| 0 -> 2 | 0.177 | -1.656 | 0.098 | -2.608 |
| 0 -> 3 | 0.093 | -1.328 | 0.043 | -2.458 |
| 0 -> 4 | -0.014 | -1.444 | -0.078 | -3.275 |
| 0 -> 5 | -0.006 | -1.210 | 0.052 | -1.027 |
| 0 -> 6 | 0.245 | -1.164 | 0.292 | -1.338 |
| 0 -> 7 | 0.119 | -1.211 | 0.157 | -0.984 |
| 0 -> 8 | 0.172 | -1.157 | -0.004 | -0.630 |
| 0 -> 9 | 0.238 | -1.126 | 0.124 | -1.188 |
| 1 -> 2 | 0.454 | -1.776 | 0.314 | -2.445 |
| 1 -> 3 | 0.308 | -1.367 | 0.183 | -2.517 |
| 1 -> 4 | 0.198 | -1.554 | 0.051 | -3.135 |
| 1 -> 5 | 0.160 | -1.373 | 0.141 | -0.973 |
| 1 -> 6 | 0.347 | -1.182 | 0.265 | -1.230 |
| 1 -> 7 | 0.247 | -1.214 | 0.195 | -0.963 |
| 1 -> 8 | 0.254 | -1.259 | -0.049 | -0.593 |
| 1 -> 9 | 0.271 | -1.295 | 0.041 | -1.162 |
| 2 -> 3 | 0.517 | -1.429 | 0.420 | -2.709 |
| 2 -> 4 | 0.415 | -1.569 | 0.181 | -3.502 |
| 2 -> 5 | 0.326 | -1.367 | 0.255 | -1.016 |
| 2 -> 6 | 0.329 | -1.202 | 0.127 | -1.448 |
| 2 -> 7 | 0.336 | -1.239 | 0.109 | -1.097 |
| 2 -> 8 | 0.271 | -1.310 | -0.141 | -0.684 |
| 2 -> 9 | 0.190 | -1.342 | -0.074 | -1.252 |
| 3 -> 4 | 0.616 | -1.842 | 0.236 | -4.126 |
| 3 -> 5 | 0.491 | -1.564 | 0.375 | -1.218 |
| 3 -> 6 | 0.432 | -1.428 | 0.124 | -1.708 |
| 3 -> 7 | 0.419 | -1.407 | 0.107 | -1.235 |
| 3 -> 8 | 0.339 | -1.535 | -0.168 | -0.835 |
| 3 -> 9 | 0.246 | -1.455 | -0.099 | -1.209 |
| 4 -> 5 | 0.589 | -1.526 | 0.341 | -0.893 |
| 4 -> 6 | 0.344 | -1.364 | 0.051 | -1.201 |
| 4 -> 7 | 0.416 | -1.413 | 0.113 | -0.857 |
| 4 -> 8 | 0.296 | -1.525 | -0.136 | -0.530 |
| 4 -> 9 | 0.155 | -1.516 | -0.115 | -1.134 |
| 5 -> 6 | 0.481 | -1.433 | 0.210 | -3.808 |
| 5 -> 7 | 0.522 | -1.531 | 0.163 | -2.629 |
| 5 -> 8 | 0.381 | -1.577 | -0.148 | -1.900 |
| 5 -> 9 | 0.224 | -1.582 | -0.064 | -2.313 |
| 6 -> 7 | 0.713 | -1.567 | 0.401 | -1.109 |
| 6 -> 8 | 0.644 | -1.590 | 0.316 | -0.741 |
| 6 -> 9 | 0.482 | -1.697 | 0.273 | -1.226 |
| 7 -> 8 | 0.669 | -1.686 | 0.058 | -1.064 |
| 7 -> 9 | 0.413 | -1.598 | 0.079 | -1.534 |
| 8 -> 9 | 0.466 | -1.548 | 0.165 | -1.598 |

## 4. Notes to fill in

- What I expected:
- What happened:
- Next experiment:
