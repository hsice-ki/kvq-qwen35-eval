# Cross-layer KV sharing findings

- **model:** ~/Desktop/models/Qwen4-35B-A3B-FP8
- **window:** 4096 tokens x 1
- **dtype:** float32
- **attention layers:** 10 (model layers [3, 7, 11, 15, 19, 23, 27, 31, 35, 39])
- **torch:** 2.15.0+cu132
- **date:** 2026-12-09 11:20
- **transformers:** 5.27.0

## 1. Damage from sharing K/V as-is (no training)

KL is measured against the normal model on the same text (nats per token, lower is better). Under ~0.01 is usually not noticeable. `KV size` is the cache size relative to the normal BF16 cache.

| config | KV size | KL | KL first 1/4 | KL last 1/4 | top-1 agree | PPL normal | PPL shared |
|---|---|---|---|---|---|---|---|
| none+s4fp8:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0/s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4nvfp4:s4nvfp4:s4q4_0:s4nvfp4:s4q4_0 | 33.5% | 0.00758 | 0.00716 | 0.00688 | 95.70% | 10.936 | 11.000 |
| none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4fp8:s4nvfp4:s4q4_0:s4q4_0:s4mxfp4:s4q4_0 | 30.1% | 0.01000 | 0.00960 | 0.00883 | 95.46% | 10.936 | 11.017 |
| none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4nvfp4:s4nvfp4:s4q4_0:s4mxfp4:s4mxfp4 | 27.7% | 0.01373 | 0.01425 | 0.01193 | 94.51% | 10.936 | 11.074 |
| none+s4nvfp4/s4fp8 | 39.1% | 0.00891 | 0.00859 | 0.00809 | 94.75% | 10.936 | 11.005 |
| none+s4nvfp4/s4nvfp4 | 28.1% | 0.01575 | 0.01702 | 0.01374 | 93.58% | 10.936 | 11.003 |
| none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 | 30.1% | 0.01066 | 0.01068 | 0.00940 | 95.02% | 10.936 | 11.005 |

## 2. Observations

- Lowest damage: none+s4fp8:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0/s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4nvfp4:s4nvfp4:s4q4_0:s4nvfp4:s4q4_0 (KL 0.00758, cache 33.5% of normal).
- Highest damage: none+s4nvfp4/s4nvfp4 (KL 0.01575).
- Plans under 0.01 KL with no training: none+s4fp8:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0/s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4nvfp4:s4nvfp4:s4q4_0:s4nvfp4:s4q4_0 (34% cache), none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4fp8:s4nvfp4:s4q4_0:s4q4_0:s4mxfp4:s4q4_0 (30% cache), none+s4nvfp4/s4fp8 (39% cache)
- Adjacent layers, held-out R^2 of a fitted linear map (K / V): 0->1: 0.35 / 0.34; 1->2: 0.37 / 0.22; 2->3: 0.43 / 0.33; 3->4: 0.55 / 0.10; 4->5: 0.53 / 0.26; 5->6: 0.39 / 0.03; 6->7: 0.67 / 0.34; 7->8: 0.61 / -0.10; 8->9: 0.33 / 0.00.

## 3. Could a trained map recover it?

For each pair of attention layers (source -> target) a linear map was fitted on the first half of the tokens and scored on the second half. `lin` = R^2 of the fitted map, `as-is` = R^2 when the source is simply copied. K is the value before RoPE (after k_norm); V is the raw v_proj output. The K numbers are an approximation, because in the real cache K is stored after RoPE. Near 1 means the target is predictable from the source; near 0 means it is not; negative as-is means copying is worse than predicting the mean.

| source -> target | K lin | K as-is | V lin | V as-is |
|---|---|---|---|---|
| 0 -> 1 | 0.353 | -1.831 | 0.336 | -2.111 |
| 0 -> 2 | 0.089 | -1.701 | -0.059 | -2.648 |
| 0 -> 3 | 0.020 | -1.355 | -0.063 | -2.516 |
| 0 -> 4 | -0.067 | -1.543 | -0.213 | -3.330 |
| 0 -> 5 | -0.073 | -1.291 | -0.066 | -1.085 |
| 0 -> 6 | 0.172 | -1.211 | 0.218 | -1.417 |
| 0 -> 7 | 0.029 | -1.310 | 0.056 | -1.000 |
| 0 -> 8 | 0.076 | -1.247 | -0.152 | -0.654 |
| 0 -> 9 | 0.091 | -1.150 | -0.039 | -1.141 |
| 1 -> 2 | 0.372 | -1.833 | 0.217 | -2.464 |
| 1 -> 3 | 0.214 | -1.416 | 0.066 | -2.529 |
| 1 -> 4 | 0.110 | -1.717 | -0.080 | -3.243 |
| 1 -> 5 | 0.062 | -1.422 | 0.008 | -1.043 |
| 1 -> 6 | 0.262 | -1.280 | 0.164 | -1.304 |
| 1 -> 7 | 0.137 | -1.329 | 0.078 | -0.962 |
| 1 -> 8 | 0.140 | -1.353 | -0.238 | -0.611 |
| 1 -> 9 | 0.111 | -1.302 | -0.148 | -1.096 |
| 2 -> 3 | 0.432 | -1.401 | 0.330 | -2.846 |
| 2 -> 4 | 0.326 | -1.647 | 0.060 | -3.605 |
| 2 -> 5 | 0.235 | -1.454 | 0.142 | -1.073 |
| 2 -> 6 | 0.222 | -1.301 | -0.029 | -1.514 |
| 2 -> 7 | 0.236 | -1.314 | -0.029 | -1.110 |
| 2 -> 8 | 0.139 | -1.413 | -0.386 | -0.705 |
| 2 -> 9 | -0.006 | -1.387 | -0.305 | -1.193 |
| 3 -> 4 | 0.548 | -1.971 | 0.100 | -4.301 |
| 3 -> 5 | 0.414 | -1.670 | 0.273 | -1.281 |
| 3 -> 6 | 0.344 | -1.549 | -0.080 | -1.852 |
| 3 -> 7 | 0.321 | -1.503 | -0.079 | -1.241 |
| 3 -> 8 | 0.211 | -1.645 | -0.477 | -0.866 |
| 3 -> 9 | 0.033 | -1.499 | -0.375 | -1.154 |
| 4 -> 5 | 0.533 | -1.621 | 0.256 | -0.940 |
| 4 -> 6 | 0.254 | -1.448 | -0.117 | -1.271 |
| 4 -> 7 | 0.338 | -1.555 | -0.016 | -0.858 |
| 4 -> 8 | 0.176 | -1.652 | -0.362 | -0.543 |
| 4 -> 9 | -0.036 | -1.536 | -0.344 | -1.068 |
| 5 -> 6 | 0.394 | -1.561 | 0.034 | -4.051 |
| 5 -> 7 | 0.439 | -1.693 | 0.005 | -2.678 |
| 5 -> 8 | 0.254 | -1.691 | -0.431 | -1.982 |
| 5 -> 9 | 0.012 | -1.641 | -0.322 | -2.237 |
| 6 -> 7 | 0.672 | -1.704 | 0.340 | -1.115 |
| 6 -> 8 | 0.586 | -1.701 | 0.240 | -0.750 |
| 6 -> 9 | 0.339 | -1.712 | 0.117 | -1.151 |
| 7 -> 8 | 0.608 | -1.841 | -0.104 | -1.089 |
| 7 -> 9 | 0.257 | -1.633 | -0.116 | -1.461 |
| 8 -> 9 | 0.335 | -1.583 | 0.000 | -1.507 |

## 4. Notes to fill in

- What I expected:
- What happened:
- Next experiment:
