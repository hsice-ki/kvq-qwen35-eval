# Cross-layer KV sharing findings

- **model:** ~/Desktop/models/Qwen4-35B-A3B-FP8
- **window:** 8192 tokens x 1
- **dtype:** float32
- **attention layers:** 10 (model layers [3, 7, 11, 15, 19, 23, 27, 31, 35, 39])
- **torch:** 2.15.0+cu132
- **date:** 2026-12-09 15:46
- **transformers:** 5.27.0

## 1. Damage from sharing K/V as-is (no training)

KL is measured against the normal model on the same text (nats per token, lower is better). Under ~0.01 is usually not noticeable. `KV size` is the cache size relative to the normal BF16 cache.

| config | KV size | KL | KL first 1/4 | KL last 1/4 | top-1 agree | PPL normal | PPL shared |
|---|---|---|---|---|---|---|---|
| none | 100.0% | 0.00017 | 0.00000 | 0.00043 | 99.54% | 4.987 | 4.986 |
| none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 | 30.1% | 0.01138 | 0.01245 | 0.01266 | 95.96% | 4.987 | 5.005 |
| none+q4_0:mxfp4:q4_0:q4_0:q4_0:q4_0:mxfp4:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:q4_0:nvfp4:nvfp4:q4_0:mxfp4:mxfp4 | 27.7% | 0.01596 | 0.01774 | 0.01760 | 94.96% | 4.987 | 5.034 |

## 2. Observations

- WARNING: the 'none' plan gave KL 0.000167, which should be 0. Something is nondeterministic or the hooks changed the model; do not trust the other rows.
- Lowest damage: none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 (KL 0.01138, cache 30.1% of normal).
- Highest damage: none+q4_0:mxfp4:q4_0:q4_0:q4_0:q4_0:mxfp4:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:q4_0:nvfp4:nvfp4:q4_0:mxfp4:mxfp4 (KL 0.01596).
- Plans under 0.01 KL with no training: none.
- Adjacent layers, held-out R^2 of a fitted linear map (K / V): 0->1: 0.38 / 0.37; 1->2: 0.37 / 0.26; 2->3: 0.43 / 0.39; 3->4: 0.57 / 0.21; 4->5: 0.55 / 0.30; 5->6: 0.45 / 0.18; 6->7: 0.69 / 0.37; 7->8: 0.63 / 0.00; 8->9: 0.36 / 0.08.

## 3. Could a trained map recover it?

For each pair of attention layers (source -> target) a linear map was fitted on the first half of the tokens and scored on the second half. `lin` = R^2 of the fitted map, `as-is` = R^2 when the source is simply copied. K is the value before RoPE (after k_norm); V is the raw v_proj output. The K numbers are an approximation, because in the real cache K is stored after RoPE. Near 1 means the target is predictable from the source; near 0 means it is not; negative as-is means copying is worse than predicting the mean.

| source -> target | K lin | K as-is | V lin | V as-is |
|---|---|---|---|---|
| 0 -> 1 | 0.383 | -1.724 | 0.373 | -2.090 |
| 0 -> 2 | 0.092 | -1.680 | 0.055 | -2.623 |
| 0 -> 3 | -0.010 | -1.339 | -0.004 | -2.502 |
| 0 -> 4 | -0.164 | -1.521 | -0.108 | -3.288 |
| 0 -> 5 | -0.103 | -1.231 | 0.034 | -1.075 |
| 0 -> 6 | 0.195 | -1.183 | 0.289 | -1.325 |
| 0 -> 7 | 0.033 | -1.258 | 0.137 | -0.983 |
| 0 -> 8 | 0.113 | -1.194 | -0.032 | -0.643 |
| 0 -> 9 | 0.139 | -1.105 | 0.040 | -1.124 |
| 1 -> 2 | 0.368 | -1.794 | 0.257 | -2.500 |
| 1 -> 3 | 0.172 | -1.384 | 0.120 | -2.541 |
| 1 -> 4 | 0.003 | -1.621 | 0.024 | -3.199 |
| 1 -> 5 | 0.012 | -1.401 | 0.110 | -1.038 |
| 1 -> 6 | 0.267 | -1.216 | 0.247 | -1.257 |
| 1 -> 7 | 0.128 | -1.265 | 0.161 | -0.974 |
| 1 -> 8 | 0.153 | -1.279 | -0.100 | -0.617 |
| 1 -> 9 | 0.138 | -1.258 | -0.048 | -1.088 |
| 2 -> 3 | 0.432 | -1.432 | 0.390 | -2.818 |
| 2 -> 4 | 0.288 | -1.604 | 0.155 | -3.601 |
| 2 -> 5 | 0.218 | -1.391 | 0.248 | -1.065 |
| 2 -> 6 | 0.269 | -1.235 | 0.102 | -1.468 |
| 2 -> 7 | 0.254 | -1.257 | 0.071 | -1.127 |
| 2 -> 8 | 0.188 | -1.347 | -0.200 | -0.715 |
| 2 -> 9 | 0.078 | -1.302 | -0.151 | -1.193 |
| 3 -> 4 | 0.574 | -1.920 | 0.207 | -4.189 |
| 3 -> 5 | 0.451 | -1.645 | 0.367 | -1.279 |
| 3 -> 6 | 0.409 | -1.424 | 0.095 | -1.706 |
| 3 -> 7 | 0.380 | -1.491 | 0.062 | -1.225 |
| 3 -> 8 | 0.285 | -1.568 | -0.231 | -0.864 |
| 3 -> 9 | 0.129 | -1.450 | -0.168 | -1.138 |
| 4 -> 5 | 0.553 | -1.574 | 0.302 | -0.964 |
| 4 -> 6 | 0.311 | -1.396 | -0.009 | -1.227 |
| 4 -> 7 | 0.382 | -1.513 | 0.053 | -0.889 |
| 4 -> 8 | 0.241 | -1.550 | -0.225 | -0.558 |
| 4 -> 9 | 0.054 | -1.497 | -0.206 | -1.094 |
| 5 -> 6 | 0.453 | -1.507 | 0.184 | -3.778 |
| 5 -> 7 | 0.484 | -1.627 | 0.125 | -2.590 |
| 5 -> 8 | 0.326 | -1.591 | -0.216 | -1.953 |
| 5 -> 9 | 0.105 | -1.558 | -0.150 | -2.201 |
| 6 -> 7 | 0.685 | -1.678 | 0.367 | -1.112 |
| 6 -> 8 | 0.605 | -1.628 | 0.274 | -0.764 |
| 6 -> 9 | 0.347 | -1.645 | 0.152 | -1.163 |
| 7 -> 8 | 0.634 | -1.727 | 0.001 | -1.103 |
| 7 -> 9 | 0.295 | -1.570 | -0.013 | -1.426 |
| 8 -> 9 | 0.356 | -1.553 | 0.077 | -1.483 |

## 4. Notes to fill in

- What I expected:
- What happened:
- Next experiment:
