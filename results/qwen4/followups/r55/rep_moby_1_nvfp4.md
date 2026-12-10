# Cross-layer KV sharing findings

- **model:** ~/Desktop/models/Qwen4-35B-A3B-FP8
- **window:** 8192 tokens x 1
- **dtype:** float32
- **attention layers:** 10 (model layers [3, 7, 11, 15, 19, 23, 27, 31, 35, 39])
- **torch:** 2.15.0+cu132
- **date:** 2026-12-09 15:38
- **transformers:** 5.27.0

## 1. Damage from sharing K/V as-is (no training)

KL is measured against the normal model on the same text (nats per token, lower is better). Under ~0.01 is usually not noticeable. `KV size` is the cache size relative to the normal BF16 cache.

| config | KV size | KL | KL first 1/4 | KL last 1/4 | top-1 agree | PPL normal | PPL shared |
|---|---|---|---|---|---|---|---|
| none | 100.0% | 0.00016 | 0.00000 | 0.00041 | 99.56% | 3.501 | 3.502 |
| none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 | 30.1% | 0.00903 | 0.00788 | 0.00954 | 96.75% | 3.501 | 3.525 |
| none+q4_0:mxfp4:q4_0:q4_0:q4_0:q4_0:mxfp4:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:q4_0:nvfp4:nvfp4:q4_0:mxfp4:mxfp4 | 27.7% | 0.01280 | 0.01084 | 0.01343 | 96.53% | 3.501 | 3.526 |

## 2. Observations

- WARNING: the 'none' plan gave KL 0.000160, which should be 0. Something is nondeterministic or the hooks changed the model; do not trust the other rows.
- Lowest damage: none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 (KL 0.00903, cache 30.1% of normal).
- Highest damage: none+q4_0:mxfp4:q4_0:q4_0:q4_0:q4_0:mxfp4:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:q4_0:nvfp4:nvfp4:q4_0:mxfp4:mxfp4 (KL 0.01280).
- Plans under 0.01 KL with no training: none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 (30% cache)
- Adjacent layers, held-out R^2 of a fitted linear map (K / V): 0->1: 0.45 / 0.42; 1->2: 0.48 / 0.36; 2->3: 0.56 / 0.48; 3->4: 0.65 / 0.27; 4->5: 0.61 / 0.37; 5->6: 0.51 / 0.23; 6->7: 0.72 / 0.41; 7->8: 0.66 / 0.06; 8->9: 0.39 / 0.11.

## 3. Could a trained map recover it?

For each pair of attention layers (source -> target) a linear map was fitted on the first half of the tokens and scored on the second half. `lin` = R^2 of the fitted map, `as-is` = R^2 when the source is simply copied. K is the value before RoPE (after k_norm); V is the raw v_proj output. The K numbers are an approximation, because in the real cache K is stored after RoPE. Near 1 means the target is predictable from the source; near 0 means it is not; negative as-is means copying is worse than predicting the mean.

| source -> target | K lin | K as-is | V lin | V as-is |
|---|---|---|---|---|
| 0 -> 1 | 0.452 | -1.748 | 0.423 | -2.090 |
| 0 -> 2 | 0.220 | -1.713 | 0.146 | -2.641 |
| 0 -> 3 | 0.154 | -1.282 | 0.082 | -2.519 |
| 0 -> 4 | 0.048 | -1.456 | -0.057 | -3.286 |
| 0 -> 5 | 0.064 | -1.171 | 0.090 | -1.080 |
| 0 -> 6 | 0.286 | -1.139 | 0.329 | -1.355 |
| 0 -> 7 | 0.158 | -1.201 | 0.177 | -0.983 |
| 0 -> 8 | 0.195 | -1.158 | 0.011 | -0.658 |
| 0 -> 9 | 0.203 | -1.066 | 0.069 | -1.147 |
| 1 -> 2 | 0.478 | -1.824 | 0.355 | -2.465 |
| 1 -> 3 | 0.350 | -1.346 | 0.226 | -2.534 |
| 1 -> 4 | 0.236 | -1.574 | 0.081 | -3.146 |
| 1 -> 5 | 0.212 | -1.347 | 0.183 | -1.023 |
| 1 -> 6 | 0.389 | -1.145 | 0.308 | -1.252 |
| 1 -> 7 | 0.283 | -1.209 | 0.216 | -0.960 |
| 1 -> 8 | 0.277 | -1.241 | -0.028 | -0.621 |
| 1 -> 9 | 0.232 | -1.220 | 0.007 | -1.102 |
| 2 -> 3 | 0.564 | -1.372 | 0.475 | -2.837 |
| 2 -> 4 | 0.470 | -1.575 | 0.229 | -3.576 |
| 2 -> 5 | 0.387 | -1.356 | 0.315 | -1.061 |
| 2 -> 6 | 0.384 | -1.167 | 0.170 | -1.486 |
| 2 -> 7 | 0.383 | -1.219 | 0.144 | -1.122 |
| 2 -> 8 | 0.303 | -1.287 | -0.127 | -0.730 |
| 2 -> 9 | 0.170 | -1.280 | -0.089 | -1.201 |
| 3 -> 4 | 0.650 | -1.842 | 0.274 | -4.190 |
| 3 -> 5 | 0.533 | -1.553 | 0.423 | -1.276 |
| 3 -> 6 | 0.477 | -1.378 | 0.157 | -1.731 |
| 3 -> 7 | 0.457 | -1.415 | 0.125 | -1.215 |
| 3 -> 8 | 0.358 | -1.527 | -0.167 | -0.882 |
| 3 -> 9 | 0.203 | -1.407 | -0.118 | -1.153 |
| 4 -> 5 | 0.614 | -1.465 | 0.375 | -0.943 |
| 4 -> 6 | 0.381 | -1.328 | 0.075 | -1.229 |
| 4 -> 7 | 0.450 | -1.442 | 0.137 | -0.883 |
| 4 -> 8 | 0.310 | -1.468 | -0.132 | -0.563 |
| 4 -> 9 | 0.121 | -1.441 | -0.126 | -1.096 |
| 5 -> 6 | 0.514 | -1.433 | 0.233 | -3.806 |
| 5 -> 7 | 0.549 | -1.536 | 0.177 | -2.577 |
| 5 -> 8 | 0.389 | -1.532 | -0.154 | -1.967 |
| 5 -> 9 | 0.177 | -1.490 | -0.099 | -2.213 |
| 6 -> 7 | 0.719 | -1.584 | 0.409 | -1.097 |
| 6 -> 8 | 0.639 | -1.579 | 0.330 | -0.772 |
| 6 -> 9 | 0.397 | -1.604 | 0.185 | -1.176 |
| 7 -> 8 | 0.663 | -1.662 | 0.065 | -1.126 |
| 7 -> 9 | 0.340 | -1.519 | 0.035 | -1.451 |
| 8 -> 9 | 0.394 | -1.489 | 0.114 | -1.498 |

## 4. Notes to fill in

- What I expected:
- What happened:
- Next experiment:
