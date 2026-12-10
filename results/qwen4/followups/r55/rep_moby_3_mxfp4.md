# Cross-layer KV sharing findings

- **model:** ~/Desktop/models/Qwen4-35B-A3B-FP8
- **window:** 8192 tokens x 1
- **dtype:** float32
- **attention layers:** 10 (model layers [3, 7, 11, 15, 19, 23, 27, 31, 35, 39])
- **torch:** 2.15.0+cu132
- **date:** 2026-12-09 16:03
- **transformers:** 5.27.0

## 1. Damage from sharing K/V as-is (no training)

KL is measured against the normal model on the same text (nats per token, lower is better). Under ~0.01 is usually not noticeable. `KV size` is the cache size relative to the normal BF16 cache.

| config | KV size | KL | KL first 1/4 | KL last 1/4 | top-1 agree | PPL normal | PPL shared |
|---|---|---|---|---|---|---|---|
| none | 100.0% | 0.00031 | 0.00000 | 0.00078 | 99.45% | 5.617 | 5.617 |
| none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 | 30.1% | 0.01180 | 0.01108 | 0.01257 | 95.53% | 5.617 | 5.640 |
| none+q4_0:mxfp4:q4_0:q4_0:q4_0:q4_0:mxfp4:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:q4_0:nvfp4:nvfp4:q4_0:mxfp4:mxfp4 | 27.7% | 0.01580 | 0.01465 | 0.01643 | 94.68% | 5.617 | 5.635 |

## 2. Observations

- WARNING: the 'none' plan gave KL 0.000309, which should be 0. Something is nondeterministic or the hooks changed the model; do not trust the other rows.
- Lowest damage: none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 (KL 0.01180, cache 30.1% of normal).
- Highest damage: none+q4_0:mxfp4:q4_0:q4_0:q4_0:q4_0:mxfp4:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:q4_0:nvfp4:nvfp4:q4_0:mxfp4:mxfp4 (KL 0.01580).
- Plans under 0.01 KL with no training: none.
- Adjacent layers, held-out R^2 of a fitted linear map (K / V): 0->1: 0.45 / 0.43; 1->2: 0.48 / 0.36; 2->3: 0.55 / 0.47; 3->4: 0.63 / 0.30; 4->5: 0.61 / 0.38; 5->6: 0.51 / 0.24; 6->7: 0.72 / 0.44; 7->8: 0.67 / 0.09; 8->9: 0.40 / 0.13.

## 3. Could a trained map recover it?

For each pair of attention layers (source -> target) a linear map was fitted on the first half of the tokens and scored on the second half. `lin` = R^2 of the fitted map, `as-is` = R^2 when the source is simply copied. K is the value before RoPE (after k_norm); V is the raw v_proj output. The K numbers are an approximation, because in the real cache K is stored after RoPE. Near 1 means the target is predictable from the source; near 0 means it is not; negative as-is means copying is worse than predicting the mean.

| source -> target | K lin | K as-is | V lin | V as-is |
|---|---|---|---|---|
| 0 -> 1 | 0.453 | -1.785 | 0.435 | -2.124 |
| 0 -> 2 | 0.211 | -1.720 | 0.154 | -2.674 |
| 0 -> 3 | 0.142 | -1.385 | 0.095 | -2.491 |
| 0 -> 4 | 0.034 | -1.573 | -0.033 | -3.191 |
| 0 -> 5 | 0.058 | -1.266 | 0.098 | -1.049 |
| 0 -> 6 | 0.285 | -1.146 | 0.337 | -1.358 |
| 0 -> 7 | 0.158 | -1.257 | 0.202 | -0.969 |
| 0 -> 8 | 0.203 | -1.213 | 0.033 | -0.632 |
| 0 -> 9 | 0.204 | -1.087 | 0.093 | -1.100 |
| 1 -> 2 | 0.476 | -1.863 | 0.361 | -2.499 |
| 1 -> 3 | 0.341 | -1.442 | 0.238 | -2.530 |
| 1 -> 4 | 0.229 | -1.713 | 0.111 | -3.048 |
| 1 -> 5 | 0.207 | -1.404 | 0.195 | -1.015 |
| 1 -> 6 | 0.388 | -1.204 | 0.320 | -1.269 |
| 1 -> 7 | 0.289 | -1.260 | 0.246 | -0.938 |
| 1 -> 8 | 0.284 | -1.275 | -0.003 | -0.597 |
| 1 -> 9 | 0.235 | -1.235 | 0.027 | -1.066 |
| 2 -> 3 | 0.546 | -1.467 | 0.471 | -2.780 |
| 2 -> 4 | 0.452 | -1.655 | 0.248 | -3.407 |
| 2 -> 5 | 0.374 | -1.434 | 0.310 | -1.045 |
| 2 -> 6 | 0.377 | -1.233 | 0.184 | -1.452 |
| 2 -> 7 | 0.380 | -1.262 | 0.172 | -1.092 |
| 2 -> 8 | 0.304 | -1.327 | -0.097 | -0.698 |
| 2 -> 9 | 0.174 | -1.267 | -0.061 | -1.159 |
| 3 -> 4 | 0.635 | -2.009 | 0.296 | -4.056 |
| 3 -> 5 | 0.520 | -1.649 | 0.421 | -1.224 |
| 3 -> 6 | 0.475 | -1.427 | 0.173 | -1.780 |
| 3 -> 7 | 0.453 | -1.497 | 0.154 | -1.208 |
| 3 -> 8 | 0.361 | -1.579 | -0.135 | -0.844 |
| 3 -> 9 | 0.214 | -1.409 | -0.088 | -1.111 |
| 4 -> 5 | 0.610 | -1.596 | 0.382 | -0.926 |
| 4 -> 6 | 0.386 | -1.342 | 0.090 | -1.231 |
| 4 -> 7 | 0.452 | -1.499 | 0.158 | -0.872 |
| 4 -> 8 | 0.318 | -1.543 | -0.107 | -0.535 |
| 4 -> 9 | 0.140 | -1.487 | -0.103 | -1.042 |
| 5 -> 6 | 0.508 | -1.479 | 0.238 | -3.916 |
| 5 -> 7 | 0.546 | -1.623 | 0.196 | -2.605 |
| 5 -> 8 | 0.390 | -1.648 | -0.138 | -1.945 |
| 5 -> 9 | 0.186 | -1.558 | -0.078 | -2.163 |
| 6 -> 7 | 0.723 | -1.645 | 0.442 | -1.103 |
| 6 -> 8 | 0.640 | -1.632 | 0.346 | -0.744 |
| 6 -> 9 | 0.403 | -1.655 | 0.208 | -1.119 |
| 7 -> 8 | 0.665 | -1.725 | 0.092 | -1.104 |
| 7 -> 9 | 0.350 | -1.555 | 0.057 | -1.428 |
| 8 -> 9 | 0.400 | -1.536 | 0.135 | -1.461 |

## 4. Notes to fill in

- What I expected:
- What happened:
- Next experiment:
