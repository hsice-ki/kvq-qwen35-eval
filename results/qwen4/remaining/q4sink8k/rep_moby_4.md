# Cross-layer KV sharing findings

- **model:** ~/Desktop/models/Qwen4-35B-A3B-FP8
- **window:** 8192 tokens x 1
- **dtype:** float32
- **attention layers:** 10 (model layers [3, 7, 11, 15, 19, 23, 27, 31, 35, 39])
- **torch:** 2.15.0+cu132
- **date:** 2026-12-09 11:20
- **transformers:** 5.27.0

## 1. Damage from sharing K/V as-is (no training)

KL is measured against the normal model on the same text (nats per token, lower is better). Under ~0.01 is usually not noticeable. `KV size` is the cache size relative to the normal BF16 cache.

| config | KV size | KL | KL first 1/4 | KL last 1/4 | top-1 agree | PPL normal | PPL shared |
|---|---|---|---|---|---|---|---|
| none+s4fp8:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0/s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4nvfp4:s4nvfp4:s4q4_0:s4nvfp4:s4q4_0 | 33.5% | 0.00555 | 0.00694 | 0.00545 | 96.40% | 13.729 | 13.761 |
| none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4fp8:s4nvfp4:s4q4_0:s4q4_0:s4mxfp4:s4q4_0 | 30.1% | 0.00710 | 0.00929 | 0.00659 | 96.01% | 13.729 | 13.782 |
| none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4nvfp4:s4nvfp4:s4q4_0:s4mxfp4:s4mxfp4 | 27.7% | 0.00987 | 0.01298 | 0.00918 | 95.10% | 13.729 | 13.793 |
| none+s4nvfp4/s4fp8 | 39.1% | 0.00692 | 0.00905 | 0.00648 | 96.19% | 13.729 | 13.754 |
| none+s4nvfp4/s4nvfp4 | 28.1% | 0.01089 | 0.01457 | 0.01033 | 95.14% | 13.729 | 13.783 |
| none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 | 30.1% | 0.00751 | 0.01007 | 0.00708 | 95.91% | 13.729 | 13.775 |

## 2. Observations

- Lowest damage: none+s4fp8:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0/s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4nvfp4:s4nvfp4:s4q4_0:s4nvfp4:s4q4_0 (KL 0.00555, cache 33.5% of normal).
- Highest damage: none+s4nvfp4/s4nvfp4 (KL 0.01089).
- Plans under 0.01 KL with no training: none+s4fp8:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0/s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4nvfp4:s4nvfp4:s4q4_0:s4nvfp4:s4q4_0 (34% cache), none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4fp8:s4nvfp4:s4q4_0:s4q4_0:s4mxfp4:s4q4_0 (30% cache), none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4nvfp4:s4nvfp4:s4q4_0:s4mxfp4:s4mxfp4 (28% cache), none+s4nvfp4/s4fp8 (39% cache), none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 (30% cache)
- Adjacent layers, held-out R^2 of a fitted linear map (K / V): 0->1: 0.45 / 0.42; 1->2: 0.46 / 0.34; 2->3: 0.54 / 0.45; 3->4: 0.64 / 0.25; 4->5: 0.60 / 0.35; 5->6: 0.50 / 0.23; 6->7: 0.72 / 0.42; 7->8: 0.67 / 0.07; 8->9: 0.48 / 0.19.

## 3. Could a trained map recover it?

For each pair of attention layers (source -> target) a linear map was fitted on the first half of the tokens and scored on the second half. `lin` = R^2 of the fitted map, `as-is` = R^2 when the source is simply copied. K is the value before RoPE (after k_norm); V is the raw v_proj output. The K numbers are an approximation, because in the real cache K is stored after RoPE. Near 1 means the target is predictable from the source; near 0 means it is not; negative as-is means copying is worse than predicting the mean.

| source -> target | K lin | K as-is | V lin | V as-is |
|---|---|---|---|---|
| 0 -> 1 | 0.453 | -1.700 | 0.418 | -2.053 |
| 0 -> 2 | 0.215 | -1.639 | 0.131 | -2.613 |
| 0 -> 3 | 0.143 | -1.286 | 0.070 | -2.451 |
| 0 -> 4 | 0.043 | -1.423 | -0.064 | -3.279 |
| 0 -> 5 | 0.054 | -1.185 | 0.065 | -1.049 |
| 0 -> 6 | 0.276 | -1.141 | 0.309 | -1.339 |
| 0 -> 7 | 0.152 | -1.190 | 0.175 | -0.979 |
| 0 -> 8 | 0.208 | -1.143 | 0.020 | -0.598 |
| 0 -> 9 | 0.266 | -1.120 | 0.146 | -1.206 |
| 1 -> 2 | 0.463 | -1.775 | 0.344 | -2.459 |
| 1 -> 3 | 0.319 | -1.342 | 0.207 | -2.502 |
| 1 -> 4 | 0.187 | -1.553 | 0.068 | -3.151 |
| 1 -> 5 | 0.163 | -1.315 | 0.152 | -1.001 |
| 1 -> 6 | 0.353 | -1.168 | 0.292 | -1.250 |
| 1 -> 7 | 0.247 | -1.201 | 0.213 | -0.950 |
| 1 -> 8 | 0.267 | -1.228 | -0.021 | -0.569 |
| 1 -> 9 | 0.285 | -1.266 | 0.067 | -1.173 |
| 2 -> 3 | 0.536 | -1.377 | 0.448 | -2.727 |
| 2 -> 4 | 0.429 | -1.525 | 0.208 | -3.473 |
| 2 -> 5 | 0.343 | -1.366 | 0.277 | -1.029 |
| 2 -> 6 | 0.352 | -1.172 | 0.160 | -1.444 |
| 2 -> 7 | 0.350 | -1.181 | 0.136 | -1.110 |
| 2 -> 8 | 0.291 | -1.270 | -0.117 | -0.654 |
| 2 -> 9 | 0.207 | -1.340 | -0.053 | -1.263 |
| 3 -> 4 | 0.635 | -1.825 | 0.252 | -4.117 |
| 3 -> 5 | 0.512 | -1.539 | 0.384 | -1.242 |
| 3 -> 6 | 0.451 | -1.385 | 0.144 | -1.724 |
| 3 -> 7 | 0.437 | -1.397 | 0.122 | -1.225 |
| 3 -> 8 | 0.353 | -1.492 | -0.157 | -0.798 |
| 3 -> 9 | 0.253 | -1.443 | -0.084 | -1.225 |
| 4 -> 5 | 0.599 | -1.500 | 0.351 | -0.928 |
| 4 -> 6 | 0.367 | -1.326 | 0.069 | -1.220 |
| 4 -> 7 | 0.438 | -1.421 | 0.128 | -0.890 |
| 4 -> 8 | 0.310 | -1.499 | -0.128 | -0.511 |
| 4 -> 9 | 0.164 | -1.515 | -0.108 | -1.143 |
| 5 -> 6 | 0.498 | -1.420 | 0.227 | -3.808 |
| 5 -> 7 | 0.540 | -1.556 | 0.179 | -2.593 |
| 5 -> 8 | 0.396 | -1.550 | -0.144 | -1.802 |
| 5 -> 9 | 0.235 | -1.605 | -0.057 | -2.322 |
| 6 -> 7 | 0.722 | -1.587 | 0.423 | -1.106 |
| 6 -> 8 | 0.654 | -1.575 | 0.335 | -0.705 |
| 6 -> 9 | 0.493 | -1.694 | 0.291 | -1.233 |
| 7 -> 8 | 0.674 | -1.634 | 0.073 | -1.032 |
| 7 -> 9 | 0.423 | -1.604 | 0.100 | -1.564 |
| 8 -> 9 | 0.483 | -1.536 | 0.192 | -1.651 |

## 4. Notes to fill in

- What I expected:
- What happened:
- Next experiment:
