# Cross-layer KV sharing findings

- **model:** ~/Desktop/models/Qwen4-35B-A3B-FP8
- **window:** 8192 tokens x 1
- **dtype:** float32
- **attention layers:** 10 (model layers [3, 7, 11, 15, 19, 23, 27, 31, 35, 39])
- **torch:** 2.15.0+cu132
- **date:** 2026-12-09 16:25
- **transformers:** 5.27.0

## 1. Damage from sharing K/V as-is (no training)

KL is measured against the normal model on the same text (nats per token, lower is better). Under ~0.01 is usually not noticeable. `KV size` is the cache size relative to the normal BF16 cache.

| config | KV size | KL | KL first 1/4 | KL last 1/4 | top-1 agree | PPL normal | PPL shared |
|---|---|---|---|---|---|---|---|
| none | 100.0% | 0.00035 | 0.00000 | 0.00082 | 99.40% | 5.818 | 5.820 |
| none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 | 30.1% | 0.01212 | 0.01061 | 0.01170 | 95.48% | 5.818 | 5.856 |
| none+q4_0:mxfp4:q4_0:q4_0:q4_0:q4_0:mxfp4:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:q4_0:nvfp4:nvfp4:q4_0:mxfp4:mxfp4 | 27.7% | 0.01687 | 0.01468 | 0.01626 | 94.69% | 5.818 | 5.851 |

## 2. Observations

- WARNING: the 'none' plan gave KL 0.000353, which should be 0. Something is nondeterministic or the hooks changed the model; do not trust the other rows.
- Lowest damage: none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 (KL 0.01212, cache 30.1% of normal).
- Highest damage: none+q4_0:mxfp4:q4_0:q4_0:q4_0:q4_0:mxfp4:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:q4_0:nvfp4:nvfp4:q4_0:mxfp4:mxfp4 (KL 0.01687).
- Plans under 0.01 KL with no training: none.
- Adjacent layers, held-out R^2 of a fitted linear map (K / V): 0->1: 0.47 / 0.45; 1->2: 0.50 / 0.38; 2->3: 0.57 / 0.49; 3->4: 0.65 / 0.31; 4->5: 0.62 / 0.40; 5->6: 0.52 / 0.26; 6->7: 0.73 / 0.45; 7->8: 0.67 / 0.12; 8->9: 0.41 / 0.14.

## 3. Could a trained map recover it?

For each pair of attention layers (source -> target) a linear map was fitted on the first half of the tokens and scored on the second half. `lin` = R^2 of the fitted map, `as-is` = R^2 when the source is simply copied. K is the value before RoPE (after k_norm); V is the raw v_proj output. The K numbers are an approximation, because in the real cache K is stored after RoPE. Near 1 means the target is predictable from the source; near 0 means it is not; negative as-is means copying is worse than predicting the mean.

| source -> target | K lin | K as-is | V lin | V as-is |
|---|---|---|---|---|
| 0 -> 1 | 0.467 | -1.802 | 0.449 | -2.122 |
| 0 -> 2 | 0.235 | -1.787 | 0.177 | -2.684 |
| 0 -> 3 | 0.185 | -1.381 | 0.120 | -2.473 |
| 0 -> 4 | 0.089 | -1.595 | -0.014 | -3.169 |
| 0 -> 5 | 0.094 | -1.277 | 0.121 | -1.042 |
| 0 -> 6 | 0.305 | -1.177 | 0.352 | -1.366 |
| 0 -> 7 | 0.188 | -1.266 | 0.215 | -0.960 |
| 0 -> 8 | 0.224 | -1.223 | 0.054 | -0.613 |
| 0 -> 9 | 0.213 | -1.110 | 0.099 | -1.098 |
| 1 -> 2 | 0.496 | -1.934 | 0.380 | -2.518 |
| 1 -> 3 | 0.372 | -1.459 | 0.259 | -2.517 |
| 1 -> 4 | 0.259 | -1.727 | 0.126 | -2.984 |
| 1 -> 5 | 0.229 | -1.416 | 0.212 | -1.004 |
| 1 -> 6 | 0.404 | -1.216 | 0.332 | -1.273 |
| 1 -> 7 | 0.307 | -1.274 | 0.259 | -0.933 |
| 1 -> 8 | 0.301 | -1.284 | 0.015 | -0.578 |
| 1 -> 9 | 0.245 | -1.255 | 0.036 | -1.064 |
| 2 -> 3 | 0.569 | -1.491 | 0.494 | -2.756 |
| 2 -> 4 | 0.473 | -1.673 | 0.266 | -3.331 |
| 2 -> 5 | 0.388 | -1.455 | 0.331 | -1.035 |
| 2 -> 6 | 0.396 | -1.258 | 0.206 | -1.456 |
| 2 -> 7 | 0.397 | -1.268 | 0.188 | -1.088 |
| 2 -> 8 | 0.318 | -1.326 | -0.072 | -0.678 |
| 2 -> 9 | 0.184 | -1.288 | -0.053 | -1.159 |
| 3 -> 4 | 0.650 | -2.019 | 0.311 | -3.967 |
| 3 -> 5 | 0.533 | -1.640 | 0.436 | -1.224 |
| 3 -> 6 | 0.490 | -1.457 | 0.188 | -1.772 |
| 3 -> 7 | 0.471 | -1.505 | 0.168 | -1.201 |
| 3 -> 8 | 0.376 | -1.595 | -0.118 | -0.818 |
| 3 -> 9 | 0.221 | -1.420 | -0.080 | -1.107 |
| 4 -> 5 | 0.622 | -1.598 | 0.398 | -0.923 |
| 4 -> 6 | 0.406 | -1.376 | 0.100 | -1.246 |
| 4 -> 7 | 0.473 | -1.508 | 0.171 | -0.884 |
| 4 -> 8 | 0.335 | -1.539 | -0.092 | -0.525 |
| 4 -> 9 | 0.152 | -1.505 | -0.099 | -1.046 |
| 5 -> 6 | 0.524 | -1.503 | 0.256 | -3.929 |
| 5 -> 7 | 0.563 | -1.636 | 0.209 | -2.599 |
| 5 -> 8 | 0.404 | -1.641 | -0.117 | -1.886 |
| 5 -> 9 | 0.196 | -1.577 | -0.073 | -2.159 |
| 6 -> 7 | 0.731 | -1.676 | 0.452 | -1.094 |
| 6 -> 8 | 0.645 | -1.633 | 0.360 | -0.721 |
| 6 -> 9 | 0.406 | -1.680 | 0.212 | -1.119 |
| 7 -> 8 | 0.671 | -1.726 | 0.116 | -1.080 |
| 7 -> 9 | 0.356 | -1.572 | 0.068 | -1.432 |
| 8 -> 9 | 0.405 | -1.556 | 0.135 | -1.483 |

## 4. Notes to fill in

- What I expected:
- What happened:
- Next experiment:
