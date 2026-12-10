# Cross-layer KV sharing findings

- **model:** ~/Desktop/models/Qwen4-35B-A3B-FP8
- **window:** 8192 tokens x 1
- **dtype:** float32
- **attention layers:** 10 (model layers [3, 7, 11, 15, 19, 23, 27, 31, 35, 39])
- **torch:** 2.15.0+cu132
- **date:** 2026-12-09 11:29
- **transformers:** 5.27.0

## 1. Damage from sharing K/V as-is (no training)

KL is measured against the normal model on the same text (nats per token, lower is better). Under ~0.01 is usually not noticeable. `KV size` is the cache size relative to the normal BF16 cache.

| config | KV size | KL | KL first 1/4 | KL last 1/4 | top-1 agree | PPL normal | PPL shared |
|---|---|---|---|---|---|---|---|
| none+s4fp8:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0/s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4nvfp4:s4nvfp4:s4q4_0:s4nvfp4:s4q4_0 | 33.5% | 0.00021 | 0.00063 | 0.00001 | 99.96% | 1.029 | 1.029 |
| none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4fp8:s4nvfp4:s4q4_0:s4q4_0:s4mxfp4:s4q4_0 | 30.1% | 0.00023 | 0.00071 | 0.00009 | 99.90% | 1.029 | 1.029 |
| none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4nvfp4:s4nvfp4:s4q4_0:s4mxfp4:s4mxfp4 | 27.7% | 0.00027 | 0.00072 | 0.00017 | 99.93% | 1.029 | 1.029 |
| none+s4nvfp4/s4fp8 | 39.1% | 0.00016 | 0.00031 | 0.00021 | 99.95% | 1.029 | 1.029 |
| none+s4nvfp4/s4nvfp4 | 28.1% | 0.00030 | 0.00064 | 0.00002 | 99.94% | 1.029 | 1.029 |
| none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 | 30.1% | 0.00017 | 0.00050 | 0.00002 | 99.93% | 1.029 | 1.028 |

## 2. Observations

- Lowest damage: none+s4nvfp4/s4fp8 (KL 0.00016, cache 39.1% of normal).
- Highest damage: none+s4nvfp4/s4nvfp4 (KL 0.00030).
- Plans under 0.01 KL with no training: none+s4fp8:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0/s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4nvfp4:s4nvfp4:s4q4_0:s4nvfp4:s4q4_0 (34% cache), none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4fp8:s4nvfp4:s4q4_0:s4q4_0:s4mxfp4:s4q4_0 (30% cache), none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4nvfp4:s4nvfp4:s4q4_0:s4mxfp4:s4mxfp4 (28% cache), none+s4nvfp4/s4fp8 (39% cache), none+s4nvfp4/s4nvfp4 (28% cache), none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 (30% cache)
- Adjacent layers, held-out R^2 of a fitted linear map (K / V): 0->1: 0.47 / 0.52; 1->2: 0.51 / 0.38; 2->3: 0.48 / 0.37; 3->4: 0.59 / 0.25; 4->5: 0.67 / 0.46; 5->6: 0.60 / 0.26; 6->7: 0.85 / 0.56; 7->8: 0.80 / 0.37; 8->9: 0.56 / 0.44.

## 3. Could a trained map recover it?

For each pair of attention layers (source -> target) a linear map was fitted on the first half of the tokens and scored on the second half. `lin` = R^2 of the fitted map, `as-is` = R^2 when the source is simply copied. K is the value before RoPE (after k_norm); V is the raw v_proj output. The K numbers are an approximation, because in the real cache K is stored after RoPE. Near 1 means the target is predictable from the source; near 0 means it is not; negative as-is means copying is worse than predicting the mean.

| source -> target | K lin | K as-is | V lin | V as-is |
|---|---|---|---|---|
| 0 -> 1 | 0.473 | -2.292 | 0.520 | -2.729 |
| 0 -> 2 | 0.226 | -2.021 | 0.059 | -3.207 |
| 0 -> 3 | 0.084 | -1.576 | -0.036 | -3.383 |
| 0 -> 4 | -0.010 | -1.488 | -0.109 | -4.910 |
| 0 -> 5 | 0.005 | -1.428 | -0.019 | -1.062 |
| 0 -> 6 | 0.138 | -1.408 | 0.243 | -1.528 |
| 0 -> 7 | 0.062 | -1.481 | 0.135 | -1.061 |
| 0 -> 8 | 0.133 | -1.580 | 0.227 | -0.885 |
| 0 -> 9 | 0.383 | -1.619 | 0.386 | -1.389 |
| 1 -> 2 | 0.506 | -2.078 | 0.379 | -2.581 |
| 1 -> 3 | 0.263 | -1.690 | 0.132 | -2.954 |
| 1 -> 4 | 0.162 | -1.601 | 0.029 | -4.050 |
| 1 -> 5 | 0.134 | -1.501 | 0.059 | -0.925 |
| 1 -> 6 | 0.246 | -1.392 | 0.239 | -1.230 |
| 1 -> 7 | 0.189 | -1.449 | 0.191 | -0.898 |
| 1 -> 8 | 0.220 | -1.608 | 0.210 | -0.692 |
| 1 -> 9 | 0.413 | -1.670 | 0.338 | -1.251 |
| 2 -> 3 | 0.485 | -1.689 | 0.375 | -3.521 |
| 2 -> 4 | 0.346 | -1.626 | 0.119 | -4.493 |
| 2 -> 5 | 0.274 | -1.572 | 0.156 | -0.961 |
| 2 -> 6 | 0.329 | -1.510 | 0.185 | -1.464 |
| 2 -> 7 | 0.310 | -1.429 | 0.152 | -1.082 |
| 2 -> 8 | 0.306 | -1.704 | 0.100 | -0.840 |
| 2 -> 9 | 0.355 | -1.699 | 0.187 | -1.397 |
| 3 -> 4 | 0.594 | -1.886 | 0.250 | -5.480 |
| 3 -> 5 | 0.494 | -1.720 | 0.323 | -1.098 |
| 3 -> 6 | 0.480 | -1.660 | 0.207 | -1.795 |
| 3 -> 7 | 0.469 | -1.612 | 0.161 | -1.230 |
| 3 -> 8 | 0.425 | -1.911 | 0.032 | -1.082 |
| 3 -> 9 | 0.359 | -1.875 | 0.123 | -1.334 |
| 4 -> 5 | 0.671 | -1.773 | 0.464 | -0.902 |
| 4 -> 6 | 0.501 | -1.680 | 0.214 | -1.259 |
| 4 -> 7 | 0.550 | -1.709 | 0.232 | -0.868 |
| 4 -> 8 | 0.461 | -1.894 | 0.071 | -0.663 |
| 4 -> 9 | 0.265 | -1.939 | 0.089 | -1.259 |
| 5 -> 6 | 0.604 | -1.733 | 0.260 | -5.424 |
| 5 -> 7 | 0.648 | -1.693 | 0.223 | -3.599 |
| 5 -> 8 | 0.541 | -1.923 | -0.041 | -3.431 |
| 5 -> 9 | 0.297 | -1.950 | 0.035 | -3.095 |
| 6 -> 7 | 0.848 | -1.863 | 0.564 | -1.253 |
| 6 -> 8 | 0.803 | -2.059 | 0.547 | -1.064 |
| 6 -> 9 | 0.568 | -2.022 | 0.474 | -1.426 |
| 7 -> 8 | 0.804 | -2.136 | 0.369 | -1.502 |
| 7 -> 9 | 0.471 | -1.959 | 0.308 | -1.733 |
| 8 -> 9 | 0.559 | -1.994 | 0.438 | -1.605 |

## 4. Notes to fill in

- What I expected:
- What happened:
- Next experiment:
