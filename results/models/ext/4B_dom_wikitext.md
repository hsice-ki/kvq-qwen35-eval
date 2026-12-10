# Cross-layer KV sharing findings

- **model:** ~/Desktop/models/Qwen3.5-4B-HF
- **window:** 8192 tokens x 6
- **dtype:** bfloat16
- **attention layers:** 8 (model layers [3, 7, 11, 15, 19, 23, 27, 31])
- **torch:** 2.15.0+cu132
- **date:** 2026-12-08 19:09
- **transformers:** 5.27.0

## 1. Damage from sharing K/V as-is (no training)

KL is measured against the normal model on the same text (nats per token, lower is better). Under ~0.01 is usually not noticeable. `KV size` is the cache size relative to the normal BF16 cache.

| config | KV size | KL | KL first 1/4 | KL last 1/4 | top-1 agree | PPL normal | PPL shared |
|---|---|---|---|---|---|---|---|
| none+nvfp4/fp8 | 39.1% | 0.00623 | 0.00387 | 0.00437 | 96.98% | 8.854 | 8.862 |
| none+none:none:fp8:fp8:fp8:nvfp4:nvfp4:nvfp4/nvfp4:fp8:nvfp4:q4_0:nvfp4:nvfp4:nvfp4:fp8 | 43.9% | 0.00400 | 0.00281 | 0.00292 | 97.46% | 8.854 | 8.868 |
| none+none:none:s4fp8:s4fp8:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4fp8:s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 | 43.9% | 0.00390 | 0.00257 | 0.00298 | 97.53% | 8.854 | 8.879 |
| none+fp8:fp8:fp8:nvfp4:fp8:nvfp4:nvfp4:nvfp4/nvfp4:fp8:nvfp4:q4_0:nvfp4:nvfp4:nvfp4:fp8 | 36.3% | 0.00430 | 0.00324 | 0.00359 | 97.26% | 8.854 | 8.871 |
| none+s4fp8:s4fp8:s4fp8:s4nvfp4:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4fp8:s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 | 36.3% | 0.00409 | 0.00319 | 0.00363 | 97.34% | 8.854 | 8.877 |
| none+none:none:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 | 39.8% | 0.00460 | 0.00350 | 0.00387 | 97.21% | 8.854 | 8.884 |

## 2. Observations

- Lowest damage: none+none:none:s4fp8:s4fp8:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4fp8:s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 (KL 0.00390, cache 43.9% of normal).
- Highest damage: none+nvfp4/fp8 (KL 0.00623).
- Plans under 0.01 KL with no training: none+nvfp4/fp8 (39% cache), none+none:none:fp8:fp8:fp8:nvfp4:nvfp4:nvfp4/nvfp4:fp8:nvfp4:q4_0:nvfp4:nvfp4:nvfp4:fp8 (44% cache), none+none:none:s4fp8:s4fp8:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4fp8:s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 (44% cache), none+fp8:fp8:fp8:nvfp4:fp8:nvfp4:nvfp4:nvfp4/nvfp4:fp8:nvfp4:q4_0:nvfp4:nvfp4:nvfp4:fp8 (36% cache), none+s4fp8:s4fp8:s4fp8:s4nvfp4:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4fp8:s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 (36% cache), none+none:none:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 (40% cache)
- Adjacent layers, held-out R^2 of a fitted linear map (K / V): 0->1: 0.14 / 0.05; 1->2: 0.33 / 0.21; 2->3: 0.48 / 0.38; 3->4: 0.72 / 0.47; 4->5: 0.73 / 0.44; 5->6: 0.82 / 0.70; 6->7: 0.76 / 0.41.

## 3. Could a trained map recover it?

For each pair of attention layers (source -> target) a linear map was fitted on the first half of the tokens and scored on the second half. `lin` = R^2 of the fitted map, `as-is` = R^2 when the source is simply copied. K is the value before RoPE (after k_norm); V is the raw v_proj output. The K numbers are an approximation, because in the real cache K is stored after RoPE. Near 1 means the target is predictable from the source; near 0 means it is not; negative as-is means copying is worse than predicting the mean.

| source -> target | K lin | K as-is | V lin | V as-is |
|---|---|---|---|---|
| 0 -> 1 | 0.137 | -1.774 | 0.053 | -1.661 |
| 0 -> 2 | -0.219 | -1.526 | -0.199 | -1.851 |
| 0 -> 3 | -0.252 | -1.445 | -0.189 | -1.312 |
| 0 -> 4 | -0.239 | -1.470 | 0.068 | -0.820 |
| 0 -> 5 | -0.126 | -1.622 | 0.067 | -0.902 |
| 0 -> 6 | 0.058 | -1.752 | 0.090 | -1.036 |
| 0 -> 7 | 0.072 | -1.904 | -0.036 | -6.550 |
| 1 -> 2 | 0.335 | -1.737 | 0.211 | -1.965 |
| 1 -> 3 | 0.161 | -1.626 | 0.080 | -1.414 |
| 1 -> 4 | 0.191 | -1.679 | 0.299 | -0.874 |
| 1 -> 5 | 0.264 | -1.848 | 0.094 | -0.953 |
| 1 -> 6 | 0.345 | -1.970 | -0.004 | -1.075 |
| 1 -> 7 | 0.315 | -2.240 | -0.032 | -6.636 |
| 2 -> 3 | 0.478 | -1.721 | 0.377 | -1.195 |
| 2 -> 4 | 0.451 | -1.768 | 0.365 | -0.756 |
| 2 -> 5 | 0.430 | -1.954 | 0.017 | -0.809 |
| 2 -> 6 | 0.405 | -2.046 | -0.145 | -1.012 |
| 2 -> 7 | 0.325 | -2.305 | -0.136 | -6.588 |
| 3 -> 4 | 0.717 | -1.719 | 0.469 | -0.943 |
| 3 -> 5 | 0.532 | -1.979 | -0.075 | -0.987 |
| 3 -> 6 | 0.464 | -2.060 | -0.240 | -1.098 |
| 3 -> 7 | 0.379 | -2.330 | -0.150 | -6.679 |
| 4 -> 5 | 0.726 | -2.171 | 0.438 | -1.339 |
| 4 -> 6 | 0.655 | -2.237 | 0.328 | -1.281 |
| 4 -> 7 | 0.537 | -2.535 | 0.158 | -6.861 |
| 5 -> 6 | 0.824 | -1.925 | 0.704 | -1.380 |
| 5 -> 7 | 0.672 | -2.139 | 0.265 | -6.953 |
| 6 -> 7 | 0.757 | -2.158 | 0.406 | -8.297 |

## 4. Notes to fill in

- What I expected:
- What happened:
- Next experiment:
