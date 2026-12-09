# Cross-layer KV sharing findings

- **model:** ~/Desktop/models/Qwen3.5-4B-HF
- **window:** 8192 tokens x 6
- **dtype:** bfloat16
- **attention layers:** 8 (model layers [3, 7, 11, 15, 19, 23, 27, 31])
- **torch:** 2.15.0+cu132
- **date:** 2026-12-08 20:31
- **transformers:** 5.27.0

## 1. Damage from sharing K/V as-is (no training)

KL is measured against the normal model on the same text (nats per token, lower is better). Under ~0.01 is usually not noticeable. `KV size` is the cache size relative to the normal BF16 cache.

| config | KV size | KL | KL first 1/4 | KL last 1/4 | top-1 agree | PPL normal | PPL shared |
|---|---|---|---|---|---|---|---|
| none+nvfp4/fp8 | 39.1% | 0.00236 | 0.00220 | 0.00235 | 98.74% | 2.339 | 2.341 |
| none+none:none:fp8:fp8:fp8:nvfp4:nvfp4:nvfp4/nvfp4:fp8:nvfp4:q4_0:nvfp4:nvfp4:nvfp4:fp8 | 43.9% | 0.00160 | 0.00154 | 0.00181 | 98.93% | 2.339 | 2.342 |
| none+none:none:s4fp8:s4fp8:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4fp8:s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 | 43.9% | 0.00159 | 0.00147 | 0.00173 | 98.96% | 2.339 | 2.341 |
| none+fp8:fp8:fp8:nvfp4:fp8:nvfp4:nvfp4:nvfp4/nvfp4:fp8:nvfp4:q4_0:nvfp4:nvfp4:nvfp4:fp8 | 36.3% | 0.00179 | 0.00178 | 0.00172 | 98.85% | 2.339 | 2.342 |
| none+s4fp8:s4fp8:s4fp8:s4nvfp4:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4fp8:s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 | 36.3% | 0.00175 | 0.00171 | 0.00167 | 98.88% | 2.339 | 2.342 |
| none+none:none:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 | 39.8% | 0.00227 | 0.00185 | 0.00206 | 98.75% | 2.339 | 2.342 |

## 2. Observations

- Lowest damage: none+none:none:s4fp8:s4fp8:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4fp8:s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 (KL 0.00159, cache 43.9% of normal).
- Highest damage: none+nvfp4/fp8 (KL 0.00236).
- Plans under 0.01 KL with no training: none+nvfp4/fp8 (39% cache), none+none:none:fp8:fp8:fp8:nvfp4:nvfp4:nvfp4/nvfp4:fp8:nvfp4:q4_0:nvfp4:nvfp4:nvfp4:fp8 (44% cache), none+none:none:s4fp8:s4fp8:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4fp8:s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 (44% cache), none+fp8:fp8:fp8:nvfp4:fp8:nvfp4:nvfp4:nvfp4/nvfp4:fp8:nvfp4:q4_0:nvfp4:nvfp4:nvfp4:fp8 (36% cache), none+s4fp8:s4fp8:s4fp8:s4nvfp4:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4fp8:s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 (36% cache), none+none:none:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 (40% cache)
- Adjacent layers, held-out R^2 of a fitted linear map (K / V): 0->1: 0.45 / 0.29; 1->2: 0.51 / 0.41; 2->3: 0.63 / 0.50; 3->4: 0.79 / 0.58; 4->5: 0.83 / 0.64; 5->6: 0.89 / 0.78; 6->7: 0.85 / 0.59.

## 3. Could a trained map recover it?

For each pair of attention layers (source -> target) a linear map was fitted on the first half of the tokens and scored on the second half. `lin` = R^2 of the fitted map, `as-is` = R^2 when the source is simply copied. K is the value before RoPE (after k_norm); V is the raw v_proj output. The K numbers are an approximation, because in the real cache K is stored after RoPE. Near 1 means the target is predictable from the source; near 0 means it is not; negative as-is means copying is worse than predicting the mean.

| source -> target | K lin | K as-is | V lin | V as-is |
|---|---|---|---|---|
| 0 -> 1 | 0.451 | -2.195 | 0.290 | -1.681 |
| 0 -> 2 | 0.184 | -1.684 | 0.025 | -1.720 |
| 0 -> 3 | 0.121 | -1.614 | -0.084 | -1.221 |
| 0 -> 4 | 0.160 | -1.526 | 0.189 | -0.789 |
| 0 -> 5 | 0.220 | -1.691 | 0.329 | -0.818 |
| 0 -> 6 | 0.350 | -1.828 | 0.359 | -1.040 |
| 0 -> 7 | 0.334 | -1.848 | 0.083 | -6.525 |
| 1 -> 2 | 0.510 | -1.849 | 0.413 | -1.835 |
| 1 -> 3 | 0.366 | -1.745 | 0.242 | -1.273 |
| 1 -> 4 | 0.379 | -1.731 | 0.427 | -0.824 |
| 1 -> 5 | 0.420 | -1.916 | 0.392 | -0.859 |
| 1 -> 6 | 0.500 | -2.005 | 0.362 | -1.051 |
| 1 -> 7 | 0.472 | -2.180 | 0.190 | -6.641 |
| 2 -> 3 | 0.630 | -1.829 | 0.505 | -1.138 |
| 2 -> 4 | 0.603 | -1.809 | 0.517 | -0.724 |
| 2 -> 5 | 0.587 | -1.953 | 0.353 | -0.769 |
| 2 -> 6 | 0.589 | -2.132 | 0.257 | -0.989 |
| 2 -> 7 | 0.529 | -2.206 | 0.157 | -6.601 |
| 3 -> 4 | 0.790 | -1.733 | 0.585 | -0.945 |
| 3 -> 5 | 0.686 | -2.064 | 0.210 | -0.925 |
| 3 -> 6 | 0.643 | -2.120 | 0.131 | -1.095 |
| 3 -> 7 | 0.575 | -2.251 | 0.150 | -6.689 |
| 4 -> 5 | 0.828 | -2.148 | 0.645 | -1.321 |
| 4 -> 6 | 0.777 | -2.388 | 0.559 | -1.276 |
| 4 -> 7 | 0.692 | -2.486 | 0.336 | -6.869 |
| 5 -> 6 | 0.890 | -2.048 | 0.784 | -1.460 |
| 5 -> 7 | 0.780 | -2.111 | 0.431 | -7.055 |
| 6 -> 7 | 0.845 | -2.137 | 0.591 | -8.152 |

## 4. Notes to fill in

- What I expected:
- What happened:
- Next experiment:
