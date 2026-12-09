# Cross-layer KV sharing findings

- **model:** ~/Desktop/models/Qwen3.5-2B-HF
- **window:** 8192 tokens x 6
- **dtype:** bfloat16
- **attention layers:** 6 (model layers [3, 7, 11, 15, 19, 23])
- **torch:** 2.15.0+cu132
- **date:** 2026-12-08 19:54
- **transformers:** 5.27.0

## 1. Damage from sharing K/V as-is (no training)

KL is measured against the normal model on the same text (nats per token, lower is better). Under ~0.01 is usually not noticeable. `KV size` is the cache size relative to the normal BF16 cache.

| config | KV size | KL | KL first 1/4 | KL last 1/4 | top-1 agree | PPL normal | PPL shared |
|---|---|---|---|---|---|---|---|
| none+nvfp4/fp8 | 39.1% | 0.00244 | 0.00245 | 0.00244 | 98.46% | 2.566 | 2.568 |
| none+none:nvfp4:nvfp4:fp8:fp8:q4_0/q4_0:fp8:mxfp4:nvfp4:nvfp4:fp8 | 41.3% | 0.00179 | 0.00198 | 0.00167 | 98.68% | 2.566 | 2.567 |
| none+none:s4nvfp4:s4nvfp4:s4fp8:s4fp8:s4q4_0/s4q4_0:s4fp8:s4mxfp4:s4nvfp4:s4nvfp4:s4fp8 | 41.3% | 0.00170 | 0.00185 | 0.00163 | 98.74% | 2.566 | 2.568 |
| none+nvfp4:fp8:q4_0:fp8:fp8:q4_0/nvfp4:fp8:nvfp4:nvfp4:nvfp4:fp8 | 37.2% | 0.00170 | 0.00189 | 0.00160 | 98.69% | 2.566 | 2.567 |
| none+s4nvfp4:s4fp8:s4q4_0:s4fp8:s4fp8:s4q4_0/s4nvfp4:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 | 37.2% | 0.00159 | 0.00178 | 0.00149 | 98.74% | 2.566 | 2.568 |
| none+s4fp8:s4nvfp4:s4nvfp4:s4fp8:s4fp8:s4q4_0/s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 | 35.4% | 0.00175 | 0.00196 | 0.00159 | 98.73% | 2.566 | 2.569 |

## 2. Observations

- Lowest damage: none+s4nvfp4:s4fp8:s4q4_0:s4fp8:s4fp8:s4q4_0/s4nvfp4:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 (KL 0.00159, cache 37.2% of normal).
- Highest damage: none+nvfp4/fp8 (KL 0.00244).
- Plans under 0.01 KL with no training: none+nvfp4/fp8 (39% cache), none+none:nvfp4:nvfp4:fp8:fp8:q4_0/q4_0:fp8:mxfp4:nvfp4:nvfp4:fp8 (41% cache), none+none:s4nvfp4:s4nvfp4:s4fp8:s4fp8:s4q4_0/s4q4_0:s4fp8:s4mxfp4:s4nvfp4:s4nvfp4:s4fp8 (41% cache), none+nvfp4:fp8:q4_0:fp8:fp8:q4_0/nvfp4:fp8:nvfp4:nvfp4:nvfp4:fp8 (37% cache), none+s4nvfp4:s4fp8:s4q4_0:s4fp8:s4fp8:s4q4_0/s4nvfp4:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 (37% cache), none+s4fp8:s4nvfp4:s4nvfp4:s4fp8:s4fp8:s4q4_0/s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 (35% cache)
- Adjacent layers, held-out R^2 of a fitted linear map (K / V): 0->1: 0.51 / 0.45; 1->2: 0.59 / 0.52; 2->3: 0.76 / 0.53; 3->4: 0.79 / 0.72; 4->5: 0.83 / 0.70.

## 3. Could a trained map recover it?

For each pair of attention layers (source -> target) a linear map was fitted on the first half of the tokens and scored on the second half. `lin` = R^2 of the fitted map, `as-is` = R^2 when the source is simply copied. K is the value before RoPE (after k_norm); V is the raw v_proj output. The K numbers are an approximation, because in the real cache K is stored after RoPE. Near 1 means the target is predictable from the source; near 0 means it is not; negative as-is means copying is worse than predicting the mean.

| source -> target | K lin | K as-is | V lin | V as-is |
|---|---|---|---|---|
| 0 -> 1 | 0.509 | -2.058 | 0.452 | -1.883 |
| 0 -> 2 | 0.312 | -1.766 | 0.220 | -1.327 |
| 0 -> 3 | 0.357 | -1.761 | 0.454 | -0.683 |
| 0 -> 4 | 0.459 | -2.325 | 0.460 | -0.722 |
| 0 -> 5 | 0.558 | -1.891 | 0.398 | -9.603 |
| 1 -> 2 | 0.590 | -2.068 | 0.516 | -1.256 |
| 1 -> 3 | 0.583 | -2.032 | 0.588 | -0.667 |
| 1 -> 4 | 0.624 | -2.483 | 0.447 | -0.684 |
| 1 -> 5 | 0.627 | -2.174 | 0.400 | -9.713 |
| 2 -> 3 | 0.755 | -2.071 | 0.527 | -0.767 |
| 2 -> 4 | 0.686 | -2.414 | 0.249 | -0.732 |
| 2 -> 5 | 0.636 | -2.302 | 0.309 | -9.783 |
| 3 -> 4 | 0.788 | -2.566 | 0.716 | -1.063 |
| 3 -> 5 | 0.707 | -2.337 | 0.576 | -10.013 |
| 4 -> 5 | 0.833 | -2.228 | 0.704 | -11.000 |

## 4. Notes to fill in

- What I expected:
- What happened:
- Next experiment:
