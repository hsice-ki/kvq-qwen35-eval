# Cross-layer KV sharing findings

- **model:** ~/Desktop/models/Qwen3.5-2B-HF
- **window:** 8192 tokens x 6
- **dtype:** bfloat16
- **attention layers:** 6 (model layers [3, 7, 11, 15, 19, 23])
- **torch:** 2.15.0+cu132
- **date:** 2026-12-08 19:25
- **transformers:** 5.27.0

## 1. Damage from sharing K/V as-is (no training)

KL is measured against the normal model on the same text (nats per token, lower is better). Under ~0.01 is usually not noticeable. `KV size` is the cache size relative to the normal BF16 cache.

| config | KV size | KL | KL first 1/4 | KL last 1/4 | top-1 agree | PPL normal | PPL shared |
|---|---|---|---|---|---|---|---|
| none+nvfp4/fp8 | 39.1% | 0.00377 | 0.00373 | 0.00353 | 96.85% | 11.252 | 11.235 |
| none+none:nvfp4:nvfp4:fp8:fp8:q4_0/q4_0:fp8:mxfp4:nvfp4:nvfp4:fp8 | 41.3% | 0.00286 | 0.00290 | 0.00267 | 97.31% | 11.252 | 11.301 |
| none+none:s4nvfp4:s4nvfp4:s4fp8:s4fp8:s4q4_0/s4q4_0:s4fp8:s4mxfp4:s4nvfp4:s4nvfp4:s4fp8 | 41.3% | 0.00274 | 0.00270 | 0.00260 | 97.37% | 11.252 | 11.292 |
| none+nvfp4:fp8:q4_0:fp8:fp8:q4_0/nvfp4:fp8:nvfp4:nvfp4:nvfp4:fp8 | 37.2% | 0.00284 | 0.00293 | 0.00265 | 97.35% | 11.252 | 11.234 |
| none+s4nvfp4:s4fp8:s4q4_0:s4fp8:s4fp8:s4q4_0/s4nvfp4:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 | 37.2% | 0.00263 | 0.00267 | 0.00250 | 97.53% | 11.252 | 11.226 |
| none+s4fp8:s4nvfp4:s4nvfp4:s4fp8:s4fp8:s4q4_0/s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 | 35.4% | 0.00279 | 0.00285 | 0.00261 | 97.26% | 11.252 | 11.293 |

## 2. Observations

- Lowest damage: none+s4nvfp4:s4fp8:s4q4_0:s4fp8:s4fp8:s4q4_0/s4nvfp4:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 (KL 0.00263, cache 37.2% of normal).
- Highest damage: none+nvfp4/fp8 (KL 0.00377).
- Plans under 0.01 KL with no training: none+nvfp4/fp8 (39% cache), none+none:nvfp4:nvfp4:fp8:fp8:q4_0/q4_0:fp8:mxfp4:nvfp4:nvfp4:fp8 (41% cache), none+none:s4nvfp4:s4nvfp4:s4fp8:s4fp8:s4q4_0/s4q4_0:s4fp8:s4mxfp4:s4nvfp4:s4nvfp4:s4fp8 (41% cache), none+nvfp4:fp8:q4_0:fp8:fp8:q4_0/nvfp4:fp8:nvfp4:nvfp4:nvfp4:fp8 (37% cache), none+s4nvfp4:s4fp8:s4q4_0:s4fp8:s4fp8:s4q4_0/s4nvfp4:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 (37% cache), none+s4fp8:s4nvfp4:s4nvfp4:s4fp8:s4fp8:s4q4_0/s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 (35% cache)
- Adjacent layers, held-out R^2 of a fitted linear map (K / V): 0->1: 0.22 / 0.21; 1->2: 0.39 / 0.42; 2->3: 0.63 / 0.37; 3->4: 0.67 / 0.56; 4->5: 0.75 / 0.54.

## 3. Could a trained map recover it?

For each pair of attention layers (source -> target) a linear map was fitted on the first half of the tokens and scored on the second half. `lin` = R^2 of the fitted map, `as-is` = R^2 when the source is simply copied. K is the value before RoPE (after k_norm); V is the raw v_proj output. The K numbers are an approximation, because in the real cache K is stored after RoPE. Near 1 means the target is predictable from the source; near 0 means it is not; negative as-is means copying is worse than predicting the mean.

| source -> target | K lin | K as-is | V lin | V as-is |
|---|---|---|---|---|
| 0 -> 1 | 0.223 | -1.648 | 0.214 | -1.934 |
| 0 -> 2 | -0.154 | -1.605 | -0.006 | -1.428 |
| 0 -> 3 | -0.163 | -1.612 | 0.281 | -0.669 |
| 0 -> 4 | 0.096 | -2.089 | 0.204 | -0.659 |
| 0 -> 5 | 0.245 | -1.775 | 0.150 | -10.080 |
| 1 -> 2 | 0.386 | -1.766 | 0.416 | -1.367 |
| 1 -> 3 | 0.343 | -1.849 | 0.461 | -0.673 |
| 1 -> 4 | 0.455 | -2.211 | 0.168 | -0.623 |
| 1 -> 5 | 0.447 | -1.942 | 0.140 | -10.150 |
| 2 -> 3 | 0.630 | -1.969 | 0.367 | -0.801 |
| 2 -> 4 | 0.533 | -2.316 | -0.067 | -0.710 |
| 2 -> 5 | 0.435 | -2.251 | -0.036 | -10.322 |
| 3 -> 4 | 0.674 | -2.430 | 0.558 | -0.987 |
| 3 -> 5 | 0.546 | -2.238 | 0.416 | -10.504 |
| 4 -> 5 | 0.746 | -1.953 | 0.542 | -11.716 |

## 4. Notes to fill in

- What I expected:
- What happened:
- Next experiment:
