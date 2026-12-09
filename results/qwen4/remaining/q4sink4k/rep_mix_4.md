# Cross-layer KV sharing findings

- **model:** ~/Desktop/models/Qwen4-35B-A3B-FP8
- **window:** 4096 tokens x 1
- **dtype:** float32
- **attention layers:** 10 (model layers [3, 7, 11, 15, 19, 23, 27, 31, 35, 39])
- **torch:** 2.15.0+cu132
- **date:** 2026-12-09 11:24
- **transformers:** 5.27.0

## 1. Damage from sharing K/V as-is (no training)

KL is measured against the normal model on the same text (nats per token, lower is better). Under ~0.01 is usually not noticeable. `KV size` is the cache size relative to the normal BF16 cache.

| config | KV size | KL | KL first 1/4 | KL last 1/4 | top-1 agree | PPL normal | PPL shared |
|---|---|---|---|---|---|---|---|
| none+s4fp8:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0/s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4nvfp4:s4nvfp4:s4q4_0:s4nvfp4:s4q4_0 | 33.5% | 0.00356 | 0.00564 | 0.00247 | 98.66% | 2.319 | 2.316 |
| none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4fp8:s4nvfp4:s4q4_0:s4q4_0:s4mxfp4:s4q4_0 | 30.1% | 0.00488 | 0.00758 | 0.00316 | 98.58% | 2.319 | 2.314 |
| none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4nvfp4:s4nvfp4:s4q4_0:s4mxfp4:s4mxfp4 | 27.7% | 0.00645 | 0.01048 | 0.00394 | 98.10% | 2.319 | 2.317 |
| none+s4nvfp4/s4fp8 | 39.1% | 0.00371 | 0.00632 | 0.00237 | 98.68% | 2.319 | 2.315 |
| none+s4nvfp4/s4nvfp4 | 28.1% | 0.00664 | 0.01079 | 0.00463 | 98.00% | 2.319 | 2.323 |
| none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 | 30.1% | 0.00478 | 0.00789 | 0.00315 | 98.53% | 2.319 | 2.307 |

## 2. Observations

- Lowest damage: none+s4fp8:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0/s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4nvfp4:s4nvfp4:s4q4_0:s4nvfp4:s4q4_0 (KL 0.00356, cache 33.5% of normal).
- Highest damage: none+s4nvfp4/s4nvfp4 (KL 0.00664).
- Plans under 0.01 KL with no training: none+s4fp8:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0/s4q4_0:s4fp8:s4q4_0:s4q4_0:s4fp8:s4nvfp4:s4nvfp4:s4q4_0:s4nvfp4:s4q4_0 (34% cache), none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4fp8:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4fp8:s4nvfp4:s4q4_0:s4q4_0:s4mxfp4:s4q4_0 (30% cache), none+s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4q4_0/s4q4_0:s4q4_0:s4mxfp4:s4q4_0:s4q4_0:s4nvfp4:s4nvfp4:s4q4_0:s4mxfp4:s4mxfp4 (28% cache), none+s4nvfp4/s4fp8 (39% cache), none+s4nvfp4/s4nvfp4 (28% cache), none+q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0/q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 (30% cache)
- Adjacent layers, held-out R^2 of a fitted linear map (K / V): 0->1: 0.16 / 0.19; 1->2: 0.22 / 0.05; 2->3: 0.35 / 0.23; 3->4: 0.51 / 0.05; 4->5: 0.52 / 0.19; 5->6: 0.43 / -0.02; 6->7: 0.72 / 0.31; 7->8: 0.68 / -0.12; 8->9: 0.34 / -0.19.

## 3. Could a trained map recover it?

For each pair of attention layers (source -> target) a linear map was fitted on the first half of the tokens and scored on the second half. `lin` = R^2 of the fitted map, `as-is` = R^2 when the source is simply copied. K is the value before RoPE (after k_norm); V is the raw v_proj output. The K numbers are an approximation, because in the real cache K is stored after RoPE. Near 1 means the target is predictable from the source; near 0 means it is not; negative as-is means copying is worse than predicting the mean.

| source -> target | K lin | K as-is | V lin | V as-is |
|---|---|---|---|---|
| 0 -> 1 | 0.161 | -1.761 | 0.193 | -2.152 |
| 0 -> 2 | -0.159 | -1.593 | -0.307 | -2.718 |
| 0 -> 3 | -0.254 | -1.286 | -0.281 | -2.556 |
| 0 -> 4 | -0.413 | -1.336 | -0.391 | -3.815 |
| 0 -> 5 | -0.359 | -1.162 | -0.291 | -1.112 |
| 0 -> 6 | -0.128 | -1.116 | 0.012 | -1.554 |
| 0 -> 7 | -0.279 | -1.176 | -0.106 | -1.092 |
| 0 -> 8 | -0.210 | -1.237 | -0.224 | -0.747 |
| 0 -> 9 | -0.058 | -1.074 | -0.163 | -1.332 |
| 1 -> 2 | 0.223 | -1.688 | 0.052 | -2.397 |
| 1 -> 3 | -0.013 | -1.375 | -0.145 | -2.454 |
| 1 -> 4 | -0.199 | -1.418 | -0.285 | -3.513 |
| 1 -> 5 | -0.190 | -1.276 | -0.231 | -1.017 |
| 1 -> 6 | -0.002 | -1.161 | -0.059 | -1.362 |
| 1 -> 7 | -0.124 | -1.193 | -0.113 | -1.020 |
| 1 -> 8 | -0.095 | -1.318 | -0.331 | -0.669 |
| 1 -> 9 | -0.049 | -1.210 | -0.349 | -1.237 |
| 2 -> 3 | 0.347 | -1.359 | 0.230 | -2.877 |
| 2 -> 4 | 0.189 | -1.462 | -0.052 | -4.059 |
| 2 -> 5 | 0.081 | -1.310 | -0.038 | -1.094 |
| 2 -> 6 | 0.105 | -1.164 | -0.172 | -1.615 |
| 2 -> 7 | 0.091 | -1.187 | -0.158 | -1.154 |
| 2 -> 8 | 0.025 | -1.391 | -0.449 | -0.824 |
| 2 -> 9 | -0.090 | -1.245 | -0.501 | -1.380 |
| 3 -> 4 | 0.510 | -1.683 | 0.052 | -4.794 |
| 3 -> 5 | 0.356 | -1.500 | 0.122 | -1.266 |
| 3 -> 6 | 0.285 | -1.330 | -0.194 | -1.955 |
| 3 -> 7 | 0.279 | -1.382 | -0.165 | -1.317 |
| 3 -> 8 | 0.183 | -1.555 | -0.565 | -1.000 |
| 3 -> 9 | -0.007 | -1.398 | -0.603 | -1.307 |
| 4 -> 5 | 0.515 | -1.450 | 0.187 | -0.985 |
| 4 -> 6 | 0.242 | -1.367 | -0.232 | -1.421 |
| 4 -> 7 | 0.340 | -1.361 | -0.130 | -0.982 |
| 4 -> 8 | 0.183 | -1.547 | -0.485 | -0.691 |
| 4 -> 9 | -0.102 | -1.446 | -0.549 | -1.245 |
| 5 -> 6 | 0.433 | -1.462 | -0.023 | -4.637 |
| 5 -> 7 | 0.488 | -1.520 | -0.018 | -3.034 |
| 5 -> 8 | 0.324 | -1.677 | -0.507 | -2.510 |
| 5 -> 9 | 0.009 | -1.552 | -0.505 | -2.666 |
| 6 -> 7 | 0.720 | -1.592 | 0.306 | -1.202 |
| 6 -> 8 | 0.662 | -1.641 | 0.120 | -0.891 |
| 6 -> 9 | 0.364 | -1.539 | -0.015 | -1.349 |
| 7 -> 8 | 0.678 | -1.732 | -0.119 | -1.360 |
| 7 -> 9 | 0.266 | -1.465 | -0.236 | -1.693 |
| 8 -> 9 | 0.338 | -1.446 | -0.194 | -1.630 |

## 4. Notes to fill in

- What I expected:
- What happened:
- Next experiment:
