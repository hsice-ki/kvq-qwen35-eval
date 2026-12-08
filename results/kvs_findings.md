# Cross-layer KV sharing findings

- **model:** ~/Desktop/models/Qwen3.5-0.8B-HF
- **window:** 8192 tokens x 2
- **dtype:** bfloat16
- **attention layers:** 6 (model layers [3, 7, 11, 15, 19, 23])
- **torch:** 2.15.0+cu132
- **date:** 2026-12-07 23:13
- **transformers:** 5.27.0

## 1. Damage from sharing K/V as-is (no training)

KL is measured against the normal model on the same text (nats per token, lower is better). Under ~0.01 is usually not noticeable. `KV size` is the cache size relative to the normal BF16 cache.

| config | KV size | KL | KL first 1/4 | KL last 1/4 | top-1 agree | PPL normal | PPL shared |
|---|---|---|---|---|---|---|---|
| none | 100.0% | 0.00000 | 0.00000 | 0.00000 | 100.00% | 26.719 | 26.719 |
| pair | 50.0% | 1.80427 | 1.77734 | 1.74749 | 41.61% | 26.719 | 124.962 |
| pair2 | 66.7% | 0.33778 | 0.32003 | 0.36413 | 72.60% | 26.719 | 34.896 |
| triple | 33.3% | 1.29743 | 1.25386 | 1.34684 | 44.84% | 26.719 | 84.183 |
| early | 66.7% | 0.53592 | 0.47255 | 0.57914 | 62.99% | 26.719 | 43.891 |
| late | 66.7% | 0.69263 | 0.71982 | 0.69403 | 60.28% | 26.719 | 47.117 |
| all | 16.7% | 2.15206 | 2.41003 | 2.13902 | 26.01% | 26.719 | 200.526 |
| pair@k | 75.0% | 0.34182 | 0.32068 | 0.33052 | 71.86% | 26.719 | 36.617 |
| pair@v | 75.0% | 2.63342 | 2.68861 | 2.48286 | 30.08% | 26.719 | 281.538 |
| pair+nvfp4 | 14.1% | 1.79098 | 1.77222 | 1.72801 | 41.89% | 26.719 | 123.442 |
| layer 1 <- layer 0 | 83.3% | 0.28598 | 0.27676 | 0.28975 | 71.91% | 26.719 | 34.489 |
| layer 2 <- layer 1 | 83.3% | 0.08992 | 0.07674 | 0.09822 | 83.47% | 26.719 | 28.516 |
| layer 3 <- layer 2 | 83.3% | 0.15368 | 0.16445 | 0.14952 | 79.72% | 26.719 | 29.952 |
| layer 4 <- layer 3 | 83.3% | 0.21054 | 0.20654 | 0.22560 | 79.15% | 26.719 | 31.507 |
| layer 5 <- layer 4 | 83.3% | 0.79726 | 0.60885 | 0.86014 | 64.49% | 26.719 | 50.412 |
| layer 2 <- layer 0 | 83.3% | 0.20178 | 0.15742 | 0.23323 | 76.26% | 26.719 | 31.905 |
| layer 3 <- layer 0 | 83.3% | 0.45535 | 0.52905 | 0.43592 | 66.21% | 26.719 | 41.415 |
| layer 4 <- layer 0 | 83.3% | 0.21636 | 0.21574 | 0.22919 | 79.53% | 26.719 | 32.106 |
| layer 5 <- layer 0 | 83.3% | 0.34041 | 0.25223 | 0.37158 | 71.75% | 26.719 | 34.225 |

## 2. Observations

- Lowest damage: layer 2 <- layer 1 (KL 0.08992, cache 83.3% of normal).
- Highest damage: pair@v (KL 2.63342).
- Plans under 0.01 KL with no training: none.
- Adjacent layers, held-out R^2 of a fitted linear map (K / V): 0->1: 0.47 / 0.41; 1->2: 0.53 / 0.59; 2->3: 0.70 / 0.54; 3->4: 0.77 / 0.70; 4->5: 0.82 / 0.77.

## 3. Could a trained map recover it?

For each pair of attention layers (source -> target) a linear map was fitted on the first half of the tokens and scored on the second half. `lin` = R^2 of the fitted map, `as-is` = R^2 when the source is simply copied. K is the value before RoPE (after k_norm); V is the raw v_proj output. The K numbers are an approximation, because in the real cache K is stored after RoPE. Near 1 means the target is predictable from the source; near 0 means it is not; negative as-is means copying is worse than predicting the mean.

| source -> target | K lin | K as-is | V lin | V as-is |
|---|---|---|---|---|
| 0 -> 1 | 0.470 | -1.585 | 0.412 | -3.020 |
| 0 -> 2 | 0.147 | -1.412 | 0.231 | -2.448 |
| 0 -> 3 | 0.138 | -1.486 | 0.462 | -1.375 |
| 0 -> 4 | 0.407 | -2.065 | 0.423 | -1.366 |
| 0 -> 5 | 0.503 | -1.704 | 0.453 | -12.714 |
| 1 -> 2 | 0.527 | -1.516 | 0.586 | -1.547 |
| 1 -> 3 | 0.504 | -1.612 | 0.615 | -0.954 |
| 1 -> 4 | 0.622 | -2.042 | 0.380 | -1.072 |
| 1 -> 5 | 0.595 | -1.887 | 0.450 | -12.554 |
| 2 -> 3 | 0.702 | -1.800 | 0.540 | -0.981 |
| 2 -> 4 | 0.681 | -2.221 | 0.162 | -1.120 |
| 2 -> 5 | 0.594 | -2.265 | 0.335 | -12.595 |
| 3 -> 4 | 0.767 | -2.249 | 0.698 | -1.510 |
| 3 -> 5 | 0.654 | -2.212 | 0.665 | -12.940 |
| 4 -> 5 | 0.821 | -1.989 | 0.774 | -13.953 |

## 4. Notes to fill in

- What I expected:
- What happened:
- Next experiment:
