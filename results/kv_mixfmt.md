# Cross-layer KV sharing findings

- **model:** ~/Desktop/models/Qwen3.5-0.8B-HF
- **window:** 8192 tokens x 2
- **dtype:** bfloat16
- **attention layers:** 6 (model layers [3, 7, 11, 15, 19, 23])
- **torch:** 2.15.0+cu132
- **date:** 2026-12-08 12:08
- **transformers:** 5.27.0

## 1. Damage from sharing K/V as-is (no training)

KL is measured against the normal model on the same text (nats per token, lower is better). Under ~0.01 is usually not noticeable. `KV size` is the cache size relative to the normal BF16 cache.

| config | KV size | KL | KL first 1/4 | KL last 1/4 | top-1 agree | PPL normal | PPL shared |
|---|---|---|---|---|---|---|---|
| none | 100.0% | 0.00000 | 0.00000 | 0.00000 | 100.00% | 26.719 | 26.719 |
| none+none/fp8 | 75.0% | 0.00052 | 0.00049 | 0.00049 | 98.71% | 26.719 | 26.719 |
| none+none/q8_0 | 76.6% | 0.00034 | 0.00032 | 0.00033 | 98.83% | 26.719 | 26.714 |
| none+none/q4_0 | 64.1% | 0.00959 | 0.00864 | 0.00944 | 94.52% | 26.719 | 27.061 |
| none+none/nvfp4 | 64.1% | 0.00492 | 0.00456 | 0.00477 | 96.12% | 26.719 | 26.877 |
| none+none/nvfp4g | 64.1% | 0.00489 | 0.00462 | 0.00471 | 95.96% | 26.719 | 26.873 |
| none+none/mxfp4 | 63.3% | 0.00827 | 0.00832 | 0.00775 | 94.68% | 26.719 | 26.825 |
| none+fp8/none | 75.0% | 0.00057 | 0.00053 | 0.00059 | 98.55% | 26.719 | 26.723 |
| none+fp8/fp8 | 50.0% | 0.00076 | 0.00073 | 0.00075 | 98.37% | 26.719 | 26.717 |
| none+fp8/q8_0 | 51.6% | 0.00059 | 0.00053 | 0.00061 | 98.52% | 26.719 | 26.718 |
| none+fp8/q4_0 | 39.1% | 0.00980 | 0.00881 | 0.00965 | 94.35% | 26.719 | 27.075 |
| none+fp8/nvfp4 | 39.1% | 0.00510 | 0.00470 | 0.00498 | 96.00% | 26.719 | 26.855 |
| none+fp8/nvfp4g | 39.1% | 0.00509 | 0.00479 | 0.00487 | 95.78% | 26.719 | 26.856 |
| none+fp8/mxfp4 | 38.3% | 0.00861 | 0.00861 | 0.00808 | 94.51% | 26.719 | 26.862 |
| none+q8_0/none | 76.6% | 0.00031 | 0.00028 | 0.00030 | 98.98% | 26.719 | 26.728 |
| none+q8_0/fp8 | 51.6% | 0.00054 | 0.00053 | 0.00051 | 98.61% | 26.719 | 26.721 |
| none+q8_0/q8_0 | 53.1% | 0.00036 | 0.00032 | 0.00035 | 98.86% | 26.719 | 26.721 |
| none+q8_0/q4_0 | 40.6% | 0.00961 | 0.00869 | 0.00948 | 94.38% | 26.719 | 27.051 |
| none+q8_0/nvfp4 | 40.6% | 0.00492 | 0.00454 | 0.00480 | 96.13% | 26.719 | 26.869 |
| none+q8_0/nvfp4g | 40.6% | 0.00486 | 0.00450 | 0.00471 | 95.80% | 26.719 | 26.868 |
| none+q8_0/mxfp4 | 39.8% | 0.00836 | 0.00842 | 0.00781 | 94.71% | 26.719 | 26.841 |
| none+q4_0/none | 64.1% | 0.00311 | 0.00288 | 0.00321 | 96.83% | 26.719 | 26.866 |
| none+q4_0/fp8 | 39.1% | 0.00327 | 0.00300 | 0.00336 | 96.53% | 26.719 | 26.861 |
| none+q4_0/q8_0 | 40.6% | 0.00310 | 0.00285 | 0.00325 | 96.81% | 26.719 | 26.866 |
| none+q4_0/q4_0 | 28.1% | 0.01252 | 0.01118 | 0.01264 | 93.33% | 26.719 | 27.200 |
| none+q4_0/nvfp4 | 28.1% | 0.00757 | 0.00691 | 0.00754 | 94.79% | 26.719 | 27.013 |
| none+q4_0/nvfp4g | 28.1% | 0.00768 | 0.00689 | 0.00770 | 94.74% | 26.719 | 27.022 |
| none+q4_0/mxfp4 | 27.3% | 0.01124 | 0.01086 | 0.01106 | 93.81% | 26.719 | 26.947 |
| none+nvfp4/none | 64.1% | 0.00245 | 0.00206 | 0.00248 | 97.16% | 26.719 | 26.797 |
| none+nvfp4/fp8 | 39.1% | 0.00261 | 0.00222 | 0.00267 | 97.02% | 26.719 | 26.774 |
| none+nvfp4/q8_0 | 40.6% | 0.00244 | 0.00208 | 0.00250 | 97.03% | 26.719 | 26.790 |
| none+nvfp4/q4_0 | 28.1% | 0.01146 | 0.01009 | 0.01147 | 93.69% | 26.719 | 27.115 |
| none+nvfp4/nvfp4 | 28.1% | 0.00702 | 0.00630 | 0.00694 | 95.10% | 26.719 | 26.947 |
| none+nvfp4/nvfp4g | 28.1% | 0.00687 | 0.00628 | 0.00673 | 95.19% | 26.719 | 26.919 |
| none+nvfp4/mxfp4 | 27.3% | 0.01032 | 0.01007 | 0.01003 | 94.27% | 26.719 | 26.903 |
| none+nvfp4g/none | 64.1% | 0.00242 | 0.00198 | 0.00245 | 96.90% | 26.719 | 26.754 |
| none+nvfp4g/fp8 | 39.1% | 0.00262 | 0.00214 | 0.00269 | 96.83% | 26.719 | 26.751 |
| none+nvfp4g/q8_0 | 40.6% | 0.00244 | 0.00201 | 0.00251 | 96.89% | 26.719 | 26.752 |
| none+nvfp4g/q4_0 | 28.1% | 0.01165 | 0.01057 | 0.01166 | 93.70% | 26.719 | 27.119 |
| none+nvfp4g/nvfp4 | 28.1% | 0.00705 | 0.00634 | 0.00701 | 95.13% | 26.719 | 26.894 |
| none+nvfp4g/nvfp4g | 28.1% | 0.00696 | 0.00636 | 0.00672 | 94.99% | 26.719 | 26.876 |
| none+nvfp4g/mxfp4 | 27.3% | 0.01031 | 0.01032 | 0.00971 | 94.20% | 26.719 | 26.875 |
| none+mxfp4/none | 63.3% | 0.00770 | 0.00682 | 0.00800 | 95.24% | 26.719 | 26.900 |
| none+mxfp4/fp8 | 38.3% | 0.00786 | 0.00692 | 0.00822 | 95.00% | 26.719 | 26.902 |
| none+mxfp4/q8_0 | 39.8% | 0.00775 | 0.00709 | 0.00790 | 95.17% | 26.719 | 26.901 |
| none+mxfp4/q4_0 | 27.3% | 0.01677 | 0.01490 | 0.01662 | 92.72% | 26.719 | 27.182 |
| none+mxfp4/nvfp4 | 27.3% | 0.01202 | 0.01047 | 0.01248 | 93.76% | 26.719 | 27.090 |
| none+mxfp4/nvfp4g | 27.3% | 0.01186 | 0.01022 | 0.01221 | 93.71% | 26.719 | 27.036 |
| none+mxfp4/mxfp4 | 26.6% | 0.01511 | 0.01516 | 0.01442 | 93.11% | 26.719 | 27.032 |

## 2. Observations

- Lowest damage: none+q8_0/none (KL 0.00031, cache 76.6% of normal).
- Highest damage: none+mxfp4/q4_0 (KL 0.01677).
- Plans under 0.01 KL with no training: none+none/fp8 (75% cache), none+none/q8_0 (77% cache), none+none/q4_0 (64% cache), none+none/nvfp4 (64% cache), none+none/nvfp4g (64% cache), none+none/mxfp4 (63% cache), none+fp8/none (75% cache), none+fp8/fp8 (50% cache), none+fp8/q8_0 (52% cache), none+fp8/q4_0 (39% cache), none+fp8/nvfp4 (39% cache), none+fp8/nvfp4g (39% cache), none+fp8/mxfp4 (38% cache), none+q8_0/none (77% cache), none+q8_0/fp8 (52% cache), none+q8_0/q8_0 (53% cache), none+q8_0/q4_0 (41% cache), none+q8_0/nvfp4 (41% cache), none+q8_0/nvfp4g (41% cache), none+q8_0/mxfp4 (40% cache), none+q4_0/none (64% cache), none+q4_0/fp8 (39% cache), none+q4_0/q8_0 (41% cache), none+q4_0/nvfp4 (28% cache), none+q4_0/nvfp4g (28% cache), none+nvfp4/none (64% cache), none+nvfp4/fp8 (39% cache), none+nvfp4/q8_0 (41% cache), none+nvfp4/nvfp4 (28% cache), none+nvfp4/nvfp4g (28% cache), none+nvfp4g/none (64% cache), none+nvfp4g/fp8 (39% cache), none+nvfp4g/q8_0 (41% cache), none+nvfp4g/nvfp4 (28% cache), none+nvfp4g/nvfp4g (28% cache), none+mxfp4/none (63% cache), none+mxfp4/fp8 (38% cache), none+mxfp4/q8_0 (40% cache)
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
