# #83 (Hadamard rotation) and #84 (Window path) checks

Run on gpu-server's RTX 3060 on 2026-12-10/11. Code: `results/issue83_outliers.py`, `kvs_eval.py` with the new `hlm` formats, `kvs_mc.py --dtype float32`.

## #84: `kvq_qat.Window` against stock attention

Qwen3.5-0.8B, float32, config `none`, first 500 questions of ARC-Easy and HellaSwag. Stock path vs `--sink 4` (which routes attention through `kvq_qat.Window`).

| set | stock acc / norm | Window acc / norm | answers that differ (acc, acc_norm) |
|---|---|---|---|
| ARC-Easy | 63.6 / 61.6 | 63.6 / 61.6 | 0, 0 of 500 |
| HellaSwag | 42.4 / 49.0 | 42.4 / 49.0 | 0, 0 of 500 |

Every answer matches question by question. The bf16 gap in #84 (ARC 63.2 vs 63.8) is bf16 rounding from a different SDPA kernel, not a bug in `Window`. No code fix needed. All QAT comparisons use the same path for reference and quantized runs, so their ratios were fair.

## #83: why rotation looked worse

### Outliers (moby, 8192 tokens)

Excess kurtosis per (head, channel) over tokens (Gaussian = 0), and the mean crest factor (max|x| / rms) in blocks of 32 (Gaussian about 2.37), before and after the 256-wide Hadamard rotation.

| model | layer | K kurt mean / max | K crest -> rotated | V kurt mean / max | V crest -> rotated |
|---|---|---|---|---|---|
| 0.8B | 0 | 0.07 / 2.5 | 2.80 -> 2.35 | 1.75 / 24.8 | 2.48 -> 2.38 |
| 0.8B | 1 | -0.03 / 2.3 | 2.67 -> 2.36 | 16.63 / 4547 | 2.88 -> 2.34 |
| 0.8B | 2 | 0.04 / 2.9 | 2.88 -> 2.37 | 10.79 / 3083 | 2.81 -> 2.35 |
| 0.8B | 3 | 0.05 / 3.1 | 2.81 -> 2.36 | 11.59 / 2179 | 3.05 -> 2.36 |
| 0.8B | 4 | 0.13 / 3.0 | 2.69 -> 2.37 | 10.96 / 159 | 3.41 -> 2.33 |
| 0.8B | 5 | 0.07 / 2.1 | 2.66 -> 2.36 | 5.66 / 70 | 2.79 -> 2.47 |
| 2B | 0 | 0.05 / 1.7 | 2.78 -> 2.36 | 1.98 / 30 | 2.48 -> 2.38 |
| 2B | 1 | -0.02 / 2.1 | 2.68 -> 2.36 | 21.69 / 5595 | 2.77 -> 2.35 |
| 2B | 2 | 0.04 / 2.8 | 2.96 -> 2.35 | 16.65 / 4402 | 2.82 -> 2.36 |
| 2B | 3 | 0.05 / 3.9 | 2.86 -> 2.35 | 14.82 / 2655 | 3.04 -> 2.35 |
| 2B | 4 | 0.17 / 2.5 | 2.70 -> 2.37 | 11.29 / 180 | 3.22 -> 2.33 |
| 2B | 5 | 0.10 / 2.5 | 2.62 -> 2.36 | 7.87 / 102 | 2.61 -> 2.42 |

- K (after k_norm and RoPE) is close to Gaussian per channel. V has a few extreme outlier channels (kurtosis in the thousands).
- Rotation does what the papers say: every block becomes Gaussian-like (crest about 2.36).

### Rotation per format (moby, 8192 x 2, no window, no training)

`hlm<b>` = the same Hadamard rotation, then `lm<b>` (per-32 FP8 absmax scale + Gaussian Lloyd-Max codebook). `K/V` = format for K / for V.

| config | cache | 0.8B KL | 0.8B top-1 | 2B KL | 2B top-1 |
|---|---|---|---|---|---|
| nvfp4 | 28.1% | 0.00702 | 95.10 | 0.00441 | 96.37 |
| hnvfp4 / nvfp4 (K rotated) | 28.1% | 0.00696 | 95.11 | 0.00442 | 96.29 |
| nvfp4 / hnvfp4 (V rotated) | 28.1% | 0.01063 | 93.95 | 0.00604 | 95.79 |
| hnvfp4 (both) | 28.1% | 0.01091 | 93.80 | 0.00615 | 95.47 |
| lm4 | 26.6% | 0.01167 | 93.71 | 0.00697 | 95.09 |
| hlm4 / lm4 (K rotated) | 26.6% | 0.00954 | 94.30 | 0.00532 | 95.60 |
| lm4 / hlm4 (V rotated) | 26.6% | 0.00999 | 94.02 | 0.00626 | 95.50 |
| hlm4 (both) | 26.6% | **0.00855** | **94.53** | **0.00480** | **96.03** |
| lm3 / lm4 | 23.4% | 0.08464 | 84.07 | 0.04226 | 89.59 |
| hlm3 / lm4 | 23.4% | **0.01472** | **92.95** | **0.01080** | **94.07** |

### Conclusion

Rotation is not bad on Qwen3.5. It was bad for **nvfp4 on V**:
- nvfp4's E2M1 grid (0, 0.5, 1, 1.5, 2, 3, 4, 6) is spaced for heavy-tailed data. V's raw outlier channels sit in a few blocks, and the per-16 scale isolates them. Rotation turns every block Gaussian, which E2M1 fits worse.
- K is already near Gaussian, so rotating K is neutral for nvfp4.
- With a codebook built for Gaussian data (`lm`), rotation helps on K, on V and on both, as TurboQuant expects. The biggest gain is 3-bit K: top-1 84.07 -> 92.95 (0.8B) and 89.59 -> 94.07 (2B) at the same 23.4% cache.
- `tq` lost to nvfp4 in #83 because it stores one norm per 256-wide vector, not because of the rotation: with per-32 scales (`hlm`) rotation wins.

### Not tested yet

- `hlm` with the bf16 recent/sink window and with learned scales (`--smooth`). The current best configs use unrotated `lm3` on K, so `hlm3` K may allow a smaller cache at the same 97%. `Smooth` scales per channel before quantizing; with a rotation in between, its fold and its benefit need checking.
- A real runtime must rotate q by the same matrix (or un-rotate K) at attention time.
