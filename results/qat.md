# KV-cache QAT results (Qwen3.5)

Target: top-1 agreement of at least 97% against the **original** model with a bf16 cache, task accuracy of at least 97% of bf16, and a KV cache under 25% of bf16.

Setup unless noted: gpu-server RTX 3060, bf16, eval on `moby.txt` (2 windows of 8192 tokens), training on `wikitext.txt` (it never overlaps the eval text). Sizes include scales. A "window" (`rN sM`) keeps the last N tokens and the first M tokens of the cache in bf16, so its size depends on context length. The size is given at 8192 tokens, and at 32768 where noted.

## Post-training quantization (no training)

`kvs_eval.py`, logs in `runs/ptq_*.md` on the server.

| K/V format | KV size | 0.8B top-1 | 0.8B KL | 2B top-1 | 2B KL |
|---|---|---|---|---|---|
| nvfp4/nvfp4 | 28.1% | 95.10% | 0.00702 | 96.37% | 0.00441 |
| hnvfp4/hnvfp4 | 28.1% | 93.80% | 0.01091 | 95.47% | 0.00615 |
| tq4/tq4 | 25.4% | 93.62% | 0.01157 | 95.34% | 0.00664 |
| tq3/nvfp4 | 23.6% | 93.23% | 0.01443 | 94.49% | 0.00987 |
| nvfp4/tq3 | 23.6% | 89.10% | 0.03741 | 91.82% | 0.01914 |
| tq3/tq4 | 22.3% | 92.00% | 0.01840 | 93.93% | 0.01180 |
| tq4/tq3 | 22.3% | 89.15% | 0.03760 | 92.07% | 0.01927 |
| tq3/tq3 | 19.1% | 88.13% | 0.04419 | 91.06% | 0.02441 |
| tq2/tq4 | 19.1% | 88.63% | 0.04272 | 90.34% | 0.03164 |
| tq4/tq2 | 19.1% | 80.81% | 0.13378 | 85.86% | 0.06710 |

- V is the sensitive side: at equal size, the low-bit format on K (tq3/nvfp4) beats the same format on V (nvfp4/tq3) by 4 points on 0.8B.
- Rotation hurts on Qwen3.5 (hnvfp4 is worse than nvfp4 at the same bits), which is the opposite of what TurboQuant and QuaRot report. Tracked in #83.

## Recent-token window (no training, 0.8B)

`kvq_qat.py --steps 0`

| K/V format | window | size at 8192 | size at 32768 | top-1 | KL |
|---|---|---|---|---|---|
| tq3/nvfp4 | none | 23.6% | 23.6% | 93.22% | 0.01416 |
| tq3/nvfp4 | s4 | 23.7% | 23.6% | 93.29% | 0.01412 |
| tq3/nvfp4 | r64 s4 | 24.3% | 23.8% | 95.64% | 0.00649 |
| tq3/nvfp4 | r128 s4 | 24.9% | 23.9% | 95.93% | 0.00565 |
| tq3/nvfp4 | r256 s4 | 26.1% | 24.3% | 96.28% | 0.00512 |
| tq3/tq3 | r128 s4 | 20.4% | 19.4% | 95.02% | 0.00897 |
| tq2/nvfp4 | r128 s4 | 21.8% | 20.7% | 91.23% | 0.03259 |
| sanity: window = whole sequence | r8192 | 100% | | 100.00% | 0.00000 |

- Keeping the last 64 to 128 tokens in bf16 halves the KL. Attention sinks alone do almost nothing.
- Caveat: the window only saves memory at long context. For short prompts (multiple choice) the whole cache sits inside the window.

## Non-rotated Lloyd-Max formats (no training, 0.8B)

`lm<b>`: blocks of 32 values (`_16` = blocks of 16), an FP8 E4M3 scale per block that maps the block's largest magnitude to the top codeword, and a b-bit Gaussian Lloyd-Max codebook. `lm3` is 3.25 bits and `lm4` is 4.25 bits. On Gaussian data `lm4` has lower MSE than nvfp4 (0.0070 vs 0.0090) with 0.25 fewer bits.

| K/V format | window | size at 8192 | moby top-1 | moby KL | wikitext top-1 | wikitext KL |
|---|---|---|---|---|---|---|
| tq3/nvfp4 | r128 s4 | 24.9% | 95.93% | 0.00565 | 95.04% | 0.01388 |
| tq3/lm4 | r128 s4 | 24.1% | 95.87% | 0.00572 | 94.82% | 0.01406 |
| **lm3/lm4** | r128 s4 | **24.7%** | **96.76%** | 0.00391 | 95.84% | 0.00856 |
| lm3/nvfp4 | r128 s4 | 25.4% | 96.78% | 0.00393 | 95.86% | 0.00834 |
| lm3_16/lm4 | r128 s4 | 25.4% | 97.11% | 0.00303 | 96.20% | 0.00619 |
| lm4/lm4 | r128 s4 | 27.7% | 98.08% | 0.00127 | 97.70% | 0.00261 |
| lm3/lm4 | none | 23.4% | 84.17% | 0.08475 | 83.86% | 0.11919 |
| lm3/lm4 | s4 | 23.5% | 92.85% | 0.01474 | 91.97% | 0.02440 |
| lm3/lm4 | r128 | 24.6% | 86.02% | 0.06904 | 86.47% | 0.09094 |
| lm4/lm4 | none | 26.6% | 93.77% | 0.01154 | 93.69% | 0.01594 |

Closer to 25%:

| model | K/V format | window | size at 8192 | moby top-1 | moby KL | wikitext top-1 | wikitext KL |
|---|---|---|---|---|---|---|---|
| 0.8B | lm3/lm4 | r64 s4 | 24.1% | 96.44% | 0.00469 | 95.32% | 0.00994 |
| 0.8B | lm3_16/lm4 | r64 s4 | 24.8% | 96.86% | 0.00348 | 96.20% | 0.00726 |
| 0.8B | lm3/lm4_16 | r64 s4 | 24.8% | 96.38% | 0.00459 | 95.56% | 0.00967 |
| 0.8B | lm3_16/lm4 | r96 s4 | 25.1% | 97.09% | 0.00320 | 96.38% | 0.00660 |
| 2B | nvfp4/nvfp4 | none | 28.1% | 96.37% | 0.00441 | 96.18% | 0.00517 |
| 2B | **lm3/lm4** | r128 s4 | **24.7%** | **97.08%** | 0.00315 | 96.89% | 0.00538 |
| 2B | **lm3_16/lm4** | r64 s4 | **24.8%** | **97.30%** | 0.00257 | 96.83% | 0.00460 |

- With the window, the non-rotated `lm3` on K beats rotated `tq3` by about 0.9 points.
- Spending the extra bits on K block size (lm3_16) helps more than spending them on V (lm4_16).
- 2B passes the top-1 target on moby at under 25% with no training. Wikitext is 0.1 to 0.2 points short. This matches #83: rotation hurts on Qwen3.5.
- `lm` needs both the sink tokens and the recent window in bf16. Without them it is much worse than nvfp4. The cause is not FP8 scale saturation: the largest K/V magnitude in 1024 tokens of moby is 37. Token 0's V has a few entries 5 to 10 times larger than the rest of its block (layer 3: 37 vs a median of 4). The `lm` codebook has an even number of levels and no zero, so the small entries in such a block are pushed to about ±0.11 x the block max. That damages the attention-sink token, which every query attends to. nvfp4 has a zero level, so it survives. A codebook with a zero level may remove the need for the sink, but this is untested.

## QAT (LoRA plus straight-through fake quant, 0.8B)

Rank 16, loss = KL to the original model, 4 x 2048 tokens per step.

| K/V format | window | KV size | LoRA on | train data | steps, lr | moby top-1 before -> after | moby KL | wikitext top-1 | wikitext KL |
|---|---|---|---|---|---|---|---|---|---|
| tq3/nvfp4 | none | 23.6% | k, v | wikitext | 300, 5e-4 | 93.22 -> 93.40 | 0.01416 -> 0.01312 | | |
| tq3/nvfp4 | none | 23.6% | q, k, v, o | wikitext | 300, 5e-4 | 93.22 -> 93.45 | 0.01416 -> 0.01297 | | |
| tq3/nvfp4 | r128 s4 | 24.9% | q, k, v, o + MLP | wikitext | 300, 1e-3 | diverged (training loss 0.010 -> 0.078), stopped | | | |
| tq3/nvfp4 | r128 s4 | 24.9% | q, k, v, o + MLP | wikitext | 300, 2e-4 | 95.93 -> 95.20 | 0.00565 -> 0.00730 | | |
| tq3/nvfp4 | r128 s4 | 24.9% | q, k, v, o | mixed | 300, 5e-4 | 95.93 -> 96.23 | 0.00565 -> 0.00450 | 95.04 -> 95.30 | 0.01388 -> 0.00949 |
| tq3/nvfp4 | r128 s4 | 24.9% | q, k, v, o + MLP | mixed | 300, 1e-4 | 95.93 -> 96.12 | 0.00565 -> 0.00479 | 95.04 -> 95.60 | 0.01388 -> 0.00945 |

"mixed" = wikitext, code_tail, gsm8k and alice29, sampled equally. Moby is never trained on, and the wikitext eval windows are cut out of training.

- Training on wikitext alone overfits to that domain: the held-out moby text gets worse. Training on mixed text fixes this, giving moby a 20% lower KL and wikitext a 32% lower KL.
- Attention-only LoRA without the window recovers almost nothing. These block formats scale each block, so the relative error does not change when K or V is rescaled. The adapters can only make later layers more robust to the noise.
- LoRA on the MLPs adds nothing over attention-only LoRA at these settings.
- LoRA with a bf16 cache drifts the model (96.3% to 96.9% top-1 against the original). The adapters learn to correct for the noise, and over-correct when it is absent.
- On the better `lm3/lm4` format (r128 s4, 600 steps, q/k/v/o, mixed data), QAT does not help: moby goes from 96.76 to 96.54, and wikitext from 95.84 to 95.70 (KL 0.00856 to 0.00804). The LoRA-only drift (97.68% with a bf16 cache) cancels what QAT recovers.

## Learned equivalent channel scaling (`--smooth`)

Training command (2B, from the old HANDOFF.md; run on gpu-server in `~/Desktop/kvq_qat`):

```
CUDA_VISIBLE_DEVICES=<3060 uuid> ../kvq/venv/bin/python kvq_qat.py \
  --model ~/Desktop/models/Qwen3.5-2B-HF --fmt lm3_16/lm4 --recent 64 --sink 4 --targets "" --smooth \
  --lr 1e-2 --steps 300 --seq-len 1024 --accum 8 --save runs/s.pt
```

Per-channel scales s on K and V that leave the bf16 model unchanged. K is stored as Q(k·s)/s, and q·k is unchanged because s folds into the `(1 + weight)` of k_norm and 1/s into q_norm. Those weights are shared across heads, so s is per head_dim channel, tied for each RoPE pair. V is stored as Q(v·s)/s, folding into the v_proj rows and o_proj columns. Only the codeword rounding and the FP8 rounding of the scale are straight-through, so s gets a gradient through each block's max (LSQ-style). After training the scales are folded into the weights, and evaluation runs on the folded model. The selftest checks the fold on a tiny random Qwen3.5 in fp32: the unquantized output changes by 1e-6, the quantized output by 7e-7.

That gives about 4.6k parameters on 0.8B, trained with KL to the original model on mixed text: 300 steps, lr 1e-2, 4 x 2048 tokens per step (2B: 8 x 1024).

| model | K/V format | window | KV size at 8192 | moby top-1 before -> after | moby KL | wikitext top-1 before -> after | wikitext KL | bf16 drift after fold |
|---|---|---|---|---|---|---|---|---|
| 0.8B | lm3/lm4 | r128 s4 | 24.7% | 96.80 -> **97.25** | 0.00388 -> 0.00271 | 95.84 -> 96.62 | 0.00836 -> 0.00587 | KL 0.00000, top-1 100% |
| 0.8B | lm3_16/lm4 | r64 s4 | 24.8% | 96.95 -> **97.34** | 0.00350 -> 0.00260 | 95.98 -> 96.56 | 0.00713 -> 0.00596 | |
| 2B | lm3_16/lm4 | r64 s4 | 24.8% | 97.20 -> **97.68** | 0.00260 -> 0.00207 | 97.06 -> **97.31** | 0.00449 -> 0.00397 | KL 0.00000, top-1 100% |
| 2B | lm3/lm4 | r128 s4 | 24.7% | 96.94 -> **97.48** | 0.00312 -> 0.00224 | 96.91 -> **97.14** | 0.00540 -> 0.00423 | |

### Per-layer allocation (0.8B)

Starting from lm3/lm4 r64 s4 (24.1%; moby 96.44, wikitext 95.32, wikitext KL 0.00994), each run upgrades one layer, with no training:

| layer | K lm3 -> lm4 (+0.5% size): wikitext KL | V lm4 -> lm4_16 (+0.1%): wikitext KL |
|---|---|---|
| 0 | 0.00940 | 0.00980 |
| 1 | 0.00938 | 0.01007 |
| 2 | 0.00892 | 0.00995 |
| 3 | 0.00814 | 0.00985 |
| 4 | **0.00752** | 0.00984 |
| 5 | 0.00894 | 0.00984 |

K is the bottleneck at 3 bits, mostly in attention layers 3 and 4. Extra V precision does nothing, so V can drop to `lm4_64` (4.125 bits) and the saved bits go to K:

| allocation (K per layer / V) | window | size at 8192 | no training: moby / wikitext | + learned scales: moby / wikitext | wikitext KL after |
|---|---|---|---|---|---|
| lm3:lm3:lm3:lm4:lm4:lm3 / lm4 | r64 s4 | 25.1% | 97.00 / 96.48 | | |
| lm3:lm3:lm3:lm4:lm4:lm3 / lm4_64 | r64 s4 | 24.7% | 97.09 / 96.31 | **97.29** / 96.67 | 0.00439 |
| lm3:lm3:lm3_16:lm4:lm4:lm3_16 / lm4_64 | r64 s4 | 24.98% | 97.14 / 96.60 | **97.37** / 96.98 | 0.00424 |
| lm3_16 / lm4_64 | r64 s4 | 24.5% | 96.93 / 95.91 | | |
| lm3 / lm4_64 | r64 s4 | 23.7% | 96.28 / 95.38 | | |

- With the allocation plus learned scales, 0.8B wikitext reaches 96.98%. That is 0.02 short of the target, well inside the ±0.2 noise band (#85).
- 600 steps of learned scales on the 24.98% allocation (`runs/s5d.pt`) give **moby 97.38, wikitext 97.02** (wikitext KL 0.00385). Both are at target, but the wikitext margin is inside the noise band.
- Things that did not help: a shorter window (r32) with a third lm4 K layer (best wikitext 96.47 with no training), and learned per-layer codebooks (`--codebook`: wikitext 96.82, KL 0.00456, against 96.67 / 0.00439 with scales only).

- This is the training method that works. KL falls 20 to 30% and the model does not drift. LoRA QAT on the same formats does not help, because its drift cancels the gain.
- 2B meets the top-1 target on both texts at under 25%. 0.8B meets it on moby. Wikitext is 0.4 points short.
- Learned scales range from 0.5 to 2.1.

### Measurement noise

Runs are deterministic: the same config gives identical numbers twice. But float-ulp changes to the quantizer (the `--smooth` path with s = 1 against plain `fq_lm`) move top-1 by up to 0.23 points while KL barely changes (#85). Read top-1 differences under about 0.25 points as noise. The "before" columns above come from the smooth path, so they differ slightly from the post-training tables.

## Final configurations

| model | K/V format (per layer) | window | KV size at 8192 (32768) | moby top-1 | wikitext top-1 | ARC acc / norm vs bf16 | HellaSwag acc / norm vs bf16 | passkey / hard passkey |
|---|---|---|---|---|---|---|---|---|
| 2B | lm3_16 / lm4, learned scales (`s2a`) | r64 s4 | 24.8% (24.4%) | 97.68 | 97.31 | 99.2% / 100.3% | 100.0% / 99.6% | 300/300 / 295/300 (bf16 295/300) |
| 0.8B | lm3:lm3:lm3_16:lm4:lm4:lm3_16 / lm4_64, learned scales (`s5d`) | r64 s4 | 24.98% (24.5%) | 97.38 | 97.02 | 101.6% / 98.7% | 100.5% / 98.0% | 300/300 / 300/300 (bf16 300/300) |

Multiple choice ran with sinks only (no recent window), so its cache is smaller than the size column. Passkey ran with the full r64 s4 window. Both use the folded checkpoint, and `none` with the same checkpoint is the bf16 baseline. The scales fold exactly, so that is the original model up to bf16 rounding of the folded weights.

## Task accuracy (0.8B, lm3/lm4)

Multiple choice uses sinks only and no recent window (the strict case, 23.5% cache): the prompts are short, so a 128-token window would hold the whole prompt in bf16. Passkey uses r128 s4. "bf16" is the original model with a bf16 cache, run through the same window code path.

| test | bf16 | PTQ lm3/lm4 | ratio | QAT (q4a) lm3/lm4 | ratio |
|---|---|---|---|---|---|
| ARC-Easy acc (500) | 63.2 | 63.8 | 101.0% | 63.0 | 99.7% |
| ARC-Easy acc_norm | 61.2 | 60.6 | 99.0% | 61.2 | 100.0% |
| HellaSwag acc (500) | 42.2 | 41.0 | 97.2% | 42.4 | 100.5% |
| HellaSwag acc_norm | 49.0 | 49.4 | 100.8% | 48.6 | 99.2% |
| Passkey 4k / 8k / 16k (100 each) | 300/300 | 299/300 | 99.7% | 299/300 | 99.7% |

- Task accuracy is not the binding constraint. Every ratio is at least 97%, even in the strict multiple-choice case. Top-1 agreement is the hard target.
- Through the window code path, bf16 ARC-Easy scores 63.2. Through the stock attention path (`mc_final.md`) it scores 63.8. The masked attention gives slightly different bf16 numbers. All rows in this table use the same path.
