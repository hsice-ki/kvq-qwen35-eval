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

## QAT (LoRA plus straight-through fake quant, 0.8B)

300 steps x 4 x 2048 tokens, rank 16, loss = KL to the original model.

| K/V format | window | KV size | LoRA on | lr | top-1 before -> after | KL before -> after |
|---|---|---|---|---|---|---|
| tq3/nvfp4 | none | 23.6% | k, v | 5e-4 | 93.22 -> 93.40 | 0.01416 -> 0.01312 |
| tq3/nvfp4 | none | 23.6% | q, k, v, o | 5e-4 | 93.22 -> 93.45 | 0.01416 -> 0.01297 |

- Attention-only LoRA recovers almost nothing. These block formats scale each block, so the relative error does not change when K or V is rescaled. The adapters can only make later layers more robust to the noise.
- LoRA with a bf16 cache drifts the model (96.3% to 96.9% top-1 against the original). The adapters learn to correct for the noise, and over-correct when it is absent.
