# TurboQuant-style KV cache compression as quantization-aware training (QAT)

Status: this was the starting plan. The work is done and merged (#86). Results, including what did not work, are in `results/qat.md`. It tracks issue #70 and the TurboQuant issues #74 to #78.

## Question

TurboQuant compresses the KV cache post-training (no training, no calibration). Does adding training (QAT) on top of the same quantizer let a model tolerate lower bit-widths (e.g. 2-3 bits per KV channel) with less quality loss than post-training TurboQuant?

## What TurboQuant does

Source: [TurboQuant, arXiv 2504.19874](https://arxiv.org/abs/2504.19874) (Zandieh, Daliri, Hadian, Mirrokni; ICLR 2026), and the [Google Research blog](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/).

1. **Stage 1 (MSE quantizer):** multiply the vector by a random rotation. Each rotated coordinate is roughly N(0, 1/d), so quantize each one with a precomputed Lloyd-Max codebook (b bits).
2. **Stage 2 (inner-product quantizer):** spend b-1 bits on stage 1, then 1-bit QJL (sign of a random Gaussian projection) on the residual. This makes attention-score estimates unbiased.
3. Reported: quality-neutral at 3.5 bits/channel, small loss at 2.5 bits (Llama-3.1-8B-Instruct, LongBench, needle-in-a-haystack). All post-training.

Numbers above come from the paper abstract and the blog. The experiment numbers were read via a summary, not verbatim; re-check them against the PDF before citing.

## Reference implementations

| Repo | Notes |
|---|---|
| [0xSero/turboquant](https://github.com/0xSero/turboquant) (GPL-3.0) | Python + Triton + vLLM. `quantizer.py` has Algorithm 1 and 2, plus `codebook.py`, `rotation.py`, `kv_cache.py`. README admits some claims are unverified. |
| [TheTom/turboquant_plus](https://github.com/TheTom/turboquant_plus) (Apache-2.0) | Production-oriented (llama.cpp, vLLM, MLX). Uses Walsh-Hadamard rotation + Lloyd-Max (turbo2/3/4). Drops QJL: it adds variance that softmax turns into noise. Finds quality loss comes from K, not V. |

License note: 0xSero is GPL-3.0. Prefer TheTom (Apache-2.0) as a code reference, or reimplement from the paper.

## Related papers to read

- QJL, arXiv 2406.03482
- PolarQuant, arXiv 2502.02617
- KIVI, arXiv 2402.02750
- KVQuant, arXiv 2401.18079
- QuaRot, arXiv 2404.00456
- RotateKV, arXiv 2501.16383
- GEAR, arXiv 2403.05527
- Baselines in the paper: SnapKV 2404.14469, PyramidKV 2406.02069

(IDs 2406.03482 and 2502.02617 are confirmed by multiple sources. The rest came from a summary of the paper's reference list; verify before relying on them.)

## Open design questions (QAT-specific)

1. **Gradient through the quantizer.** Rounding to a codebook has zero gradient. Start with straight-through estimator (STE). Check whether the fixed rotation + fixed codebook still fit once weights move.
2. **QJL stage in training.** The sign() is also non-differentiable, and turboquant_plus found it hurts in practice. Likely drop it for QAT (MSE-only, stage 1) and compare.
3. **Fixed vs learned rotation/codebook.** Baseline: keep both fixed (data-oblivious, as in the paper). Variant: learn codebook entries or per-layer scales.
4. **Where to fake-quantize.** K and V in every attention layer's forward pass, matching what inference will do. Treat K and V separately (K is the sensitive one).
5. **Training regime.** Short QAT fine-tune of a small open model (full fine-tune vs LoRA). Model, data, and token budget still to decide.
6. **Streaming tokens.** At inference, newly generated tokens are quantized as they arrive. Training should see the same per-token quantization.

## Proposed experiments (not started)

| # | Run | Purpose |
|---|---|---|
| 0 | FP16 KV | Upper bound |
| 1 | Post-training TurboQuant at 4 / 3.5 / 3 / 2.5 / 2 bits | Reproduce the paper's baseline |
| 2 | Same bit-widths + QAT with STE, fixed rotation and codebook | Main question |
| 3 | Run 2 with learned codebook or scales | Does learning the quantizer help? |
| 4 | K-only vs V-only vs both | Where QAT helps |
| 5 | Run 2 with a QJL residual stage | Is stage 2 worth it under QAT? |

Metrics: wikitext-2 perplexity, LongBench-E, needle-in-a-haystack, and KV bytes per token. Compare QAT against post-training at equal bits.

## Definition of done for the first milestone

- A reproduced post-training baseline (run 1) matching the paper's trend on one small model.
- One QAT run (run 2) at a single bit-width, with a number next to the baseline.
- A short results table in this file.

## Not decided yet

Model, dataset, GPU budget, framework (PyTorch assumed), and whether to build on one of the reference repos or write a minimal quantizer from the paper.
