# Qwen4-35B-A3B (issue #34): loading routes and the KV format scan

Model: `Qwen4-35B-A3B-FP8` (40 layers, 10 with a KV cache, 2 KV heads x 256, 256 experts, top-8, sparse-attention indexer with a 2048-token budget). Raw logs and scripts: `results/qwen4/`.

## Loading routes (tried in the order you gave)
1. **transformers offload with FP8 weights: fails.** On GPUs below compute capability 8.9 transformers dequantizes FP8 to bf16 at load (experts 30.8 GiB -> 61.5 GiB), `device_map` then needs a disk offload that re-saves bf16 weights (`ValueError` in `offload_weight`, `results/qwen4/offload1.log`). Disk has no room for that while the GGUF files download.
2. **Layer streaming: works.** `q4_stream.py` keeps experts FP8 on disk/page cache and dequantizes one decoder layer on the GPU just before it runs; the 19 GiB n-gram table stays FP8 in CPU RAM (with its per-tensor scale), the 1 GiB embedding stays in RAM. Check: PPL 1.8 on 256 Moby tokens (the first tokens are the Gutenberg licence, so low). An 8192-token forward takes about 38 s in fp32.
3. **GGUF + llama.cpp: works for the Q4_K_XL file already on the server** (Dec 3 llama.cpp build knows `qwen4exp`): 3050 with `-ot exps=CPU`, about 30 s per 4096-token pass. The Q8_0, engram Q8_0 and MTP Q8_0 files are still downloading (about 6.5 MB/s, 84 GB in total), so they are not tested.

## Why the usual metric does not work on this model
- In bf16 any change to K/V, even 1e-3 relative noise, gives KL about 0.05 and 94-96% top-1 against the reference, and fp8 (KL 0.106) is within 20% of nvfp4/nvfp4 (0.127) (`short2k*.log`, `smoke2.log`). Same-config repeat runs are exact (KL 0), so this is not nondeterminism.
- Cause: MoE expert routing flips. With the expert choice replayed from the reference pass, 1e-3 noise gives KL 0.0000, fp8/fp8 0.0006 (top-1 99.5%) and nvfp4/nvfp4 0.0068 (98.3%) at 8192 tokens (`freeze_b.log`). Freezing only the sparse token selection changes nothing (`freeze_a.log`).
- llama.cpp shows a similar floor: f16 vs f16 gave KLD 0.053 / same-top-p 94.8% (`kl_f16.log`). Correction: with the Q8_0 GGUF an identical rerun gives KLD 0.000, so 0.053 was not run-to-run noise (cause unknown; see `results/qwen4_remaining.md` section 7). The floor is the bf16 cache row below. With 2 chunks x 4096: bf16 0.083, q8_0 0.087 (PPL ratio 1.006 +/- 0.009), q4_0 0.110 (1.028 +/- 0.011). The cache-format effect is at or below the routing-noise floor in end-to-end terms.
- So the scan below isolates the cache-format effect: fp32 compute (`--dtype float32`), expert choice and token selection replayed from the reference pass (`--freeze-routing --freeze-selection`). The end-to-end routing noise is a separate, larger effect that the cache format barely changes. fp32 needs the 12 GB card (the 3050 only fits 4096 tokens).

## Sensitivity scan (fp32, frozen, 8192 tokens, KL x 1000; moby)
Layer = attention layer ordinal 0-9 (model layers 3, 7, ..., 39).
| layer | K fp8 / nvfp4 / q4_0 / mxfp4 | V fp8 / nvfp4 / q4_0 / mxfp4 |
|---|---|---|
| 0 | 0.04 / 0.56 / 0.27 / 0.80 | 0.02 / 0.24 / 0.22 / 0.57 |
| 1 | 0.01 / 0.09 / 0.06 / 0.18 | 0.01 / 0.29 / 0.26 / 0.51 |
| 2 | 0.01 / 0.18 / 0.12 / 0.30 | 0.01 / 0.18 / 0.14 / 0.27 |
| 3 | 0.02 / 0.20 / 0.16 / 0.43 | 0.02 / 0.30 / 0.23 / 0.89 |
| **4** | **0.12 / 1.29 / 0.95 / 2.06** | **0.08 / 1.05 / 0.81 / 1.89** |
| 5 | 0.03 / 0.45 / 0.24 / 0.62 | 0.02 / 0.26 / 0.26 / 0.71 |
| 6 | 0.02 / 0.16 / 0.12 / 0.29 | 0.01 / 0.10 / 0.11 / 0.30 |
| 7 | 0.03 / 0.41 / 0.29 / 0.82 | 0.02 / 0.30 / 0.27 / 0.51 |
| 8 | 0.02 / 0.19 / 0.13 / 0.44 | 0.01 / 0.08 / 0.13 / 0.20 |
| 9 | 0.04 / 0.35 / 0.27 / 0.73 | 0.02 / 0.24 / 0.20 / 0.44 |
The sensitive spot differs from the 0.8B/2B/4B models: the last layer is not special here (layers 6 and 8 are less sensitive); layer 4 (model layer 19) is the one that needs fp8 for both K and V, and layer 0 K is next.

## Knapsack allocations, validated (fp32, frozen; 4 chunks at 8192 on the 3060, 4 other chunks at 4096 on the 3050; mean top-1 / chunks under 97%)
| KV size | 8K chunks | 4K chunks | allocation (K / V per attention layer) |
|---|---|---|---|
| 44.5% | 99.27 / 0 | 98.72 / 0 | fp8:q4_0:fp8:fp8:fp8:fp8:q4_0:fp8:q4_0:fp8 / fp8x6:nvfp4:fp8:nvfp4:fp8 |
| 41.2% | 98.99 / 0 | 98.32 / 1 | fp8:q4_0:q4_0:q4_0:fp8:fp8:q4_0:fp8:q4_0:fp8 / fp8:fp8:mxfp4:fp8:fp8:fp8:q4_0:fp8:nvfp4:fp8 |
| uniform nvfp4 K / fp8 V, 39.1% | 98.48 / 1 | 97.58 / 1 | |
| 38.0% | 98.89 / 0 | 98.04 / 1 | fp8:q4_0:q4_0:q4_0:fp8:fp8:q4_0:fp8:q4_0:fp8 / q4_0:fp8:q4_0:q4_0:fp8:fp8:q4_0:fp8:nvfp4:q4_0 |
| 33.5% | 98.68 / 1 | 97.87 / 1 | fp8:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:fp8:q4_0:q4_0 / q4_0:fp8:q4_0:q4_0:fp8:nvfp4:nvfp4:q4_0:nvfp4:q4_0 |
| 30.1% | 98.45 / 1 | 97.58 / 1 | q4_0:mxfp4:q4_0:q4_0:fp8:q4_0:q4_0:q4_0:q4_0:q4_0 / q4_0:q4_0:mxfp4:q4_0:fp8:nvfp4:q4_0:q4_0:mxfp4:q4_0 |
| uniform nvfp4, 28.1% | 98.17 / 1 | 96.92 / 2 | |
| 27.7% | 98.12 / 1 | 97.20 / 2 | q4_0:mxfp4:q4_0:q4_0:q4_0:q4_0:mxfp4:q4_0:q4_0:q4_0 / q4_0:q4_0:mxfp4:q4_0:q4_0:nvfp4:nvfp4:q4_0:mxfp4:mxfp4 |
(full strings in `results/qwen4/agg_q4val*.txt`)

Per-layer allocations beat the uniform formats at the same size again (30.1% at 98.45/97.58 vs uniform nvfp4 at 28.1% 98.17/96.92). The 50% cache-saving target at 97% is met with margin at 8K and 4K in this metric, down to about 30% KV.

## Caveats
- Metric is the format-only effect (routing and token selection replayed). In real use the MoE routing noise is present anyway.
- One calibration text (moby), 4 + 4 chunks, 1 window each; 4K chunks are noisier.
- No sink tokens, no 32K+ context, no downstream accuracy, no passkey on this model yet; Q8_0 GGUF and the other two GGUF files not tested.
- The 0.8B/2B/4B rows used the bf16-head comparison (about 0.3 points more pessimistic); Qwen4 fp32 runs do not round the hidden state.
