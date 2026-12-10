# Qwen4-35B-A3B: remaining checks (issues #44 to #50)

Model: Qwen4-35B-A3B FP8 checkpoint, run through the layer-streaming loader (`q4_stream.py`) unless noted. Finalists are the per-layer allocations from `results/qwen4_35b.md`: **30.1%** and **27.7%** of the bf16 KV cache, plus uniform nvfp4/nvfp4 (28.1%) and nvfp4 K / fp8 V (39.1%) for reference. Raw logs and the exact configs are in `results/qwen4/remaining/`. Server helper scripts used are copied there too (`q4_*.sh`, `q8_llama.sh`, `cfgs_*.txt`).

Method for sections 1, 2, 7 (the "frozen" method): fp32 compute, MoE expert choice and sparse-attention token selection replayed from the unquantized reference pass (`--dtype float32 --freeze-routing --freeze-selection`). This isolates the cache-format effect. Section 6 shows what happens without it.

## 1. Sink tokens (#45): no effect on Qwen4

First 4 tokens kept unquantized (`s4` formats). 4 chunks at 8K (moby_0, moby_4, mix_3, mix_5) and 4 at 4K (moby_1, moby_6, mix_4, mix_6). Mean top-1 agreement, %:

| config | KV | 8K plain | 8K sink | 4K plain | 4K sink |
|---|---|---|---|---|---|
| nvfp4 K / fp8 V | 39.1% | 98.48 | 98.56 | 97.58 | 97.66 |
| per-layer, 33.5% | 33.5% | 98.68 | 98.64 | 97.87 | 97.91 |
| per-layer, 30.1% | 30.1% | 98.45 | 98.46 | 97.58 | 97.72 |
| nvfp4 / nvfp4 | 28.1% | 98.17 | 98.16 | 96.92 | 96.95 |
| per-layer, 27.7% | 27.7% | 98.12 | 98.12 | 97.20 | 97.19 |

Rerun of the plain 30.1% config in the same job: 98.43 / 97.58 (first run 98.45 / 97.58), so the run-to-run difference is 0.02. Sink changes are between -0.04 and +0.14, mostly inside that noise. On 0.8B/2B/4B the sink gave +0.07 to +0.17; on Qwen4 the gain is at most +0.14 and only at 4K. Not worth the extra code path here.

## 2. Longer context (#46): 16K works, 24K and 32K do not fit on the 12 GB card

One 16384-token window (start of `moby_tail.txt`), frozen method, fp32:

| config | KV | top-1 | KL | PPL ref / cfg |
|---|---|---|---|---|
| per-layer 30.1% | 30.1% | 95.99 | 0.00685 | 12.552 / 12.578 |
| per-layer 27.7% | 27.7% | 95.20 | 0.00966 | 12.552 / 12.589 |
| nvfp4 K / fp8 V | 39.1% | 95.99 | 0.00660 | 12.552 / 12.562 |
| nvfp4 / nvfp4 | 28.1% | 95.10 | 0.01043 | 12.552 / 12.582 |

The first 8192 tokens of the same text (= chunk moby_4) give 95.79 for 30.1% and 94.77 for 27.7%. So the 16K numbers equal the 8K numbers on the same text: no extra damage from length. The text itself is a hard one (top-1 about 96% even for the 39.1% config); the four-chunk 8K averages in `results/qwen4_35b.md` are higher because the other chunks are easier. The 16K row did not reach 97% for the same reason the moby_4 chunk does not.

Limit: fp32 at 24576 tokens runs out of GPU memory (12 GB). At 32768 tokens fp32 runs out too, and bf16 (the only other dtype tried) fails in the sparse-attention indexer, which builds a 4 GiB score matrix (`q4long/bfloat16_L32768.log`). To go past 16K, the indexer would have to score in query chunks. Not done. Without the fix, 16K is the longest length tested.

To get 16K through at all, `q4_stream.py` now runs the MoE expert call in chunks of 4096 tokens (the 16K run first failed on a `[tokens, 8, hidden]` fp32 intermediate).

## 3. Passkey retrieval (#47): no failures, but a small test

Teacher-forced, 8-digit key stated once (hard) and 5-digit key stated twice (easy), bf16, live routing. 4 trials at each of depths 0.1, 0.5, 0.9, so 12 per cell. All cells, all configs (unquantized cache, 30.1%, 27.7%):

| variant | length | unquantized | 30.1% | 27.7% |
|---|---|---|---|---|
| easy | 4096 | 12/12 | 12/12 | 12/12 |
| hard | 4096 | 12/12 | 12/12 | 12/12 |
| hard | 8192 | 12/12 | 12/12 | 12/12 |
| hard | 16384 | 12/12 | 12/12 | 12/12 |

Every cell is saturated, so this shows the allocations do not break retrieval at these lengths; it cannot separate small differences. A failure rate of up to about 20% would still give 12/12 about 7% of the time. A harder test (more trials, deeper position, more distractors) is not run.

## 4. Multiple-choice accuracy (#48): no loss

ARC-Easy test and HellaSwag validation, first 200 questions each, log-likelihood scoring, bf16, live routing, batches of 32 padded sequences (new `--batch` option in `kvs_mc.py`). "changed" = answers that differ from the unquantized run.

| set | config | acc | acc_norm | changed (acc_norm) |
|---|---|---|---|---|
| ARC-Easy | unquantized | 81.0 | 81.0 | 0 |
| ARC-Easy | 30.1% | 81.5 | 82.0 | 8 |
| ARC-Easy | 27.7% | 82.0 | 83.5 | 9 |
| ARC-Easy | nvfp4 / nvfp4 | 83.5 | 82.5 | 8 |
| HellaSwag | unquantized | 59.5 | 73.5 | 0 |
| HellaSwag | 30.1% | 59.5 | 74.0 | 9 |
| HellaSwag | 27.7% | 60.5 | 74.0 | 7 |
| HellaSwag | nvfp4 / nvfp4 | 60.5 | 75.5 | 10 |

No config scores below the unquantized cache. With n=200 the standard error is about 2.8 points, so this only rules out a large loss (about 5 points). About 4% of answers flip in both directions; see section 6 for why.

## 5. Quantizing the sparse-attention indexer key cache (#49): free, saves about 2 points

The indexer keeps one compressed key per 4 tokens (128 values): 32 values per token against 1024 for the main K and V of one layer, i.e. 3.1% of the bf16 main cache, kept in full precision in all earlier results. Here it is fake-quantized after its RoPE step. Routing frozen, token selection live (`--freeze-routing --idx-fmt F`), fp32, 8K, three chunks. "overlap" is the share of the reference pass's 2048 selected tokens that the quantized-indexer run also selects.

| chunk | indexer keys | overlap (main cache none) | top-1 of main-cache-none run | top-1 of 30.1% config | same config, indexer plain |
|---|---|---|---|---|---|
| moby_4 | fp8 | 98.7% | 99.77 | 95.81 | 95.79 |
| moby_4 | q4_0 | 95.5% | 99.52 | 95.74 | 95.79 |
| moby_0 | fp8 | 98.8% | 99.90 | 98.45 | 98.45 |
| moby_0 | q4_0 | 96.0% | 99.90 | 98.46 | 98.45 |
| mix_3 | fp8 | 98.9% | 100.00 | 99.60 | 99.56 |
| mix_3 | q4_0 | 96.4% | 99.99 | 99.63 | 99.56 |

Quantizing the indexer keys to fp8 or q4_0 changes the selected token set by 1 to 5% but not the output: top-1 and KL stay within 0.05 points / 0.0002 of the unquantized-indexer run, and the PPL changes by 0.02 or less (the 27.7%, 39.1% and 28.1% configs behave the same; see logs). With q4_0 the indexer cache costs 0.9% instead of 3.1%. So a full-cache number should be quoted as main cache plus indexer: 30.1% + 3.1% = 33.2% with a full-precision indexer, 31.0% with q4_0 indexer keys.

Not checked: indexer keys at nvfp4/mxfp4, and quantized main cache and quantized indexer together over more than three chunks.

## 6. Live routing and live selection (#50): the format effect is hidden by routing flips, and perplexity does not get worse

Same four 8K chunks, fp32, nothing frozen. 30.1% config:

| chunk | top-1 | KL | PPL ref | PPL cfg |
|---|---|---|---|---|
| mix_3 | 98.99 | 0.0061 | 1.283 | 1.279 |
| mix_5 | 99.84 | 0.0016 | 1.029 | 1.030 |
| moby_0 | 93.91 | 0.0719 | 1.941 | 1.952 |
| moby_4 | 84.45 | 0.1241 | 13.766 | 13.556 |

On the two Moby chunks, top-1 drops to 94% and 84%. All four configs do the same there, including the 39.1% one (85.3% on moby_4), so it is not the cache format. Which flip source causes it, on moby_4:

| what is frozen | 30.1% top-1 | 27.7% | 39.1% | 28.1% |
|---|---|---|---|---|
| nothing | 84.45 | 84.18 | 85.33 | 83.95 |
| selection only | 84.78 | 84.03 | 85.17 | 83.38 |
| routing only | 95.79 | 94.77 | 96.31 | 94.79 |
| routing and selection (8K control run, section 2) | 95.79 | 94.77 | 96.31 | 94.79 |

Expert-routing flips cause the drop (freezing selection alone changes nothing; freezing routing recovers 11 points). The perplexity moves by -1.5% to +0.6% in both directions (moby_4 gets better, 13.766 to 13.556), so a user does not see a worse model. What is lost is the ability to read the cache effect from top-1 agreement without freezing. The frozen numbers (sections 1, 2, 5, and `results/qwen4_35b.md`) are the valid format comparison, and live-routing agreement of 84 to 99% depends on the text, not on the allocation.

## 7. Q8_0 GGUF in llama.cpp (#44)

Q8_0 GGUF (two shards), experts and the n-gram table on CPU (`-ot exps=CPU,per_layer_token_embd=CPU`), run on the 3060 (the Q4_K_XL columns come from the earlier run on the 3050), flash attention, 2 chunks of 4096 Moby tokens, KL against an f16-cache run of the same model.

| cache | Q8_0 weights: KLD | same top-p | PPL ratio | Q4_K_XL weights: KLD | same top-p |
|---|---|---|---|---|---|
| f16 (rerun) | 0.0000 | 100.0% | 1.0007 | 0.0529 | 94.8% |
| bf16 | 0.0810 | 93.0% | 1.004 ± 0.010 | 0.0834 | 93.3% |
| q8_0 | 0.0809 | 93.0% | 1.008 ± 0.009 | 0.0868 | 92.7% |
| q4_0 | 0.1058 | 92.4% | 1.012 ± 0.011 | 0.1105 | 91.9% |

**Correction (#71):** the Q4_K_XL columns above came from the run whose own f16 rerun gave 0.053, so its base and test passes were not identical. Rerun on the 3060 with a clean base (`-ot exps=CPU`, f16 rerun now KLD 0.000000 / 100.000%; logs in `results/qwen4/followups/q4k2/`):

| cache (Q4_K_XL weights, rerun) | KLD | same top-p | PPL ratio |
|---|---|---|---|
| f16 (rerun) | 0.0000 | 100.0% | 1.001 |
| bf16 | 0.0892 | 92.6% | 1.010 ± 0.009 |
| q8_0 | 0.0892 | 92.4% | 1.015 ± 0.010 |
| q4_0 | 0.1226 | 91.6% | 1.016 ± 0.011 |

The old Q4_K_XL rows were slightly optimistic (by 0.3 to 0.7 points of top-p). Use these.

This corrects `results/qwen4_35b.md`, which called 0.053 the run-to-run floor. With Q8_0 weights an identical rerun gives KLD 0.0000, so run-to-run noise is zero here. The 0.053 in the Q4_K_XL run came from the base and test runs not being identical (cause not found; the old setup was not recorded). The real floor is the bf16 row: a bf16 cache against an f16 cache is a rounding-level change, yet KLD is 0.081 with Q8_0 weights, 0.083 with Q4_K_XL. q8_0 is no worse than bf16 and q4_0 adds about 0.025. The PPL ratios are within one standard error of 1 for bf16 and q8_0, and about one standard error above 1 for q4_0.

The "engram" file is the n-gram embedding table (128 x 160M values). It is already the second shard of every quant (`-00002-of-00002.gguf`) and is loaded with `--ple` if you want to swap precision. The Q8_0 engram file is byte-identical to the second Q8_0 shard apart from three header integers, so it was not downloaded; my download command had also fetched only the README and script of the engram and MTP folders. The MTP file is an optional speculative-decoding head and is already built into every quant, so it does not matter for cache measurements and was not downloaded.

## Server crash during this work

The server rebooted while a Q8_0 llama.cpp run (3050) and a streamed passkey run (3060) were both running. The kernel log shows `NVRM: GPU0 ... Possible bad register read` repeating (GPU 0 is the 3050) and no out-of-memory message, so the cause was the GPU or its power/PCIe link, not RAM. After the reboot all GPU jobs ran one at a time without a repeat. Not diagnosed further.

## What this changes for Qwen4

- The 30.1% allocation is not shown to cost quality beyond the frozen-routing KL already reported: passkey 12/12 up to 16K, ARC-Easy/HellaSwag unchanged, PPL within about 1.5% both ways.
- Sink tokens are not needed on this model.
- Quote the full cache saving with the indexer: 33.2% (full-precision indexer keys) or 31.0% (q4_0 indexer keys).
- Not yet tested: lengths above 16K, real packed storage (#22, #23), more than 12 passkey trials per cell, n>200 accuracy, mxfp4/nvfp4 for indexer keys.
