# Qwen4-35B-A3B: follow-ups (issues #51 to #57)

Continues `results/qwen4_remaining.md`. Same model, loader and "frozen" method (fp32, MoE routing replayed from the reference pass; token selection frozen unless stated). Finalists: **30.1%** and **27.7%** per-layer allocations, nvfp4/nvfp4 (28.1%) and nvfp4 K / fp8 V (39.1%) for reference. Raw logs, configs and the queue scripts that ran them are in `results/qwen4/followups/`.

## 1. 24K and 32K context (#51)

fp32 does not fit beyond 16K on the 12 GB card, even after the indexer fix: at 24K the run fails in the linear-attention kernel with 10.9 GB already allocated (`r51/L24576_oom1.log`, `r51/L24576.log`; the second attempt stored the frozen selection as int32 on the CPU and still failed). So 24K and 32K were run in **bf16 compute** (routing and selection still frozen). To make bf16 32K possible the sparse-attention indexer now scores queries in chunks of 2048 (`_chunked_indexer` in `q4_stream.py`); without it bf16 32K failed on a 4 GiB score matrix. A first version of the chunked indexer used `torch.matmul`, which expands the key tensor per query chunk and failed at batch size 4 with a 4 GiB allocation; it now uses `einsum`.

Equality of the chunked indexer to the original: on a random-weight indexer layer (real config, 512 tokens, batch 1 and 4) the selected indices are identical (`torch.equal`). On the real model at 8K (moby_4, routing frozen, selection live) top-1 for the 30.1% config is 95.85 against 95.79 for the original code; the same config run twice in the original code also varies in this range, so I cannot call the real-model runs bit-identical, only equal within run noise.

One window each, start of `moby_tail.txt`, frozen, bf16 for the three long rows:

| length | dtype | 30.1% top-1 / KL | 27.7% top-1 / KL | 39.1% top-1 | 28.1% top-1 |
|---|---|---|---|---|---|
| 8K (= moby_4) | fp32 | 95.79 / 0.00754 | 94.77 / 0.01065 | 96.31 | 94.79 |
| 16K | fp32 | 95.99 / 0.00685 | 95.20 / 0.00966 | 95.99 | 95.10 |
| 16K | bf16 | 95.21 / 0.00909 | 94.49 / 0.01156 | 95.14 | 94.34 |
| 24K | bf16 | 95.54 / 0.00892 | 94.82 / 0.01147 | 95.63 | 94.72 |
| 32K | bf16 | 95.61 / 0.00853 | 95.03 / 0.01087 | 95.56 | 94.77 |

No degradation from 8K to 32K. bf16 reads about 0.7 lower than fp32 at 16K (same window), so compare bf16 rows with each other. Perplexity ratio (config / reference) at 32K: 1.003 for 30.1%, 1.003 for 27.7%. Each length is one window of one text, which for this text is a hard one (top-1 about 96 for every config), so the table shows "no change with length", not an absolute quality number.

## 2. Indexer keys in nvfp4 and mxfp4, 8 chunks (#52, #55)

Eight 8K chunks (moby_0 to moby_3, mix_0 to mix_3), fp32, routing frozen, token selection live. Rows are the indexer's compressed key cache in the stated format; "main none" is the unquantized main cache. Overlap = share of the reference pass's 2048 selected tokens that are also selected. Last column: paired difference in top-1 against the same main cache with a full-precision indexer, mean and worst chunk.

| indexer keys | main cache | mean top-1 | min | std | mean KL | PPL ratio | overlap | paired vs full precision (mean, worst) |
|---|---|---|---|---|---|---|---|---|
| full precision | none | 99.99 | 99.91 | 0.03 | 0.00000 | 1.0000 | 1.0000 | |
| full precision | 30.1% | 97.02 | 95.58 | 1.44 | 0.00775 | 1.0031 | 0.9904 | |
| full precision | 27.7% | 96.42 | 94.79 | 1.71 | 0.01100 | 1.0039 | 0.9896 | |
| q4_0 | none | 99.70 | 99.52 | 0.18 | 0.00014 | 1.0000 | 0.9578 | -0.287, -0.48 |
| q4_0 | 30.1% | 97.01 | 95.47 | 1.49 | 0.00786 | 1.0032 | 0.9562 | -0.001, -0.16 |
| q4_0 | 27.7% | 96.42 | 94.71 | 1.66 | 0.01107 | 1.0040 | 0.9560 | -0.003, -0.13 |
| nvfp4 | none | 99.71 | 99.55 | 0.15 | 0.00013 | 1.0000 | 0.9593 | -0.275, -0.45 |
| nvfp4 | 30.1% | 96.96 | 95.51 | 1.46 | 0.00788 | 1.0033 | 0.9577 | -0.059, -0.19 |
| nvfp4 | 27.7% | 96.39 | 94.55 | 1.76 | 0.01108 | 1.0042 | 0.9574 | -0.028, -0.29 |
| mxfp4 | none | 99.62 | 99.40 | 0.22 | 0.00019 | 1.0002 | 0.9462 | -0.366, -0.60 |
| mxfp4 | 30.1% | 96.97 | 95.48 | 1.49 | 0.00792 | 1.0031 | 0.9449 | -0.049, -0.15 |
| mxfp4 | 27.7% | 96.35 | 94.68 | 1.75 | 0.01109 | 1.0047 | 0.9448 | -0.066, -0.25 |

With the main cache quantized, a 4-bit indexer costs at most 0.07 points of top-1 on average (worst chunk -0.29) and 0.0002 KL; q4_0 costs none. All three 4-bit formats are fine. mxfp4 is the smallest (4.25 bits against 4.5). Indexer keys are 3.1% of the bf16 main cache at full precision, 0.9% at q4_0/nvfp4 and 0.8% at mxfp4. Full cache for the 30.1% allocation: 33.2% with a full-precision indexer, 31.0% with q4_0 or nvfp4 keys, 30.9% with mxfp4. With the main cache unquantized the indexer change alone moves top-1 by 0.3 to 0.4 points, which is selection flips; once the main cache is quantized those flips are already there and the extra cost disappears.

The mean top-1 over eight 8K chunks with live selection and frozen routing is 97.02 (30.1%) and 96.42 (27.7%), lower than the 98.45 / 98.12 frozen-selection numbers in `results/qwen4_35b.md` probably because the chunk set differs and selection is live here (which adds flips); not isolated. Chunks are not the same, so the two sets are not directly comparable.

## 3. Passkey with more trials and decoys (#53)

Hard variant (8-digit key stated once), bf16, live routing. 10 trials per depth at depths 0.1, 0.3, 0.5, 0.7, 0.9 (50 per cell), 6 per depth at 16K (30 per cell). "Decoys" = 8 sentences "The decoy code is NNNNNNNN." scattered in the filler. Totals (correct / trials):

| length | decoys | unquantized | 30.1% | 27.7% | nvfp4/nvfp4 |
|---|---|---|---|---|---|
| 4096 | 0 | 50/50 | 50/50 | 50/50 | 50/50 |
| 8192 | 0 | 50/50 | 50/50 | 50/50 | 50/50 |
| 16384 | 0 | 30/30 | 30/30 | 30/30 | 30/30 |
| 4096 | 8 | 34/50 | 35/50 | 38/50 | 35/50 |
| 8192 | 8 | 28/50 | 28/50 | 27/50 | 30/50 |

Without decoys every cell is perfect for every config, 50 per cell now instead of 12. With decoys the unquantized model itself fails 30 to 44% of the time (it often answers with a decoy), which is a test with room to differ, and the quantized configs are within the binomial noise of it (standard error about 6.5 points per cell of 50). No sign that the allocations hurt retrieval; differences smaller than about 15 points would not be detected.

## 4. ARC-Easy and HellaSwag with 1000 questions (#54)

First 1000 questions of each, bf16, live routing, 32 padded sequences per forward. "changed" = answers that differ from the unquantized run (acc_norm).

| set | config | acc | acc_norm | changed |
|---|---|---|---|---|
| ARC-Easy | unquantized | 82.1 | 80.1 | 0 |
| ARC-Easy | 30.1% | 82.3 | 81.1 | 46 |
| ARC-Easy | 27.7% | 82.2 | 80.5 | 44 |
| HellaSwag | unquantized | 56.2 | 74.1 | 0 |
| HellaSwag | 30.1% | 56.1 | 73.7 | 40 |
| HellaSwag | 27.7% | 56.4 | 74.2 | 36 |

The largest accuracy change is 1.0 point (ARC acc_norm, upward). Only 36 to 46 of 1000 answers change, so the standard error of each difference is at most about 0.7 points (sqrt(changed) / 1000); a loss of 1.5 points or more would show and none does. The per-question direction of flips was not saved, so a paired test (McNemar) was not computed.

## 5. Why the Q4_K_XL f16-vs-f16 run gave KLD 0.053 (#56): not reproduced

Q4_K_XL GGUF, 2 x 4096 Moby tokens, base run then f16-cache test run, on the 3060. Flags of the Q8_0 run (`-ot exps=CPU,per_layer_token_embd=CPU`): KLD 0.000000, same top-p 100.000%. Flags of the original run (`-ot exps=CPU`): also 0.000000 / 100.000% (`q4k_repro/`). The original run's log shows the error was almost all in chunk 2 (chunk 1: 0.006), median KLD 0.0002, and its base run took 15 minutes to load against 3 minutes for the test run, so the machine was busy then. The logs do not record flags or GPU, so what differed cannot be recovered. Not tried: a rerun under load on the 3050, which is the combination that preceded the server reboot. Treat the 0.053 as a one-off artifact; the bf16-cache row (0.083) is the noise floor.

## 6. Real packed cache (#57): storage is real and exact; speed is not shown

`kvpack.py` stores K and V in the real packed layouts (fp8: 1 byte per value; q4_0: 16 bytes of nibbles + fp16 scale per 32; nvfp4: 8 bytes + fp8 scale per 16; mxfp4: 16 bytes + 1-byte exponent per 32) and unpacks them. Checked on CPU and the 3060, float32 and bf16, with zero blocks and outliers: `unpack(pack(x))` equals the fake quantizer used in every eval **bit for bit** for all four formats, and the measured bytes per value equal the table used for the "KV %" figures (fp8 1.0, q4_0 and nvfp4 0.5625, mxfp4 0.5312; bf16 is 2.0). So the percentages reported in all earlier results are real storage, not an estimate.

Decode-step attention for one layer (2 KV heads x 256, 16 query heads, 32768 cached tokens, 3060), unpacking the whole cache in torch before attention (not fused):

| cache | bytes (K+V, one layer) | % of bf16 | time per step |
|---|---|---|---|
| bf16 | 64.0 MiB | 100% | 0.27 ms |
| fp8 | 32.0 MiB | 50.0% | 1.52 ms |
| q4_0 | 18.0 MiB | 28.1% | 3.68 ms |
| nvfp4 | 18.0 MiB | 28.1% | 6.96 ms |
| mxfp4 | 17.0 MiB | 26.6% | 7.11 ms |

This unfused unpack is 5 to 26 times slower than bf16 attention, so it says nothing about what a fused kernel would do; a speed claim needs a kernel that reads the packed bytes inside attention (llama.cpp does this for q8_0/q4_0). Not built. Also not done: wiring the packed cache into a real decode loop of the streamed model (its step time is dominated by streaming 57 GB of weights per token, so cache speed would not show), and measuring llama.cpp's real KV buffer sizes (the build prints no KV size at this verbosity).

## Summary of what these change

- Qwen4 holds up to 32K (bf16, frozen) with no drop from 8K; 24K and 32K need bf16 and the chunked indexer on the 12 GB card.
- Indexer keys: any 4-bit format is free. Quote the cache with q4_0, nvfp4 or mxfp4 indexer keys: 30.1% allocation = 31.0% (30.9% mxfp4) of the bf16 main cache plus indexer.
- Passkey and multiple-choice results stay clean with 4 to 5 times the samples; the decoy test shows the test can discriminate and the allocations are not distinguishable from unquantized on it.
- The 0.053 floor was an artifact.
- Still open: a fused packed-cache attention kernel (the only way to show speed), more than 1 window per long length, a paired per-question accuracy test, and the llama.cpp real-KV measurement.

## 7. Fused packed-cache attention kernel (#57, second part)

`kvattn.py` is a Triton decode-attention kernel that reads the packed bytes and scales of `kvpack.py` directly, dequantizes in registers (nibbles are split once per byte, bf16 tensor-core dots, fp32 accumulation, online softmax per split of the cache) and combines the splits in torch. It covers fp8, q4_0, nvfp4 and mxfp4. Same shape as section 6: 2 KV heads x 256, 16 query heads, 32768 cached tokens, one layer, **RTX 3050** (the 3060 was busy with the accuracy run). Best of a sweep over split length, tile size and warps; log in `results/qwen4/followups/r57/kvattn_3050.log`.

| cache | bytes (K+V) | % of bf16 | fused kernel | unpack then SDPA | max error vs unpack then SDPA |
|---|---|---|---|---|---|
| bf16 SDPA | 64.0 MiB | 100% | 0.368 ms | | |
| fp8 | 32.0 MiB | 50.0% | 0.420 ms | 9.07 ms | 1.6e-3 relative |
| q4_0 | 18.0 MiB | 28.1% | 0.305 ms | 12.56 ms | 2.4e-3 |
| nvfp4 | 18.0 MiB | 28.1% | 0.384 ms | 17.81 ms | 1.4e-3 |
| mxfp4 | 17.0 MiB | 26.6% | 0.373 ms | 17.90 ms | 1.5e-3 |

The errors are bf16-level (the kernel casts the dequantized tiles to bf16 for the dot, as bf16 attention does). The fused kernel is 20 to 50 times faster than the unfused path, but only q4_0 beats bf16 attention (about 1.2 times faster); fp8, nvfp4 and mxfp4 are level with it or slightly slower. A 4-bit cache reads about a quarter of the bytes, so a bandwidth-bound kernel should reach about 0.1 ms; this one is limited by the per-element decode work, so the saved bytes do not turn into saved time except for q4_0, whose decode is the cheapest. One layer, one GPU, one sequence length, decode of a single token; not run on the 3060, not inside a full model step, and not compared with llama.cpp's own q4_0 kernel.

## 8. f16-vs-f16 KLD with the 3050 under load (#60)

Q4_K_XL GGUF, 2 x 4096 Moby tokens, flags of the original run (`-ot exps=CPU`), llama.cpp on the 3050 while the 3060 ran the streamed accuracy job (section 9). Base pass then f16-cache pass: mean KLD 0.000000, maximum 0.000055, median 0.000000, same top-p 100.000% (`results/qwen4/followups/q4k_load/`). No reboot or driver error. The 0.053 is still not reproduced, with or without load on the other GPU, so it stays an unexplained one-off.

## 9. Paired per-question accuracy test (#59)

Same setup as section 4 (1000 questions per set, bf16, live routing, batch 32), rerun with per-question predictions saved (`kvs_mc.py --preds`). cfg1 is the 30.1% allocation, cfg2 the 27.7% allocation, each compared with the unquantized run on the same questions. "Lost" = right unquantized, wrong quantized; "gained" = the reverse. p is the exact two-sided McNemar test (`results/qwen4/followups/mcnemar.py`, output in `r59/mcnemar.txt`). Eight comparisons, no multiple-comparison correction.

| set | metric | config | changed | lost | gained | net | p |
|---|---|---|---|---|---|---|---|
| ARC-Easy | acc_norm | 30.1% | 37 | 11 | 17 | +0.6 | 0.345 |
| ARC-Easy | acc_norm | 27.7% | 41 | 14 | 19 | +0.5 | 0.487 |
| ARC-Easy | acc | 30.1% | 39 | 15 | 12 | -0.3 | 0.701 |
| ARC-Easy | acc | 27.7% | 39 | 16 | 13 | -0.3 | 0.711 |
| HellaSwag | acc_norm | 30.1% | 36 | 8 | 23 | +1.5 | 0.011 |
| HellaSwag | acc_norm | 27.7% | 42 | 13 | 21 | +0.8 | 0.229 |
| HellaSwag | acc | 30.1% | 29 | 12 | 10 | -0.2 | 0.832 |
| HellaSwag | acc | 27.7% | 27 | 15 | 7 | -0.8 | 0.134 |

No significant loss in either direction except one cell: HellaSwag acc_norm for the 30.1% allocation is significantly better than unquantized (+1.5 points, p = 0.011, uncorrected, so it is plausibly chance among eight tests). Flips are roughly balanced; the quantized configs lose and gain about as many questions as they change. The plain `acc` metric is slightly negative in all four of its cells that matter (-0.2 to -0.8 points, none significant). The largest possible real loss the data cannot exclude is about one point.

The unquantized baseline itself moved between runs: ARC-Easy 82.6 / 80.4 now against 82.1 / 80.1 in section 4, HellaSwag 56.6 / 73.7 against 56.2 / 74.1. Live routing is not bit-reproducible across runs, so run-to-run noise (0.3 to 0.5 points) is as large as most of the differences in the tables above.
