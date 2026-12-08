# Robustness checks for the per-layer K/V format result (issues #17-#22, #24)

Model Qwen3.5-0.8B (bf16), fake-quantized K/V, top-1 = agreement with the unquantized model's argmax. Raw logs and the helper scripts used are in `results/robustness/`.

## #17 Many disjoint chunks
moby.txt and mix.txt (moby + python stdlib code + docs + prose) each split in 8 chunks, 2 windows of 8192 tokens per chunk, 16 chunks per config. Mix chunks 0-2 are moby text, so they overlap the moby chunks in content (not in tokens evaluated). Chunk 0 of moby contains the calibration window.

| config | KV | mean top-1 | min | std | chunks under 97% | mean KL |
|---|---|---|---|---|---|---|
| uniform nvfp4 K / fp8 V | 39.1% | 97.06 | 96.46 | 0.73 | 10 of 16 | 0.00305 |
| per-layer A | 37.2% | 97.55 | 96.97 | 0.62 | 1 of 16 | 0.00214 |
| per-layer B | 35.4% | 97.32 | 96.68 | 0.66 | 7 of 16 | 0.00255 |
| per-layer C | 33.6% | 97.19 | 96.58 | 0.71 | 9 of 16 | 0.00287 |
| per-layer D | 31.8% | 96.92 | 96.28 | 0.77 | 11 of 16 | 0.00335 |
| uniform nvfp4 | 28.1% | 95.35 | 94.09 | 1.36 | 14 of 16 | 0.00699 |

Only allocation A (37.2%) holds 97% on nearly every chunk. B and C hold it on average but a single 16K sample falls under 97% more often than not. The uniform 39.1% config is under 97% on 10 of 16 chunks, so allocation A is better and smaller.

## #18 Calibration text
Sensitivity scan repeated on code_tail.txt (`sens_code.log`) and knapsack rerun. The code-calibrated allocations at 37.2/33.6/31.8% share the same V pattern (last-layer V stays fp8) and differ in K by one or two layers. Evaluated on the 8 moby chunks:

| size | calibrated on moby (mean top-1) | calibrated on code (mean top-1) |
|---|---|---|
| 37.2% | 97.18 | 97.14 |
| 33.6% | 96.75 | 96.73 |
| 31.8% | 96.45 | 96.51 |

The allocation is not overfit to the calibration text.

## #19 32K context
moby.txt, 4 windows of 32768 tokens (`long32k_moby.log`):

| config | KV | top-1 | KL first 1/4 | KL last 1/4 |
|---|---|---|---|---|
| uniform nvfp4 K / fp8 V | 39.1% | 96.51 | 0.00271 | 0.00373 |
| per-layer A | 37.2% | 97.12 | 0.00204 | 0.00230 |
| per-layer B | 35.4% | 96.84 | 0.00232 | 0.00280 |
| per-layer C | 33.6% | 96.55 | 0.00264 | 0.00326 |
| per-layer D | 31.8% | 96.26 | 0.00303 | 0.00379 |
| uniform nvfp4 | 28.1% | 94.39 | 0.00710 | 0.00806 |

Allocation A still holds 97% (97.12) with drift last/first = 1.13. The others drop 0.2-0.5 points relative to 8K.

## #20 Passkey retrieval
Teacher-forced, key hidden at depths 10-90%. Easy (5-digit key stated twice, 4K/16K/32K, 150 trials per config): every config including uniform nvfp4 scored 150/150. Hard (8-digit key stated once, 4K/16K, 200 trials): bf16 198/200, uniform nvfp4/fp8 199, nvfp4/nvfp4 199, A 199, B/C/D 198. This task does not separate the formats; no config loses retrieval.

## #21 Sharing on top of the allocation
Plan 0-1-1-3-4-5 (layer 2 takes layer 1) with the trained checkpoints (LoRA rank 16), first two moby windows (`share_alloc.log`):

| checkpoint | no format (83.3%) | allocation A (32.6%) | B (30.7%) | C (28.9%) |
|---|---|---|---|---|
| a_s1_900 | 93.41 | 93.10 | 92.99 | 93.00 |
| a_s1_q (trained with nvfp4 STE) | 92.90 | 92.75 | 92.60 | 92.58 |
| a_s1 | 92.94 | 92.79 | 92.67 | 92.64 |

The formats cost only 0.1-0.4 points on top of sharing, but the share itself costs about 4 points. Without sharing, 33.6% gives 97.2% on the same text. Sharing + formats reaches 28.9-32.6% only at about 93%, so it does not meet 97%. (Without --lora-rank 16 the eval-only loader skips the LoRA and gives about 90%; that is a footgun in kvs_train.py, not a result.)

## #24 Local search
Greedy descent from allocation A on code_tail (shrink the component with least top-1 lost per bit saved, 8 steps; `ls.log`), then the path validated on 12 chunks (moby 0-7, mix 3-6):

| KV | mean top-1 | min | chunks under 97% |
|---|---|---|---|
| 37.2% (A, same chunks) | 97.58 | - | - |
| 35.4% | 97.34 | 96.70 | 7 of 12 |
| 33.5% | 96.96 | 96.10 | 8 of 12 |
| 31.6% | 96.75 | 95.95 | 8 of 12 |
| 29.7% | 96.28 | 95.43 | 9 of 12 |
| 27.9% | 95.11 | 93.83 | 11 of 12 |

The code-calibrated search overstates quality (it showed 97.6-98.2% on code text). No config below 37.2% gets a 97% mean with margin. Last-layer V going to nvfp4 (27.9% step) drops about 1.2 points.

## Conclusion
Allocation A (`none+nvfp4:fp8:q4_0:fp8:fp8:q4_0/nvfp4:fp8:nvfp4:nvfp4:nvfp4:fp8`, 37.2% KV) is the only one that holds 97% across 16 chunks, 32K context and a second calibration text. Nothing found reaches 50% saving (<=50% KV) with 97%+ other than this 62.8% saving, i.e. the target "50% cache and >97%" is met: 37.2% KV is a 62.8% saving.

Not run: #22 (real packed cache memory and speed, needs an implementation), #23 (larger models, needs a download over 1 GB), other seeds (the quantization path has no random component; adapters not retrained).
