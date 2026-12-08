# Extra tests on Qwen3.5-0.8B (issues #25-#30)

Same allocations as `results/robustness.md`: A = 37.2% KV (`nvfp4:fp8:q4_0:fp8:fp8:q4_0 / nvfp4:fp8:nvfp4:nvfp4:nvfp4:fp8`), B 35.4%, C 33.6%, D 31.8%, U = uniform nvfp4 K / fp8 V (39.1%), N = uniform nvfp4 (28.1%). "+sink" keeps the first 4 tokens of K and V unquantized (format prefix `s4`, about 0.01% of a 32K cache).
Raw logs: `results/extra/`.

## #25 Attention-sink tokens in full precision (16 chunks, 2x8192 each)
| config | KV | mean top-1 | chunks under 97% | mean KL |
|---|---|---|---|---|
| A | 37.2% | 97.55 | 1 | 0.00214 |
| A + sink | 37.2% | 97.62 | 1 | 0.00200 |
| B | 35.4% | 97.32 | 7 | 0.00255 |
| B + sink | 35.4% | 97.46 | 2 | 0.00230 |
| C | 33.6% | 97.19 | 9 | 0.00287 |
| C + sink | 33.6% | 97.33 | 8 | 0.00257 |
| D | 31.8% | 96.92 | 11 | 0.00335 |
| D + sink | 31.8% | 97.09 | 9 | 0.00309 |
| U + sink | 39.1% | 97.12 | 10 | 0.00290 |
| N + sink | 28.1% | 95.43 | 14 | 0.00673 |

Sinks help every allocation by 0.07-0.17 points and about 8% of KL. B + sink is the new second-best: mean 97.46 with 2 of 16 chunks under 97%. Long context (moby, 2 windows): 32K A 97.21 -> 97.25 with sink, B 96.93 -> 97.08; 64K A 97.16 -> 97.23, B 96.83 -> 97.00.

## #26 Hadamard rotation (256-wide, before 4-bit quantization), moby chunk 0
| config | plain | Hadamard |
|---|---|---|
| A (37.2%) | 97.45 | 96.90 |
| B (35.4%) | 97.60 | 96.76 |
| C (33.6%) | 97.24 | 96.67 |
| N (28.1%) | 95.10 | 93.80 |
Negative: rotation makes it worse here (blocks of 16/32 already adapt to the local scale, rotating spreads the outliers across blocks). Last-layer V is still not 4-bit-safe.

## #27 Free-running greedy generation (30 prompts of 512 tokens, 192 new tokens, vs bf16)
| config | identical 64 | 128 | 192 | mean first divergence |
|---|---|---|---|---|
| U | 10/30 | 8/30 | 7/30 | 68 |
| A | 12/30 | 7/30 | 7/30 | 67 |
| B | 13/30 | 8/30 | 7/30 | 72 |
| C | 10/30 | 7/30 | 6/30 | 62 |
| N | 10/30 | 8/30 | 7/30 | 68 |
Greedy generation diverges at the first near-tie token for any cache error: all configs, including the 28% one, look the same. This test does not separate the configs; only about 1 in 4 sequences stays identical for 192 tokens.

## #28 Multiple-choice accuracy (500 questions each; standard error about 2.2 points)
| set | bf16 | U | A | B | B + sink | N |
|---|---|---|---|---|---|---|
| ARC-Easy acc | 63.8 | 63.4 | 62.6 | 63.2 | 63.8 | 63.8 |
| ARC-Easy acc_norm | 61.6 | 61.2 | 60.4 | 61.0 | 61.6 | 60.0 |
| ARC-Easy answers changed | - | 9 | 13 | 7 | 14 | 24 |
| HellaSwag acc | 42.4 | 42.0 | 42.6 | 41.8 | 42.4 | 41.8 |
| HellaSwag acc_norm | 49.2 | 49.4 | 48.8 | 49.6 | 49.0 | 48.8 |
| HellaSwag answers changed | - | 4 | 5 | 7 | 4 | 13 |
All allocations are within 1.2 points of bf16 (inside noise). 1-3% of answers change for the allocations, 5% for uniform nvfp4 on ARC-Easy.

## #29 Other domains (6 windows of 8192, top-1)
| config | KV | wikitext-2 | GSM8K text |
|---|---|---|---|
| U | 39.1% | 96.23 | 98.17 |
| A | 37.2% | 96.99 | 98.49 |
| A + sink | 37.2% | 97.19 | 98.59 |
| B | 35.4% | 96.68 | 98.39 |
| B + sink | 35.4% | 96.85 | 98.51 |
| C | 33.6% | 96.57 | 98.35 |
| D | 31.8% | 96.12 | 98.14 |
| N | 28.1% | 94.62 | 97.45 |
Wikitext is the hardest text seen (bf16 PPL higher, short paragraphs): A is at 96.99, just under 97 without sink. Math text is easy. No non-English text was tested (no small corpus on the server).

## #30 Longer context (moby, 2 windows)
| config | 32K | 64K |
|---|---|---|
| U | 96.55 | 96.47 |
| A | 97.21 | 97.16 |
| B | 96.93 | 96.83 |
| A + sink | 97.25 | 97.23 |
| B + sink | 97.08 | 97.00 |
128K ran out of memory on the 12 GB card (the linear-attention kernel allocation, not the cache); 64K is out of memory on the 8 GB card. No drift: 32K -> 64K changes top-1 by under 0.1 points.

## Not run
#31 (recent-token full-precision window) and #32 (per-channel K) need a real cache. 128K needs a larger GPU or chunked prefill.
