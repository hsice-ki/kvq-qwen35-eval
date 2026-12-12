# KV-cache quantization eval on Qwen3.5-0.8B

`kvq_eval.py` simulates a low-bit KV cache on Qwen3.5 without training. For every full-attention layer it quantizes and immediately dequantizes the keys (after RoPE) and the values, runs the model, and compares the output to the unquantized BF16 run.

Metrics: mean KL(ref || quant) per token (nats), KL on the first vs last quarter of the window (drift), top-1 agreement, and perplexity.

Only the 6 full-attention layers of Qwen3.5-0.8B have a KV cache. The Gated DeltaNet layers keep a fixed-size state and are not touched.

## How to run

```
python kvq_eval.py --text long.txt --seq-len 32768 --windows 4
```

- `python kvq_eval.py --selftest` checks the quantizers without a model.
- `./test_gpu.sh` runs every test on gpu-server's RTX 3060: the selftests of `kvq_eval.py`, `kvs_eval.py` and `kvq_qat.py`, plus `ci_real_model.py` on the real Qwen3.5-0.8B (hook exactness, format error ordering, exact fold of learned scales, window sanity).
- GitHub CI (`.github/workflows/check.yml`) only compiles the scripts and syntax-checks `test_gpu.sh`.
- Needs `torch`, `transformers`, and ideally `flash-linear-attention` and `causal-conv1d` (otherwise the DeltaNet layers use a slow fallback).
- The text file needs at least `seq-len x windows` tokens.

## Formats

| Format | Description | Stored bits/value |
|---|---|---|
| none | BF16 baseline | 16 |
| fp8 | FP8 E4M3 per element | 8 |
| q8_0 | llama.cpp q8_0, blocks of 32, fp16 scale | 8.5 |
| q4_0 | llama.cpp q4_0, blocks of 32, fp16 scale | 4.5 |
| nvfp4 | FP4 E2M1, FP8 E4M3 scale per 16 values | 4.5 |
| nvfp4g | same, plus per-tensor global scale | 4.5 |
| mxfp4 | FP4 E2M1, power-of-two scale per 32 values | 4.25 |

## Results

Setup: `Qwen3.5-0.8B`, bfloat16, RTX 3060, `moby.txt` (Project Gutenberg, *Moby Dick*), 4 windows of 32768 tokens. Raw logs are in `results/`.

| K/V | bits | KL | KL first 1/4 | KL last 1/4 | top-1 agree | PPL ref -> quant |
|---|---|---|---|---|---|---|
| q8_0/q8_0 | 8.5 | 0.00038 | 0.00038 | 0.00039 | 98.73% | 31.400 -> 31.398 |
| fp8/fp8 | 8.0 | 0.00084 | 0.00077 | 0.00090 | 98.11% | 31.400 -> 31.393 |
| nvfp4/q8_0 | 6.5 | 0.00311 | 0.00257 | 0.00361 | 96.51% | 31.400 -> 31.480 |
| q8_0/nvfp4 | 6.5 | 0.00487 | 0.00499 | 0.00491 | 95.52% | 31.400 -> 31.596 |
| nvfp4g/nvfp4g | 4.5 | 0.00753 | 0.00709 | 0.00815 | 94.39% | 31.400 -> 31.687 |
| nvfp4/nvfp4 | 4.5 | 0.00756 | 0.00716 | 0.00813 | 94.39% | 31.400 -> 31.673 |
| q4_0/q4_0 | 4.5 | 0.01347 | 0.01321 | 0.01391 | 92.52% | 31.400 -> 31.958 |
| mxfp4/mxfp4 | 4.25 | 0.01606 | 0.01477 | 0.01728 | 92.21% | 31.400 -> 31.784 |

Findings:

- `q8_0` and `fp8` are essentially lossless.
- `nvfp4` and `nvfp4g` are the only 4-bit formats under the 0.01 KL rule of thumb. `q4_0` and `mxfp4` are over it.
- Values are more sensitive than keys: `nvfp4/q8_0` (K nvfp4, V q8_0) beats `q8_0/nvfp4`.
- Drift: KL in the last quarter of the window is higher than in the first for `nvfp4` (+14%) and `mxfp4` (+17%). `q4_0` and the 8-bit formats are flat.
- The ranking is the same at 8192 and 32768 tokens. KL of the 4-bit formats grows a little with length.

Other runs in `results/`: `run.log` (alice29.txt, 4 x 8192 tokens), `run32k.log` (alice29.txt, 1 x 32768 tokens).

## VRAM saving

Per token, the KV cache stores `attention_layers x 2 (K and V) x kv_heads x head_dim` values. For Qwen3.5-0.8B that is 6 x 2 x 2 x 256 = 6144 values, or 12 KiB per token in BF16.

| Config | bits (avg K,V) | KV at 32768 tokens | Saving vs BF16 | KL (nats) | Top-1 agree | PPL change |
|---|---|---|---|---|---|---|
| none (BF16) | 16 | 384 MiB | 0% | 0 | 100% | 0% |
| q8_0 | 8.5 | 204 MiB | 46.9% | 0.00038 | 98.73% | -0.01% |
| fp8 | 8 | 192 MiB | 50.0% | 0.00084 | 98.11% | -0.02% |
| nvfp4/q8_0 | 6.5 | 156 MiB | 59.4% | 0.00311 | 96.51% | +0.26% |
| nvfp4 | 4.5 | 108 MiB | 71.9% | 0.00756 | 94.39% | +0.87% |
| nvfp4g | 4.5 | 108 MiB | 71.9% | 0.00753 | 94.39% | +0.91% |
| q4_0 | 4.5 | 108 MiB | 71.9% | 0.01347 | 92.52% | +1.78% |
| mxfp4 | 4.25 | 102 MiB | 73.4% | 0.01606 | 92.21% | +1.22% |

Quality columns come from the results table above (Moby Dick, 4 x 32768 tokens). KL is the mean KL divergence from the BF16 output, top-1 agree is how often the quantized model picks the same next token, and PPL change is the relative perplexity increase (baseline 31.400).

Saving = 1 - bits/16. Bits include the scales.

Important limits of this number:

- It is calculated, not measured. `kvq_eval.py` fake-quantizes (quantize then dequantize in BF16), so it uses no less VRAM while running. It measures quality loss only. A real saving needs a runtime that stores the packed format.
- It only covers the KV cache. Weights and the fixed DeltaNet state are unchanged, so total VRAM drops by much less, especially for short contexts.
- For scale, the planned Qwen4-35B-A3B has 40 layers; if every 4th is full attention (`full_attention_interval` = 4 in its config), that is 10 layers x 2 x 2 KV heads x 256 = 20 KiB per token in BF16. At 262144 tokens that is about 5 GiB, and about 1.4 GiB at 4.5 bits. This is an estimate from the config and has not been run.

## Not done

- Only one small model (0.8B) and two texts were tested, and 4-bit results may differ on larger models.
- Perplexity and KL on plain English text only. No long-context retrieval or task benchmarks.
- No real packed-KV runtime was tested, so there are no measured memory or speed numbers.

## Real packed KV cache (kvrt.py, kvrt_fused.py)

`kvrt.py` is a real cache for Qwen3.5 in Hugging Face transformers: the full-attention layers store K/V as packed `lm` codes (3 or 4 bit) plus one FP8 scale per block, with a bf16 sink and window. `kvrt_fused.py` is a Triton decode kernel that reads the packed codes directly, so no bf16 copy of the cache is built. Use a `*-kvsmooth-HF` model (learned scales folded in).

```
python kvrt.py --selftest && python kvrt_fused.py            # packing is bit-exact, kernel matches SDPA
python kvrt.py --model <kvsmooth dir> --text moby.txt --fmt "lm3:lm3:lm3_16:lm4:lm4:lm3_16/lm4_64" \
    --recent 64 --sink 4 --ctx 8192,32768,65536 --acc-ctx 8192 --decode 256 --fused
```

Measured on the RTX 3060 (MiB above the weights, bf16 cache vs packed cache with the fused kernel, `results/kvrt/`):

| model, format | context | KV stored | decode peak memory | decode ms/token |
|---|---|---|---|---|
| 0.8B, mixed lm3/lm4 | 8192 | 96.2 -> 24.4 (-74.7%) | 124.7 -> 54.9 (-56%) | 51.2 -> 53.0 |
| 0.8B, mixed lm3/lm4 | 32768 | 384.2 -> 94.5 (-75.4%) | 435.5 -> 123.7 (-72%) | 51.6 -> 53.3 |
| 0.8B, mixed lm3/lm4 | 65536 | 768.2 -> 188.0 (-75.5%) | 851.5 -> 217.5 (-74.5%) | 51.7 -> 53.8 |
| 2B, lm3_16/lm4 | 65536 | 768.2 -> 187.0 (-75.7%) | 851.5 -> 215.6 (-74.7%) | 52.3 -> 53.3 |

- Quality against the bf16 cache (8192-token prefill, then 256 teacher-forced decode steps): 0.8B top-1 98.1% (fused) and 97.3% (unfused), KL 0.0015; 2B top-1 99.2% and 98.4%, KL 0.004. This is about 256 tokens, so the top-1 noise is about 1 point. It agrees with the fake-quant eval above.
- The unfused path (dequantize, then normal attention) saves the same stored bytes but its decode peak is only 4-6% lower, because it builds a bf16 copy of the cache for each layer. The fused kernel removes that, and costs 2-4% more time per token than stock bf16 attention (0.8B, 200 timed steps after warm-up).
- Decode is launch-bound (a 0.8B step is about 4400 small kernels and the GPU is idle about half the time), so the cost of a decode path is its kernel count, not its GPU time. The fused path is three launches per layer (packed part, bf16 part, merge) plus two buffer writes; an earlier version used about 90 small torch ops per layer and was 14% slower.
- Prefill is not fused: it dequantizes per chunk, and its peak is dominated by the attention score matrix, so the prefill peak only drops about 32%.
- Window: it holds `recent` to `recent + evict` tokens (64 to 80), a little more than the eval's exact 64, because tokens are packed in chunks of 16.
- Not done: batch size above 1, other model sizes, speed comparison against a tuned bf16 kernel (the bf16 baseline here is stock SDPA), and a llama.cpp port.

### Fused prefill (#97)

`--fused` now also runs prefill chunks through a Triton kernel (`_prefill_attn`): a chunk of queries against the packed codes and the bf16 sink/window, causal by absolute position, online softmax. Stock prefill was the memory peak because transformers expands K/V of the whole context from 2 to 8 heads (`repeat_kv`) whenever a mask is passed; see `results/kvrt/prefill_profile.md`.

2B, taf3_128/taf3_128 r256 s4, RTX 3060, MiB above the weights (`results/kvrt/rt_2B_fused_prefill.log`):

| context | KV stored | prefill peak | decode peak | prefill seconds (bf16 / unfused / fused) |
|---|---|---|---|---|
| 8192 | 96.2 -> 23.3 (-75.8%) | 207.5 -> 91.0 (-56.1%) | 124.7 -> 57.0 (-54.2%) | 1.69 / 1.86 / 1.79 |
| 32768 | 384.2 -> 79.6 (-79.3%) | 724.0 -> 153.2 (-78.8%) | 435.5 -> 108.0 (-75.2%) | 9.13 / 11.31 / 10.55 |
| 65536 | 768.2 -> 154.6 (-79.9%) | 1412.5 -> 244.2 (-82.7%) | 851.5 -> 183.0 (-78.5%) | 24.44 / 32.96 / 30.69 |

- Against a bf16 path that avoids `repeat_kv` (`TRANSFORMERS_SDPA_FORCE_GQA=1`, prefill peak 899 MiB at 65536) the saving is 72.8%; what is left in the packed peak is the packed cache plus non-KV buffers both paths have.
- Accuracy against the bf16 cache (8192 prefill in chunks of 64, then 256 decode steps): fused top-1 96.48%, KL 0.00282; unfused prefill 97.66%, 0.00269 (`results/kvrt/rt_2B_prefill_dq.log`). Fused against unfused directly: 97.66%, KL 2.08e-3, against a bf16 SDPA-vs-eager noise floor of 98.44%, 1.96e-3 (`results/kvrt/cmp_prefill_dq.log`).
- Prefill time at 65536: bf16 24.5 s, unfused packed 32.9 s, fused 21.8 s (11% faster than bf16; 27.5 s before #102, 30.7 s before the tile tuning in `results/kvrt/prefill_tiles.md`). Each segment of 4096 packed tokens is dequantized once into a bf16 scratch (about 8 MiB) that all query tiles read; see `results/kvrt/prefill_dq.md`. At short context the fixed non-KV buffers dominate, so the prefill saving is smaller.

### Per-channel `taf` format in the runtime

At 128k and 256k context (6 windows x 512 decode steps per setup), plain `taf3_128` r256 beats the trained kvsmooth `lm3_16/lm4` r64: top-1 96.29% against 95.12% at 262144 tokens, with 604.6 against 745.0 MiB stored (bf16 3047.1). See `results/kvrt/long_context.md`. Per-channel format search: `results/perchannel/findings.md`.

`--fmt taf3_128/taf3_128`: per channel, 3-bit uniform levels with an FP8 minimum and FP8 step for every group of 128 tokens (KIVI-style, 3.125 bits per value). It needs no learned scales, so it runs on the plain models. Tokens are packed in whole groups of 128, so with `--recent 256` the bf16 window holds 256 to 384 tokens.

```
python kvrt.py --model <plain dir> --text moby.txt --fmt taf3_128/taf3_128 --recent 256 --sink 4 \
    --ctx 8192,32768,65536 --acc-ctx 8192 --decode 256 --fused
```

| model, format | context | KV stored | decode peak memory | decode ms/token |
|---|---|---|---|---|
| 2B, taf3_128 r256 | 8192 | 96.2 -> 23.3 (-75.8%) | 124.7 -> 57.5 (-54%) | |
| 2B, taf3_128 r256 | 32768 | 384.2 -> 79.6 (-79.3%) | 435.5 -> 108.3 (-75%) | 52.0 -> 55.2 |
| 2B, taf3_128 r256 | 65536 | 768.2 -> 154.6 (-79.9%) | 851.5 -> 183.0 (-78.5%) | 66.7 -> 69.7 (alone) |
| 0.8B, taf3_128 r256 | 65536 | 768.2 -> 154.6 (-79.9%) | 851.5 -> 184.0 (-78.4%) | 55.2 -> 56.8 (RTX 3050) |

- Against the lm formats above at 65536 tokens: 154.6 instead of 187-188 MiB stored (17% less), decode peak 183 instead of 216.
- Quality against the bf16 cache (8192 prefill, 256 decode steps, fused): 2B top-1 98.05% KL 0.0028; 0.8B top-1 97.66% KL 0.0018. The long-context fake-quant eval (3 windows of 32768): 2B 97.03 / 97.25 moby / wikitext, better than the trained lm3_16/lm4 model (96.92 / 96.89) at 20.2% instead of 24.4%.
- Speed: run alone, 2B fused at 65536 is 4.5% slower than bf16. With jobs on both GPUs at once it read 90.7 ms/token: decode is CPU launch-bound, so two processes slow each other.

