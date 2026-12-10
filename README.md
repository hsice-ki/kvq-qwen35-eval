# KV-cache quantization eval on Qwen3.5-0.8B

`kvq_eval.py` simulates a low-bit KV cache on Qwen3.5 without training. For every full-attention layer it quantizes and immediately dequantizes the keys (after RoPE) and the values, runs the model, and compares the output to the unquantized BF16 run.

Metrics: mean KL(ref || quant) per token (nats), KL on the first vs last quarter of the window (drift), top-1 agreement, and perplexity.

Only the 6 full-attention layers of Qwen3.5-0.8B have a KV cache. The Gated DeltaNet layers keep a fixed-size state and are not touched.

## How to run

```
python kvq_eval.py --text long.txt --seq-len 32768 --windows 4
```

- `python kvq_eval.py --selftest` checks the quantizers without a model. CI (`.github/workflows/selftest.yml`) runs it plus `kvs_eval.py --selftest` and `kvq_qat.py --selftest` on every PR and every push to main, on CPU. These are quick unit checks only.
- `./test_gpu.sh` runs every test on gpu-server's RTX 3060: the three selftests plus `ci_real_model.py` on the real Qwen3.5-0.8B (hook exactness, format error ordering, exact fold of learned scales, window sanity). Real-model and GPU tests run locally like this, never in CI.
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
