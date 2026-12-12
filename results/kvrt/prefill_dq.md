# Fused prefill: dequantize each packed segment once (#102)

Before: every program of `_prefill_attn` (one per KV head and tile of 64 query rows) dequantized the whole packed cache for its own rows. A 512-token chunk on the 2B (4 q heads per KV head) repeated each packed tile's dequantization 32 times.

Now `fused_prefill` walks the packed tokens in segments of `SEG = 4096`. For each segment it:

1. runs `_dq_seg`, which dequantizes the segment once into a bf16 scratch of [H, 4096, D] for K and V (8 MiB on the 2B);
2. runs `_prefill_attn` over that bf16 scratch with all query tiles, carrying the online-softmax state (acc, max, sum; 4 MiB fp32 for a 512 chunk) between segments.

The last launch also attends the bf16 sink and window and writes the output. No full-length bf16 copy of the cache is built.

## Kernel time per 512-token chunk at 64k (2B shapes, RTX 3060)

`bench_dq.log`; times are the whole `fused_prefill` call (dequantize kernels included). The SDPA baseline here is `scaled_dot_product_attention(..., enable_gqa=True)` with a mask, which skips the `repeat_kv` copy; stock transformers with `repeat_kv` takes 31.8 ms (`prefill_tiles.md`), so this is the stricter baseline.

| format K/V | stock SDPA (bf16, GQA, mask) | old (#101) | seg 2048 | **seg 4096** | seg 8192 | seg 16384 |
|---|---|---|---|---|---|---|
| taf3_128/taf3_128 | 27.83 ms | 40.42 ms | 26.37 | **25.67** | 25.31 | 25.14 |
| lm3_16/lm4 | 27.70 ms | 50.83 ms | 26.95 | **25.66** | 25.35 | 25.18 |
| extra memory during the call | | | +10 MiB | +14 MiB | +22 MiB | +38 MiB |

The new and old outputs differ by at most 1.2e-4. 4096 is the default: it is within 2% of the larger segments for a little over half their scratch. lm uses 4 warps now too (it used 8 before); the lm row above is timed with 4.

## 2B end to end (`rt_2B_prefill_dq.log`), taf3_128 r256, MiB above the weights

| context | prefill peak bf16 -> fused | prefill seconds bf16 / unfused / fused (before #102, `rt_2B_prefill_tiles.log`) |
|---|---|---|
| 8192 | 207.5 -> 91.0 | 1.69 / 1.86 / 1.67 (1.79) |
| 32768 | 724.0 -> 153.2 | 9.11 / 11.30 / 8.41 (9.81) |
| 65536 | 1412.5 -> 244.2 | 24.42 / 32.94 / 21.77 (27.54) |

The prefill peak, measured with the new code, is unchanged at every length: the extra 14 MiB during the attention call does not raise it.

## Accuracy (`cmp_prefill_dq.log`)

| comparison | top-1 | KL |
|---|---|---|
| unfused vs fused, 8192 prefill (chunks of 512) + 256 decode steps | 97.66% | 2.08e-3 (before #102: 97.66%, 2.02e-3, `prefill_profile.md`) |
| old vs new fused, same, chunks of 64 / 512 | 96.88% / 97.27% | 1.85e-3 / 1.84e-3 |
| noise floor: bf16 cache, SDPA vs eager attention | 98.44% | 1.96e-3 |

At the end of prefill (8192 and 32768 tokens), fused and unfused agree 100% on top-1.

## 2B at 260000 tokens (maximum context)

Prefill in chunks of 512, then 64 decode steps, RTX 3060. Logs: `rt_2B_256k_prefill_dq.log` (taf) and `rt_2B_256k_kvsmooth_prefill_dq.log` (kvsmooth model, lm). The "before #102" numbers are from `rt_2B_256k.log` and `rt_2B_256k_kvsmooth.log`.

| setup | prefill seconds bf16 / fused (before #102) | prefill peak bf16 -> fused (before) | fused top-1 / KL vs bf16 (before) |
|---|---|---|---|
| taf3_128 r256 | 255.1 / **204.6** (294.1) | 5485.7 -> 862.8 (862.8) | 93.75% / 0.00637 (93.75% / 0.00763) |
| kvsmooth lm3_16/lm4 r64 | 255.2 / **204.4** (359.1) | 5485.7 -> 1029.3 (1029.3) | 96.88% / 0.00539 (96.88% / 0.00564) |

At maximum context the fused prefill is now 20% faster than bf16 for both formats. The prefill peak is unchanged, and accuracy is the same or slightly better (64 decode steps, so one token is 1.6 points of top-1).

## 0.8B at 64k (RTX 3050, `rt_08B_prefill_dq.log`)

taf3_128 r256: prefill 22.57 s fused against 27.04 s bf16. Prefill peak is 1408.5 -> 243.0 MiB, decode peak 851.5 -> 184.0 MiB. Fused top-1 is 98.05% with KL 0.00168, against unfused 97.66% and 0.00172.
