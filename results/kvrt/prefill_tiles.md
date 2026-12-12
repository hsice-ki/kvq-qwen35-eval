# Prefill kernel tile sizes (`kvrt_fused.fused_prefill`)

RTX 3060, 2B attention shapes (2 KV heads, 8 q heads, head dim 256), one 512-token prefill chunk against a packed
cache, kernel time from `triton.testing.do_bench` (warm-up 5, 40 reps). Swept BM (query rows per program) 16/32/64/128,
BT (tokens per tile) 16/32/64, warps 4/8, stages 1/2; BM128 and most 2-stage configs run out of shared memory or
registers. Outputs of every config agree with the old one within 5e-4.

Best configs found (ms per layer per chunk):

| format K/V | packed tokens | old BM32 BT16 w4 | BM64 BT32 w4 | BM64 BT32 w8 |
|---|---|---|---|---|
| taf3_128 / taf3_128 | 7808 | 6.79 | **5.72** | 7.97 |
| taf3_128 / taf3_128 | 32384 | 24.54 | **20.33** | 28.58 |
| taf3_128 / taf3_128 | 65152 | 48.7 | **40.4** | 57.1 |
| lm3_16 / lm4 | 7932 | 8.30 | 7.81 | **7.25** |
| lm3_16 / lm4 | 32508 | 29.98 | 28.04 | **25.75** |
| lm3_16 / lm4 | 65276 | 59.9 | 56.1 | **51.3** |
| taf3_64 / lm4 | 65216 | 59.3 | **56.3** | 60.4 |
| lm3_16 / taf4_128 | 65152 | 50.4 | **43.5** | 51.2 |

New defaults: BM64 BT32 one stage, 8 warps when both formats are lm, 4 when either is taf (-5% to -17% kernel time).
For reference, stock transformers on a bf16 cache (repeat_kv + masked SDPA) takes 4.2 / 16.1 / 31.8 ms at
8192 / 32768 / 65536 tokens for the same shape; the packed kernel also has to dequantize every tile.
Base-2 softmax (exp2) made no measurable difference at the tuned config and was left out.

End to end (2B, taf3_128 r256, `kvrt.py --fused`, prefill seconds, bf16 / unfused packed / fused):

| context | before (#99) | after |
|---|---|---|
| 32768 | 9.13 / 11.31 / 10.55 | 9.11 / 11.25 / 9.81 |
| 65536 | 24.44 / 32.96 / 30.69 | 24.52 / 32.90 / 27.47 |

Memory and accuracy are unchanged (prefill peak 244.2 MiB at 65536; top-1 98.44% KL 0.00274 vs bf16).

Superseded by #102 (`prefill_dq.md`): the kernel no longer dequantizes per query tile, and uses BM64 BT32 4 warps for all formats.
