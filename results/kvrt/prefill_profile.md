# What the prefill memory peak is made of (#97)

Qwen3.5-2B, 65536-token prefill in chunks of 512, RTX 3060. Every CUDA allocation was recorded
(`torch.cuda.memory._record_memory_history`), the trace replayed to the peak, and the blocks alive at that moment
grouped by the line that allocated them. MiB above the weights.

| allocated at | bf16 (stock) | packed taf3_128, unfused prefill | packed, fused prefill | bf16, `TRANSFORMERS_SDPA_FORCE_GQA=1` |
|---|---|---|---|---|
| SDPA call (`modeling_qwen3_5.py:882`): K/V `repeat_kv` to 8 heads (2 x 256 MiB) + mask | 582 | 582 | 0 | 70 (mask, output) |
| KV storage (DynamicCache cat / packed buffers) | 768 | 150 | 150 | 768 |
| full-length bf16 cat of sink + dequantized + window (`kvrt.py` update) | 0 | 128 | 0 | 0 |
| chunk activations (`modeling_qwen3_5.py:1347`) | 32 | 32 | 32 | 32 |
| everything else (DeltaNet states 18, conv / fla / eviction temporaries; peak minus the rows above) | 30 | 34 | 62 | 29 |
| **peak** | **1412** | **926** | **244** | **899** |

Why the stock path is so large: chunked prefill passes an attention mask, and with a mask transformers turns off
SDPA's GQA mode (`use_gqa_in_sdpa`) and calls `repeat_kv`, so for each layer the whole context's K and V are copied
from 2 to 8 heads. The fused prefill kernel (`kvrt_fused._prefill_attn`) attends a query chunk against the packed
codes and the bf16 sink/window directly, so neither that copy nor the dequantized cat exists.

Against #97's acceptance 2 (packed stored KV + the non-KV temporaries of the bf16 run = 154.6 + 62 = about 217 MiB),
the fused peak of 244 MiB is 12.7% over, so about 10% is narrowly missed. The extra is mostly DeltaNet conv / fla
temporaries alive at the fused peak (62 vs 30 MiB in "everything else"); the bf16 buffer holding a whole 512-token
chunk before eviction is about 11 MiB of it (6 layers x 900 tokens x K,V).

Fused vs unfused prefill on the same packed cache (2B, taf3_128 r256, `cmp_prefill` check, not committed):

| run | top-1 agreement | KL |
|---|---|---|
| final prefill logits, 8192 tokens, chunk 64 / 512; 32768 tokens, chunk 512 | 100% / 100% / 100% | 1.5e-3 / 2.6e-3 / 2.2e-3 |
| 8192 prefill (chunk 512) + 256 decode steps | 97.66% | 2.0e-3 |
| noise floor: plain bf16 cache, SDPA vs eager attention, same run | 98.44% | 2.0e-3 |

The fused path differs from the unfused one by as much as swapping stock attention kernels does.
