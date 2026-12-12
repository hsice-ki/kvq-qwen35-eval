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

Floor: packed storage plus the non-KV buffers present in every mode (about 60 to 90 MiB), so about 215 to 245 MiB.
