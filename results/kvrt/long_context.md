# 2B at 128k and 256k context: untrained taf versus trained kvsmooth

Two finished setups on Qwen3.5-2B, both with the fused prefill and decode kernels, RTX 3060:

- **taf**: plain model, `taf3_128/taf3_128`, recent 256, sink 4. No training.
- **kvsmooth**: `Qwen3.5-2B-kvsmooth-HF` (learned per-channel K/V scales folded into the weights), `lm3_16/lm4`, recent 64, sink 4.

The two differ in format, window and model, so this compares two finished setups. It does not isolate what training adds.

## Accuracy

Six windows per setup: moby at offset 0, wikitext at token offsets 0 and 1,200,000, each at 131072 and 262144 tokens of context. Each window is prefilled in chunks of 512 and then decoded for 512 teacher-forced steps. Each setup is compared against its own model with a bf16 cache. Logs: `long_taf.log`, `long_kvsmooth.log`.

| window | context | taf top-1 | taf KL | kvsmooth top-1 | kvsmooth KL |
|---|---|---|---|---|---|
| moby 0 | 131072 | 95.70 | 0.00526 | 96.68 | 0.00408 |
| moby 0 | 262144 | 94.73 | 0.00552 | 94.14 | 0.00554 |
| wiki 0 | 131072 | 98.05 | 0.00242 | 97.07 | 0.00279 |
| wiki 0 | 262144 | 97.07 | 0.00384 | 95.12 | 0.00544 |
| wiki 1.2M | 131072 | 96.88 | 0.00255 | 96.48 | 0.00456 |
| wiki 1.2M | 262144 | 97.07 | 0.00576 | 96.09 | 0.00680 |
| **mean** | 131072 | **96.88** | **0.00341** | 96.74 | 0.00381 |
| **mean** | 262144 | **96.29** | **0.00504** | 95.12 | 0.00593 |

taf is ahead at both lengths, by 0.1 top-1 at 128k and 1.2 at 256k, with lower KL in 5 of 6 windows. Both lose about 1 point of top-1 from 128k to 256k. An earlier single 64-step run at 260000 tokens (`rt_2B_256k*.log`) had kvsmooth ahead (96.88 against 93.75); with 64 steps one token is 1.6 points, and the 3072-step result above replaces it.

## Memory at 260000 tokens

MiB above the weights, from `rt_2B_256k.log` (taf) and `rt_2B_256k_kvsmooth.log` (kvsmooth):

| | bf16 | taf fused | kvsmooth fused |
|---|---|---|---|
| KV stored | 3047.1 | 604.6 (-80.2%) | 745.0 (-75.6%) |
| prefill peak | 5485.7 | 862.8 (-84.3%) | 1029.3 (-81.2%) |
| decode peak | 3320.3 | 633.0 (-80.9%) | 773.5 (-76.7%) |
| prefill seconds | 254 | 294 | 359 |

These prefill times are from before #102. With the segmented dequantization of #102 both take about 204 s at 260000 tokens (`prefill_dq.md`).

## How it was run

`longeval_script.txt` is the script (scratch, run from the server directory next to `kvrt.py`, `moby.txt` and `wikitext.txt`):

```
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python longeval.py --model <Qwen3.5-2B-HF> --fmt taf3_128/taf3_128 --recent 256
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python longeval.py --model <Qwen3.5-2B-kvsmooth-HF> --fmt lm3_16/lm4 --recent 64
```

Without `expandable_segments` the bf16 reference at 262144 runs out of memory on the 12 GB card after a 131072 window (fragmentation).
