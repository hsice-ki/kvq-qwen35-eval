# Per-channel KV formats (target: cache at 20% or less, top-1 loss under 3%)

Moved from HANDOFF.md. Raw `RESULT |` lines: `results.txt`. 0.8B, r64 s4, size at 8192 tokens:

| config | size | training | moby / wikitext top-1 |
|---|---|---|---|
| lm3/lm3 (per token) | 21.0% | none / --smooth 300 | 95.49 / 94.41 -> 96.51 / 95.74 |
| lm3:lm3:lm3:lm4:lm4:lm3/lm3 | 22.0% | --smooth 300 | 96.96 / 96.36 |
| same | 22.0% | --smooth + full-rank q,k,v,o deltas, wlr 3e-6 | 96.73 / 96.22 (no gain; 2e-5 and 1e-4 diverge) |
| tlm3/tlm3 (per channel, blocks of 32 tokens) | 21.0% | none | 96.14 / 95.59 |
| **ta3_128/ta3_128** (asymmetric per channel, KIVI-style) | 21.0% | none | **96.99 / 96.37** |
| **ta3_64/ta3_64** | 22.5% | none | **97.43 / 96.76** |
| any one layer at ta2_128, rest ta3_128 | 20.5% | none | 0.2 to 1.2 lower; K0, V0, V2 cheapest; K3, K4, V3, V4 worst |

Findings: per-channel (along-token) blocks beat per-token blocks by about +1 top-1 at the same bits, with no
training. Weight QAT (full-rank deltas) and learning-rate / step changes add nothing over --smooth. --smooth cannot
help per-channel formats (a per-channel scale cancels inside a per-channel block). Cross-layer sharing was already
ruled out (results/train_share*.log: one shared pair costs about 7 points even after training).

Long-context check (32768 tokens, 3 windows each of moby and wikitext; size at 32768 tokens):

| model | config | training | size | moby / wikitext top-1 |
|---|---|---|---|---|
| 0.8B | taf3_128/taf3_128 r256 s4 | none | 20.2% | 96.74 / 96.79 |
| 0.8B | kvsmooth model, lm3:lm3:lm3_16:lm4:lm4:lm3_16/lm4_64 r64 s4 (old best) | --smooth | 24.5% | 96.94 / 96.67 |
| **2B** | **taf3_128/taf3_128 r256 s4** | **none** | **20.2%** | **97.03 / 97.25** |
| 2B | kvsmooth model, lm3_16/lm4 r64 s4 (old best) | --smooth | 24.4% | 96.92 / 96.89 |

QAT on a 2-bit mix (ta2 on K0, V0, V2) with full-rank deltas: 95.99 / 95.24 -> 96.18 / 95.23 (nothing).
Asymmetric Lloyd-Max levels (tal) are no better than uniform (taf). All RESULT lines: results/perchannel/results.txt.
Runtime done (kvrt.py / kvrt_fused.py take taf<b>_<blk>): 2B taf3_128 r256 at 65536 tokens stores 154.6 MiB
vs 768.2 bf16 (-79.9%), decode peak 183.0 vs 851.5 MiB, fused decode 4.5% slower than bf16 (results/kvrt/rt_*_taf*.log).
Fused prefill (#97, branch fused-prefill): 2B taf3_128 r256 prefill peak at 65536 tokens 1412.5 -> 244.2 MiB (-82.7%),
-78.8% at 32768; profile in results/kvrt/prefill_profile.md. Prefill 12% slower than bf16 after tile tuning (#101).

256k follow-up: `results/kvrt/long_context.md`.
