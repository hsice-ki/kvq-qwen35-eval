# HANDOFF: TurboQuant-style KV cache QAT

## Goal

On Qwen3.5-0.8B and 2B, find a KV-cache format plus training recipe with all of:
- top-1 agreement of at least 97% against the original model with a bf16 cache
- task accuracy of at least 97% of bf16
- KV cache under 25% of bf16

Qwen4 is on hold (#80, #81).

## In flight (branch `qat-fullrank`): cache at 20% or less, top-1 loss under 3%, 0.8B first

Server dir `gpu-server:~/Desktop/kvq_full` (its own copies of kvq_qat.py / kvq_eval.py; texts symlinked from
kvq_qat). Both GPUs run 0.8B jobs at once (3050: seq 512 for full-rank training, it runs out of memory at 1024).
Logs: `runs/*.log`, `RESULT |` lines. 0.8B, r64 s4, size at 8192 tokens:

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
-78.8% at 32768; profile in results/kvrt/prefill_profile.md. Prefill 26% slower than bf16 (tiles untuned).
Old next: a real packed runtime for taf (needs grouping 128 tokens before quantizing, which the bf16 window covers),
task accuracy (kvs_mc.py) for 2B taf3_128 r256, more windows to shrink the noise (about ±0.2 top-1).

New code: `kvq_eval.py` formats tlm<b>[_blk], ta<b>_<blk> (bf16 min/step), taf<b>_<blk> (FP8 min/step),
n<fmt> (per-token FP8 pre-scale, hurts ta); `kvq_qat.py --rank 0` full-rank deltas, `--wlr`, adapters attached
before KVShare (v_proj adapters used to skip the V quantizer), Smooth.fold scales v/o adapters too.

## Status: target reached (PR #86, stacked on #58)

| model | config | size | moby / wikitext top-1 | tasks |
|---|---|---|---|---|
| 2B | lm3_16/lm4, r64 s4, learned scales (`runs/s2a.pt`) | 24.8% | 97.68 / 97.31 | all at least 99% of bf16 |
| 0.8B | lm3:lm3:lm3_16:lm4:lm4:lm3_16 / lm4_64, r64 s4, learned scales, 600 steps (`runs/s5d.pt`) | 24.98% | 97.38 / 97.02 | all at least 98% of bf16 |

The 0.8B wikitext margin (0.02) is inside the ±0.2 top-1 noise band (#85).

The recipe:
1. Non-rotated `lm` codebook formats. TurboQuant rotation hurts here (#83).
2. A bf16 window of 64 recent tokens plus 4 sink tokens.
3. Learned per-channel K/V scales folded into k_norm/q_norm and v_proj/o_proj (`--smooth`). This gives zero drift.

LoRA QAT and learned codebooks did not help. Details are in `results/qat.md`.

## Where things are

- Branch `turboquant-qat`. Runs are in `gpu-server:~/Desktop/kvq_qat/runs` (the `RESULT |` lines are in `results.txt`, checkpoints in `*.pt`). Use the 3060 only, one job at a time.

## Open

- Widen the 0.8B margin: per-layer allocation search with learned scales, or more training data.
- #82 (selftest already failing), #83, #84, #85 (side findings).
- A real packed runtime for `lm` formats. Sizes are calculated, not measured.
- `kvs_mc.py` / `kvs_passkey.py` cannot load `--codebook` checkpoints.

## How to run

```
ssh gpu-server
cd ~/Desktop/kvq_qat
CUDA_VISIBLE_DEVICES=GPU-bc9dfa30-de29-428a-2662-4adf9ac506bf ../kvq/venv/bin/python kvq_qat.py \
  --model ~/Desktop/models/Qwen3.5-2B-HF --fmt lm3_16/lm4 --recent 64 --sink 4 --targets "" --smooth \
  --lr 1e-2 --steps 300 --seq-len 1024 --accum 8 --save runs/s.pt
```
