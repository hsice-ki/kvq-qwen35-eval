# HANDOFF: TurboQuant-style KV cache QAT

## Goal

On Qwen3.5-0.8B and 2B, find a KV-cache format plus training recipe with all of:
- top-1 agreement of at least 97% against the original model with a bf16 cache
- task accuracy of at least 97% of bf16
- KV cache under 25% of bf16

Qwen4 is on hold (#80, #81).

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
