# HANDOFF: TurboQuant-style KV cache QAT

## Goal

On Qwen3.5-0.8B and 2B, find a KV-cache format plus training recipe with all of:
- top-1 agreement of at least 97%, measured against the **original** model with a bf16 cache
- task accuracy (ARC-Easy and HellaSwag multiple choice, plus passkey) of at least 97% of the original bf16 score
- KV cache under 25% of bf16 size, scales included

Qwen4 is on hold (#80, #81). The plan is `docs/turboquant-qat-plan.md` on PR #79, with issues #74 to #78.

## Where things are

- Branch `turboquant-qat` (worktree `turbo-quant`), stacked on `ship-kvq-eval` (PR #58), because it needs `kvs_eval.py`, `kvs_mc.py` and `kvs_passkey.py`.
- Runs: `gpu-server:~/Desktop/kvq_qat` (scripts copied in, texts symlinked from `~/Desktop/kvq`, venv `~/Desktop/kvq/venv`). Use the 3060 only, one job at a time. Every run appends a `RESULT |` line to `runs/results.txt`.
- Results write-up: `results/qat.md`.

## Findings so far

1. TurboQuant's rotation hurts on Qwen3.5 (#83). Non-rotated `lm3`/`lm4` (absmax FP8 scale per 32 values plus a Gaussian Lloyd-Max codebook) beats `tq` and nvfp4.
2. A bf16 recent window of 64 to 128 tokens plus 4 bf16 sink tokens is needed. `lm` without the sinks collapses, because the codebook has no zero level.
3. LoRA QAT barely helps (+0.3 at best) and drifts the model.
4. **Learned equivalent channel scaling (`--smooth`) works.** It folds into k_norm/q_norm and v_proj/o_proj, with zero drift. On 0.8B lm3/lm4 r128 s4 (24.7%): moby top-1 96.80 -> 97.25, wikitext 95.84 -> 96.62.
5. Task accuracy (multiple choice and passkey) is at least 97% of bf16 in every case tested. It is not the binding constraint.

## In flight

- `runs/s2.sh`: smooth on 2B lm3_16/lm4 r64 s4, 0.8B lm3_16/lm4 r64 s4, and 2B lm3/lm4 r128 s4.
- `runs/n1.sh`: repeat-run noise check (the same config gave different numbers in two runs).

## Next

- Run multiple choice and passkey with the smooth checkpoints (`--lora runs/s*.pt` loads and folds them).
- Try smooth plus LoRA, and longer smooth training, if wikitext is still short of 97.
- Open the findings PR.

## How to run

```
ssh gpu-server
cd ~/Desktop/kvq_qat
CUDA_VISIBLE_DEVICES=GPU-bc9dfa30-de29-428a-2662-4adf9ac506bf ../kvq/venv/bin/python kvq_qat.py \
  --model ~/Desktop/models/Qwen3.5-0.8B-HF --fmt lm3/lm4 --recent 128 --sink 4 --targets "" --smooth --lr 1e-2 --save runs/s.pt
```
