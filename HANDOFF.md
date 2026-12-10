# HANDOFF: TurboQuant-style KV cache QAT

## Goal

On Qwen3.5-0.8B and 2B, find a KV-cache format plus training recipe with all of:
- top-1 agreement of at least 97%, measured against the **original** model with a bf16 cache
- task accuracy (ARC-Easy and HellaSwag multiple choice, plus passkey) of at least 97% of the original bf16 score
- KV cache under 25% of bf16 size (at most 4.0 bits per value, scales included)

Qwen4 is on hold (#80, #81). The plan is `docs/turboquant-qat-plan.md` on PR #79, with issues #74 to #78.

## Where things are

- Branch `turboquant-qat` (worktree `turbo-quant`), stacked on `ship-kvq-eval` (PR #58), because it needs `kvs_eval.py`, `kvs_mc.py` and `kvs_passkey.py`.
- Runs: `gpu-server:~/Desktop/kvq_qat` (scripts copied in, texts symlinked from `~/Desktop/kvq`, venv `~/Desktop/kvq/venv`). Use the 3060 only, one job at a time (see memory: the server rebooted under dual-GPU load).
- Results: `results/qat.md`.

## Done

- `kvq_eval.py`: added `tq2`, `tq3`, `tq4` formats (sign-randomized Hadamard per 256-wide head, fp16 norm, Gaussian Lloyd-Max codebook; b + 0.0625 bits). The selftest checks the MSE against Lloyd-Max theory. The selftest was already failing before this change (#82).
- `kvq_qat.py`: LoRA plus straight-through fake-quant QAT, with KL to the original model. Prints a `RESULT |` line.
- `kvs_mc.py` and `kvs_passkey.py`: new `--lora PATH` flag.

## In flight

- `runs/ptq.sh`: post-training screen of the tq and nvfp4 mixes on 0.8B, then 2B (8192 x 2 tokens of moby).

## Next

1. Pick under-25% formats from the post-training screen. Run QAT on 0.8B (LoRA on k and v, then q, k, v, o).
2. Run MC and passkey on the best adapters, against the original bf16 run.
3. Repeat on 2B.

## How to run

```
ssh gpu-server
cd ~/Desktop/kvq_qat
CUDA_VISIBLE_DEVICES=GPU-bc9dfa30-de29-428a-2662-4adf9ac506bf ../kvq/venv/bin/python kvq_qat.py \
  --model ~/Desktop/models/Qwen3.5-0.8B-HF --fmt tq4/tq3 --steps 300 --save runs/qat.pt
```
