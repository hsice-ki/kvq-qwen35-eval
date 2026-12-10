#!/bin/bash
# Run every test on gpu-server's RTX 3060: the three selftests plus the real Qwen3.5-0.8B checks (ci_real_model.py).
# One command from any checkout:  ./test_gpu.sh
# Copies this tree's *.py to a temp dir on the server, waits for the 3060 lock (one GPU job at a time), cleans up.
set -euo pipefail
cd "$(dirname "$0")"
GPU=GPU-bc9dfa30-de29-428a-2662-4adf9ac506bf  # RTX 3060
D=/tmp/kvq_test_$$
ssh gpu-server "mkdir -p $D"
trap 'ssh gpu-server "rm -rf $D"' EXIT
tar cf - *.py | ssh gpu-server "tar xf - -C $D"
ssh gpu-server "cd $D && export CUDA_VISIBLE_DEVICES=$GPU && P=~/Desktop/kvq/venv/bin/python && \
  timeout 3600 flock -w 3000 /tmp/gpu-$GPU.lock bash -c 'set -o pipefail; \
    \$0 kvq_eval.py --selftest | tail -1 && \$0 kvs_eval.py --selftest | tail -1 && \
    \$0 kvq_qat.py --selftest 2>/dev/null | tail -1 && \
    \$0 ci_real_model.py --model ~/Desktop/models/Qwen3.5-0.8B-HF --text ~/Desktop/kvq/wikitext.txt 2>/dev/null \
      | grep -E \"PASS|FAIL|CHECKS\"' \$P"
