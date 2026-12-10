#!/bin/sh
# usage: chunk_run.sh UUID8 NAME  -> evals finalists on chunks/NAME_0..7
cd ~/Desktop/kvq
CFG=$(sed -n 1p cfg_final.txt)
for i in 0 1 2 3 4 5 6 7; do
 CUDA_VISIBLE_DEVICES=$(nvidia-smi -L | grep $1 | sed "s/.*UUID: \(GPU-[^)]*\)).*/\1/") timeout 900 flock -w 600 /tmp/gpu-$1.lock ./venv/bin/python kvs_eval.py --model ~/Desktop/models/Qwen3.5-0.8B-HF --text chunks/$2_$i.txt --seq-len 8192 --windows 2 --configs "$CFG" --report chunks/rep_$2_$i.md > chunks/$2_$i.log 2>&1
done
