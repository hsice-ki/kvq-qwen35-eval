#!/bin/sh
# usage: q4_val.sh UUID8 SEQ OUTDIR NAME...
cd ~/Desktop/kvq; U=$1; S=$2; O=$3; shift 3; mkdir -p $O
G=$(nvidia-smi -L | grep $U | sed "s/.*UUID: \(GPU-[^)]*\)).*/\1/")
for n in "$@"; do PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$G timeout 4000 flock -w 6000 /tmp/gpu-$U.lock systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 ./venv/bin/python kvs_eval.py --dtype float32 --head-bf16 --freeze-selection --freeze-routing --model ~/Desktop/models/Qwen4-35B-A3B-FP8 --text chunks/$n.txt --seq-len $S --windows 1 --configs "$(cat ${CFG:-cfgs_Q4_val.txt})" --report $O/rep_$n.md > $O/${n}_${TAG:-9}.log 2>&1; done
