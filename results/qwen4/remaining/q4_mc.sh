cd ~/Desktop/kvq
# usage: q4_mc.sh UUID8 FULLUUID NAME ARGS...
U=$1; G=$2; N=$3; shift 3
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$G timeout 9000 flock -w 9000 /tmp/gpu-$U.lock systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 ./venv/bin/python kvs_mc.py --model ~/Desktop/models/Qwen4-35B-A3B-FP8 --n 200 --batch 32 --configs "$(cat cfgs_Q4_mc.txt)" --report q4mc/$N.md "$@" > q4mc/$N.log 2>&1
