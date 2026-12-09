cd ~/Desktop/kvq
while [ ! -s q4pk/hard_16384.md ] && ps -eo args | grep -q "[k]vs_passkey"; do sleep 15; done
G=GPU-bc9dfa30-de29-428a-2662-4adf9ac506bf
for L in 8192; do PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$G timeout 5000 flock -w 6000 /tmp/gpu-bc9dfa30.lock systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 ./venv/bin/python kvs_eval.py --dtype float32 --head-bf16 --freeze-selection --freeze-routing --model ~/Desktop/models/Qwen4-35B-A3B-FP8 --text moby_tail.txt --seq-len $L --windows 1 --configs "$(cat cfgs_Q4_long.txt)" --report q4long/rep_float32_$L.md > q4long/float32_L$L.log 2>&1; done
