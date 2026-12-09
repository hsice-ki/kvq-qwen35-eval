cd ~/Desktop/kvq
G=GPU-bc9dfa30-de29-428a-2662-4adf9ac506bf
run(){ D=$1; L=$2; PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$G timeout 5000 flock -w 6000 /tmp/gpu-bc9dfa30.lock systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 ./venv/bin/python kvs_eval.py --dtype $D --head-bf16 --freeze-selection --freeze-routing --model ~/Desktop/models/Qwen4-35B-A3B-FP8 --text moby_tail.txt --seq-len $L --windows 1 --configs "$(cat cfgs_Q4_long.txt)" --report q4long/rep_${D}_$L.md > q4long/${D}_L$L.log 2>&1; }
run float32 24576; run bfloat16 16384; run bfloat16 32768
