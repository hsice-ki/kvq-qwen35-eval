cd ~/Desktop/kvq
G=GPU-bc9dfa30-de29-428a-2662-4adf9ac506bf
for fl in "--freeze-routing" "--freeze-selection"; do t=$(echo $fl | sed 's/--freeze-//'); PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$G timeout 5000 flock -w 9000 /tmp/gpu-bc9dfa30.lock systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 ./venv/bin/python kvs_eval.py --dtype float32 --head-bf16 $fl --model ~/Desktop/models/Qwen4-35B-A3B-FP8 --text chunks/moby_4.txt --seq-len 8192 --windows 1 --configs "$(cat cfgs_Q4_e2e.txt)" --report q4diag/rep_$t.md > q4diag/$t.log 2>&1; done
