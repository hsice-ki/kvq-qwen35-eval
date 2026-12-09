cd ~/Desktop/kvq
G=GPU-bc9dfa30-de29-428a-2662-4adf9ac506bf
run(){ n=$1; f=$2; X=""; [ "$f" != base ] && X="--idx-fmt $f"; PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$G timeout 5000 flock -w 9000 /tmp/gpu-bc9dfa30.lock systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 ./venv/bin/python kvs_eval.py --dtype float32 --head-bf16 --freeze-routing $X --model ~/Desktop/models/Qwen4-35B-A3B-FP8 --text chunks/$n.txt --seq-len 8192 --windows 1 --configs "$(cat cfgs_Q4_e2e.txt)" --report q4idx/rep_${n}_$f.md > q4idx/${n}_$f.log 2>&1; }
for n in moby_4 moby_0 mix_3; do for f in fp8 q4_0 base; do [ $n = moby_4 ] && [ $f = base ] && continue; run $n $f; done; done
