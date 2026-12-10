cd ~/Desktop/kvq; mkdir -p q4pk
G=GPU-a3596feb-6327-e28d-a0b7-e40f17ecb4b1
for H in "" "--hard"; do T=easy; [ -n "$H" ] && T=hard; PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$G timeout 5000 flock -w 6000 /tmp/gpu-a3596feb.lock systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 ./venv/bin/python kvs_passkey.py --model ~/Desktop/models/Qwen4-35B-A3B-FP8 --text moby_tail.txt --lengths 4096 --depths 0.1,0.5,0.9 --trials 4 $H --configs "$(cat cfgs_Q4_pk.txt)" --report q4pk/$T.md > q4pk/$T.log 2>&1; done
