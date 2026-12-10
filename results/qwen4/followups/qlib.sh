# qr UID8 FULLUID LOG ARGS...   (python args after the log path)
M=~/Desktop/models/Qwen4-35B-A3B-FP8
qr(){ U=$1; G=$2; LOG=$3; shift 3; PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$G timeout 20000 flock -w 90000 /tmp/gpu-$U.lock systemd-run --user --scope -q -p MemoryMax=${MEMMAX:-24G} -p MemorySwapMax=0 ./venv/bin/python "$@" > $LOG 2>&1; }
D60="bc9dfa30 GPU-bc9dfa30-de29-428a-2662-4adf9ac506bf"
D50="a3596feb GPU-a3596feb-6327-e28d-a0b7-e40f17ecb4b1"
