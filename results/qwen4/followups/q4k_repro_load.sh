# #60: f16 vs f16 KLD with llama.cpp on the 3050 while the 3060 runs a streaming eval job
cd ~/Desktop/kvq/gg; mkdir -p load
B=~/tensor-split-lab/llama.cpp/build/bin/llama-perplexity; export LD_LIBRARY_PATH=$(dirname $B)
export CUDA_VISIBLE_DEVICES=GPU-a3596feb-6327-e28d-a0b7-e40f17ecb4b1
M=~/Desktop/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
L="flock -w 9000 /tmp/gpu-a3596feb.lock"
C="-m $M -f moby_small.txt -c 4096 --chunks 2 -ngl 99 -ot exps=CPU -fa on"
$L $B $C -ctk f16 -ctv f16 --kl-divergence-base load/l.kl > load/base.log 2>&1
$L $B $C -ctk f16 -ctv f16 --kl-divergence-base load/l.kl --kl-divergence > load/f16.log 2>&1
