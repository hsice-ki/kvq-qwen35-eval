# #71: Q4_K_XL cache rows against a clean f16 base, 3060 only
cd ~/Desktop/kvq/gg; mkdir -p q4k2
B=~/tensor-split-lab/llama.cpp/build/bin/llama-perplexity; export LD_LIBRARY_PATH=$(dirname $B)
export CUDA_VISIBLE_DEVICES=GPU-bc9dfa30-de29-428a-2662-4adf9ac506bf
M=~/Desktop/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
L="flock -w 9000 /tmp/gpu-bc9dfa30.lock"
C="-m $M -f moby_small.txt -c 4096 --chunks 2 -ngl 99 -ot exps=CPU -fa on"
$L $B $C -ctk f16 -ctv f16 --kl-divergence-base q4k2/base.kl > q4k2/base.log 2>&1
for t in f16 bf16 q8_0 q4_0; do $L $B $C -ctk $t -ctv $t --kl-divergence-base q4k2/base.kl --kl-divergence > q4k2/kl_$t.log 2>&1; done
