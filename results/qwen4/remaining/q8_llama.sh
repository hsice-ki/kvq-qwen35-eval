cd ~/Desktop/kvq/gg
B=~/tensor-split-lab/llama.cpp/build/bin/llama-perplexity; export LD_LIBRARY_PATH=~/tensor-split-lab/llama.cpp/build/bin
M=~/Desktop/models/Qwen4-35B-A3B-GGUF/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf
export CUDA_VISIBLE_DEVICES=GPU-bc9dfa30-de29-428a-2662-4adf9ac506bf
C="-m $M -f moby_small.txt -c 4096 --chunks 2 -ngl 99 -ot exps=CPU,per_layer_token_embd=CPU -fa on"
flock -w 9000 /tmp/gpu-bc9dfa30.lock $B $C -ctk f16 -ctv f16 --kl-divergence-base q8_base.kl > q8_base.log 2>&1
for t in f16 bf16 q8_0 q4_0; do flock -w 9000 /tmp/gpu-bc9dfa30.lock $B $C -ctk $t -ctv $t --kl-divergence-base q8_base.kl --kl-divergence > q8_kl_$t.log 2>&1; done
