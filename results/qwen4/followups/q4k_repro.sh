cd ~/Desktop/kvq/gg
B=~/tensor-split-lab/llama.cpp/build/bin/llama-perplexity; export LD_LIBRARY_PATH=$(dirname $B)
export CUDA_VISIBLE_DEVICES=GPU-bc9dfa30-de29-428a-2662-4adf9ac506bf
M=~/Desktop/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
L="flock -w 9000 /tmp/gpu-bc9dfa30.lock"
# A: flags of the Q8_0 run
C="-m $M -f moby_small.txt -c 4096 --chunks 2 -ngl 99 -ot exps=CPU,per_layer_token_embd=CPU -fa on"
$L $B $C -ctk f16 -ctv f16 --kl-divergence-base r_a.kl > r_a_base.log 2>&1
$L $B $C -ctk f16 -ctv f16 --kl-divergence-base r_a.kl --kl-divergence > r_a_f16.log 2>&1
# B: flags of the original Q4_K_XL run (experts only on CPU)
C="-m $M -f moby_small.txt -c 4096 --chunks 2 -ngl 99 -ot exps=CPU -fa on"
$L $B $C -ctk f16 -ctv f16 --kl-divergence-base r_b.kl > r_b_base.log 2>&1
$L $B $C -ctk f16 -ctv f16 --kl-divergence-base r_b.kl --kl-divergence > r_b_f16.log 2>&1
