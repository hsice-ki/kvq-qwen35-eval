# Cross-layer sharing + KV quantization (Qwen3.5-0.8B, first two 8192-token windows of moby.txt)

KL is against the unquantized, unshared bf16 model. Sharing uses K+V adapters and LoRA r16 trained 300 steps without quantization, unless noted. Quantizer applied to the stored cache (K pre-RoPE for the adapter input, K post-RoPE for owning layers, V). Eval-only runs were not logged to files; numbers copied from the console.

| config | KV size | KL | top-1 | PPL (normal 26.72) |
|---|---|---|---|---|
| no sharing, nvfp4 | 28.1% | 0.0070 | 95.10% | 26.95 |
| no sharing, q8_0 | 53.1% | 0.0004 | 98.86% | 26.72 |
| 2<-1 trained, bf16 | 83.3% | 0.0180 | 93.04% | 27.14 |
| 2<-1 trained, + q8_0 (post-hoc) | 44.3% | 0.0182 | 92.98% | 27.14 |
| 2<-1 trained, + nvfp4 (post-hoc) | 23.4% | 0.0248 | 91.80% | 27.41 |
| 2<-1 trained with nvfp4 in the loop (STE) | 23.4% | 0.0242 | 91.36% | 27.37 |
| 2<-1 plain sharing, + nvfp4 | 23.4% | 0.0968 | 82.99% | 28.78 |
| pair2 trained, bf16 | 66.7% | 0.0619 | 88.99% | 27.88 |
| pair2 trained, + q8_0 | 35.4% | 0.0622 | 88.86% | 27.87 |
| pair2 trained, + nvfp4 | 18.8% | 0.0688 | 88.02% | 28.10 |

Log for the nvfp4-in-loop run: train_share1_2from1_nvfp4.log

## Iteration 1 (issue #13): improving the 2<-1 share, 8x1024 tokens/step, K+V adapters + LoRA r16 on q/o

| run | KL | top-1 | PPL | notes |
|---|---|---|---|---|
| 300 steps, moby (baseline) | 0.0180 | 93.04% | 27.14 | |
| + source-layer LoRA (#9) | 0.0181 | 92.96% | 27.08 | no gain |
| 300 steps, mixed text (moby + code + docs, #6) | 0.0181 | 92.76% | 27.15 | no gain |
| 900 steps, moby (#2) | 0.0157 | 93.40% | 27.06 | 13% lower KL |
| 900 steps + q8_0 (44.3% KV) | 0.0159 | 93.46% | 27.07 | |
| 900 steps + nvfp4 (23.4% KV) | 0.0225 | 91.78% | 27.30 | |
| + LoRA on MLP of shared layer (#5), 300 steps | 0.0174 | 93.07% | 27.07 | marginal |
| LoRA rank 64, lr 2e-3 (#10), 300 steps | 0.0175 | 93.14% | 27.11 | marginal |
