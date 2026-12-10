model ~/Desktop/models/Qwen3.5-4B-HF, 64 components x formats, 384 sampled queries, one 8192-token window

| predictor | Pearson (log) | Spearman |
|---|---|---|
| mse | 0.599 | 0.609 |
| kl (K only) | 0.697 | 0.800 |
| out | 0.676 | 0.670 |
| outamp | 0.305 | 0.330 |
| layer index (baseline) | -0.539 | -0.440 |

top-5 by out: K4/mxfp4, K3/mxfp4, K2/mxfp4, K1/mxfp4, K4/q4_0

top-5 by outamp: K4/mxfp4, V7/mxfp4, V6/mxfp4, V7/q4_0, V7/nvfp4
top-5 measured: K0/mxfp4, K1/mxfp4, V0/mxfp4, K0/nvfp4, K2/mxfp4
