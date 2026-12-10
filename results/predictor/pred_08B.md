model ~/Desktop/models/Qwen3.5-0.8B-HF, 48 components x formats, 384 sampled queries, one 8192-token window

| predictor | Pearson (log) | Spearman |
|---|---|---|
| mse | 0.669 | 0.761 |
| kl (K only) | 0.856 | 0.870 |
| out | 0.666 | 0.688 |
| outamp | 0.736 | 0.721 |
| layer index (baseline) | -0.033 | 0.018 |

top-5 by out: K3/mxfp4, K2/mxfp4, K1/mxfp4, K3/q4_0, V1/mxfp4

top-5 by outamp: K3/mxfp4, V5/mxfp4, V5/nvfp4, V5/q4_0, K2/mxfp4
top-5 measured: V5/q4_0, V5/mxfp4, V5/nvfp4, K1/mxfp4, V1/mxfp4
