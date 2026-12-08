model ~/Desktop/models/Qwen3.5-2B-HF, 48 components x formats, 384 sampled queries, one 8192-token window

| predictor | Pearson (log) | Spearman |
|---|---|---|
| mse | 0.583 | 0.644 |
| kl (K only) | 0.854 | 0.918 |
| out | 0.630 | 0.662 |
| outamp | 0.593 | 0.483 |
| layer index (baseline) | -0.099 | -0.162 |

top-5 by out: K3/mxfp4, K2/mxfp4, K3/q4_0, K1/mxfp4, K3/nvfp4

top-5 by outamp: V5/mxfp4, K3/mxfp4, V5/nvfp4, V5/q4_0, K3/q4_0
top-5 measured: V5/q4_0, V5/mxfp4, V5/nvfp4, K3/mxfp4, K1/mxfp4
