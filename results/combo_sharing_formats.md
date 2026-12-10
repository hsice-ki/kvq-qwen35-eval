# Trained sharing x mixed K/V formats (issue #15)

Eval: first two 8192-token windows of moby.txt vs unshared bf16. Models: 2<-1 share (900 steps, K+V linear adapters, LoRA r16) and pair2 (2<-1 and 4<-3, 300 steps). All 36 K/V format pairs per model (none, fp8, q8_0, q4_0, nvfp4, mxfp4) in combo_share1.log and combo_pair2.log; no-share grid in kv_mixfmt.log.

Pareto frontier over all points (smallest KV size for each top-1 step):

| source | K / V | KV size | KL | top-1 |
|---|---|---|---|---|
| pair2 | mxfp4 / mxfp4 | 17.7% | 0.0765 | 87.16% |
| pair2 | nvfp4 / nvfp4 | 18.8% | 0.0687 | 87.80% |
| 2<-1 | mxfp4 / mxfp4 | 22.1% | 0.0291 | 90.83% |
| 2<-1 | nvfp4 / nvfp4 | 23.4% | 0.0225 | 91.78% |
| no share | mxfp4 / mxfp4 | 26.6% | 0.0151 | 93.11% |
| no share | nvfp4 / mxfp4 | 27.3% | 0.0103 | 94.27% |
| no share | nvfp4 / nvfp4 | 28.1% | 0.0070 | 95.10% |
| no share | nvfp4 / fp8 | 39.1% | 0.0026 | 97.02% |
| no share | fp8 / fp8 | 50.0% | 0.0008 | 98.37% |
| no share | q8_0 / q8_0 | 53.1% | 0.0004 | 98.86% |
