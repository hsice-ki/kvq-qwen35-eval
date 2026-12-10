# Per-layer K/V formats, no sharing, no training (issue #16)

Goal: smallest KV cache with top-1 >= 97% vs bf16. Reference: uniform nvfp4 K / fp8 V = 39.1%, 97.02% (issue #14).

Method: (1) sensitivity scan: one layer's K or V alone at fp8/nvfp4/q4_0/mxfp4, rest bf16 (results/sens_K.log, sens_V.log, sens.json); (2) knapsack on the summed single-component KL to pick one format per (layer, K/V); (3) real evaluation of each allocation (alloc_*.log); (4) validation on other text. Config syntax in kvs_eval.py: `none+K0:K1:K2:K3:K4:K5/V0:V1:V2:V3:V4:V5`.

Main finding from the scan: V in the last attention layer (5) breaks at 4-bit (single-component KL x1000: fp8 0.18, nvfp4 3.65, mxfp4 4.64, q4_0 7.80). All other layers' K and V tolerate 4-bit (KL x1000 0.3-1.4 for nvfp4/q4_0); mxfp4 is 2-3x worse than nvfp4.

Allocations (KL / top-1 on eval A = first two 8192-token windows of moby.txt, B = second half of moby.txt, C = python stdlib code from mix.txt):

| K layers 0-5 | V layers 0-5 | KV size | A KL | A top-1 | B top-1 | C top-1 |
|---|---|---|---|---|---|---|
| nvfp4 (uniform) | fp8 (uniform) | 39.1% | 0.0026 | 97.02% | 96.56% | 97.65% |
| nvfp4 (uniform) | nvfp4 (uniform) | 28.1% | 0.0070 | 95.10% | 94.59% | 96.87% |
| nvfp4:fp8:q4_0:fp8:fp8:q4_0 | nvfp4:fp8:nvfp4:nvfp4:nvfp4:fp8 | 37.2% | 0.0020 | 97.45% | 97.38% | 98.14% |
| fp8:nvfp4:nvfp4:fp8:fp8:q4_0 | q4_0:nvfp4:nvfp4:nvfp4:nvfp4:fp8 | 35.4% | 0.0023 | 97.60% | 96.87% | 97.87% |
| nvfp4:nvfp4:q4_0:fp8:fp8:q4_0 | q4_0:nvfp4:nvfp4:nvfp4:nvfp4:fp8 | 33.6% | 0.0026 | 97.24% | 96.70% | 97.83% |
| nvfp4:nvfp4:nvfp4:nvfp4:fp8:q4_0 | q4_0:nvfp4:nvfp4:q4_0:nvfp4:fp8 | 31.8% | 0.0030 | 96.97% | 96.38% | 97.63% |

Per-layer allocation beats the best uniform mixed format: 37.2% holds 97% on all three eval sets where the uniform 39.1% one does not on text B. 33.6% and 35.4% pass on A and C and miss 97% on B (96.7-96.9%).
