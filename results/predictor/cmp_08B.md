| source | KV | mean top-1 | min | n | config |
|---|---|---|---|---|---|
| predictor | 40.9% | 97.97 | 97.03 | 4 | nvfp4:fp8:nvfp4:fp8:fp8:q4_0/nvfp4:fp8:fp8:nvfp4:fp8:fp8 |
| predictor | 40.8% | 97.76 | 96.58 | 4 | fp8:fp8:fp8:fp8:fp8:q4_0/mxfp4:nvfp4:nvfp4:nvfp4:fp8:fp8 |
| predictor | 38.9% | 97.66 | 96.48 | 4 | fp8:fp8:fp8:fp8:fp8:q4_0/mxfp4:nvfp4:nvfp4:nvfp4:nvfp4:fp8 |
| predictor | 38.8% | 97.63 | 96.46 | 4 | mxfp4:fp8:nvfp4:fp8:fp8:mxfp4/q4_0:fp8:nvfp4:nvfp4:fp8:fp8 |
| predictor | 35.4% | 97.39 | 96.07 | 4 | fp8:fp8:fp8:nvfp4:nvfp4:q4_0/q4_0:nvfp4:nvfp4:nvfp4:nvfp4:fp8 |
| predictor | 35.2% | 97.36 | 96.03 | 4 | mxfp4:nvfp4:nvfp4:fp8:fp8:mxfp4/q4_0:nvfp4:nvfp4:nvfp4:fp8:fp8 |
| predictor | 33.5% | 97.03 | 95.67 | 4 | fp8:fp8:nvfp4:nvfp4:nvfp4:q4_0/mxfp4:nvfp4:nvfp4:nvfp4:nvfp4:fp8 |
| scan | 39.1% | 97.60 | 96.64 | 4 | nvfp4/fp8 |
| scan | 37.2% | 98.05 | 97.16 | 4 | nvfp4:fp8:q4_0:fp8:fp8:q4_0/nvfp4:fp8:nvfp4:nvfp4:nvfp4:fp8 |
| scan | 35.4% | 97.76 | 96.76 | 4 | fp8:nvfp4:nvfp4:fp8:fp8:q4_0/q4_0:nvfp4:nvfp4:nvfp4:nvfp4:fp8 |
| scan | 33.6% | 97.81 | 96.93 | 4 | nvfp4:nvfp4:q4_0:fp8:fp8:q4_0/q4_0:nvfp4:nvfp4:nvfp4:nvfp4:fp8 |
| scan | 31.8% | 97.44 | 96.33 | 4 | nvfp4:nvfp4:nvfp4:nvfp4:fp8:q4_0/q4_0:nvfp4:nvfp4:q4_0:nvfp4:fp8 |
| scan | 28.1% | 96.41 | 94.48 | 4 | nvfp4/nvfp4 |
