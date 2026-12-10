| source | KV | mean top-1 | min | n | config |
|---|---|---|---|---|---|
| predictor | 44.5% | 98.36 | 97.24 | 4 | fp8:fp8:fp8:fp8:fp8:q4_0/fp8:fp8:nvfp4:fp8:nvfp4:fp8 |
| predictor | 42.6% | 97.92 | 96.65 | 4 | mxfp4:nvfp4:fp8:fp8:fp8:q4_0/fp8:fp8:nvfp4:fp8:fp8:fp8 |
| predictor | 41.4% | 97.81 | 96.59 | 4 | fp8:nvfp4:nvfp4:fp8:nvfp4:nvfp4/q4_0:nvfp4:nvfp4:fp8:fp8:none |
| predictor | 40.8% | 98.04 | 96.89 | 4 | fp8:fp8:fp8:fp8:fp8:q4_0/mxfp4:fp8:nvfp4:nvfp4:nvfp4:fp8 |
| predictor | 38.9% | 97.10 | 95.33 | 4 | fp8:fp8:fp8:fp8:fp8:q4_0/mxfp4:fp8:nvfp4:nvfp4:nvfp4:q4_0 |
| predictor | 38.9% | 97.73 | 96.50 | 4 | mxfp4:nvfp4:fp8:fp8:fp8:nvfp4/nvfp4:nvfp4:nvfp4:fp8:fp8:fp8 |
| predictor | 37.1% | 97.60 | 96.37 | 4 | fp8:nvfp4:fp8:fp8:nvfp4:nvfp4/mxfp4:nvfp4:nvfp4:nvfp4:fp8:fp8 |
| predictor | 35.4% | 96.94 | 95.28 | 4 | fp8:fp8:fp8:fp8:nvfp4:q4_0/q4_0:nvfp4:nvfp4:nvfp4:nvfp4:q4_0 |
| predictor | 35.3% | 97.44 | 96.12 | 4 | mxfp4:nvfp4:nvfp4:nvfp4:fp8:q4_0/q4_0:nvfp4:nvfp4:fp8:fp8:fp8 |
| predictor | 33.5% | 96.76 | 94.90 | 4 | fp8:nvfp4:fp8:fp8:nvfp4:q4_0/mxfp4:nvfp4:nvfp4:nvfp4:nvfp4:q4_0 |
| predictor | 33.5% | 97.40 | 96.07 | 4 | nvfp4:nvfp4:nvfp4:nvfp4:nvfp4:q4_0/mxfp4:nvfp4:nvfp4:fp8:fp8:fp8 |
| predictor | 33.2% | 97.33 | 96.04 | 4 | mxfp4:nvfp4:nvfp4:nvfp4:fp8:mxfp4/mxfp4:nvfp4:nvfp4:nvfp4:fp8:fp8 |
| scan | 41.3% | 97.95 | 96.74 | 4 | none:nvfp4:nvfp4:fp8:fp8:q4_0/q4_0:fp8:mxfp4:nvfp4:nvfp4:fp8 |
| scan | 41.3% | 97.98 | 96.91 | 4 | none:s4nvfp4:s4nvfp4:s4fp8:s4fp8:s4q4_0/s4q4_0:s4fp8:s4mxfp4:s4nvfp4:s4nvfp4:s4fp8 |
| scan | 39.1% | 97.68 | 96.49 | 4 | nvfp4/fp8 |
| scan | 37.8% | 97.71 | 96.45 | 4 | none:nvfp4:nvfp4:fp8:q4_0:q4_0/q4_0:nvfp4:nvfp4:nvfp4:nvfp4:fp8 |
| scan | 37.8% | 97.73 | 96.29 | 4 | none:s4nvfp4:s4nvfp4:s4fp8:s4q4_0:s4q4_0/s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 |
| scan | 37.2% | 97.84 | 96.73 | 4 | nvfp4:fp8:q4_0:fp8:fp8:q4_0/nvfp4:fp8:nvfp4:nvfp4:nvfp4:fp8 |
| scan | 37.2% | 98.00 | 96.89 | 4 | s4nvfp4:s4fp8:s4q4_0:s4fp8:s4fp8:s4q4_0/s4nvfp4:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 |
| scan | 35.4% | 97.85 | 96.51 | 4 | fp8:nvfp4:nvfp4:fp8:fp8:q4_0/q4_0:nvfp4:nvfp4:nvfp4:nvfp4:fp8 |
| scan | 35.4% | 97.93 | 96.84 | 4 | s4fp8:s4nvfp4:s4nvfp4:s4fp8:s4fp8:s4q4_0/s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 |
| scan | 33.5% | 97.64 | 96.25 | 4 | fp8:nvfp4:nvfp4:fp8:q4_0:q4_0/q4_0:nvfp4:mxfp4:nvfp4:nvfp4:fp8 |
| scan | 33.5% | 97.68 | 96.24 | 4 | s4fp8:s4nvfp4:s4nvfp4:s4fp8:s4q4_0:s4q4_0/s4q4_0:s4nvfp4:s4mxfp4:s4nvfp4:s4nvfp4:s4fp8 |
