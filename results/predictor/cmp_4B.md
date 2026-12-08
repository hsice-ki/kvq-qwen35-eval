| source | KV | mean top-1 | min | n | config |
|---|---|---|---|---|---|
| predictor | 44.4% | 98.04 | 97.06 | 4 | fp8:fp8:fp8:fp8:fp8:fp8:fp8:mxfp4/fp8:fp8:fp8:nvfp4:fp8:fp8:nvfp4:nvfp4 |
| predictor | 40.8% | 97.52 | 96.70 | 4 | nvfp4:nvfp4:nvfp4:nvfp4:nvfp4:nvfp4:nvfp4:nvfp4/nvfp4:fp8:fp8:fp8:fp8:fp8:fp8:none |
| predictor | 40.3% | 97.63 | 96.76 | 4 | fp8:fp8:fp8:fp8:fp8:fp8:nvfp4:fp8/mxfp4:fp8:nvfp4:nvfp4:fp8:nvfp4:nvfp4:nvfp4 |
| predictor | 39.0% | 97.58 | 96.75 | 4 | fp8:fp8:nvfp4:nvfp4:nvfp4:nvfp4:nvfp4:q4_0/mxfp4:fp8:fp8:nvfp4:fp8:fp8:fp8:fp8 |
| predictor | 39.0% | 97.24 | 96.58 | 4 | mxfp4:nvfp4:nvfp4:nvfp4:nvfp4:fp8:fp8:q4_0/nvfp4:fp8:nvfp4:fp8:fp8:fp8:fp8:fp8 |
| predictor | 37.7% | 97.75 | 96.94 | 4 | fp8:fp8:fp8:fp8:fp8:fp8:fp8:nvfp4/nvfp4:nvfp4:nvfp4:nvfp4:nvfp4:nvfp4:nvfp4:nvfp4 |
| predictor | 36.2% | 97.17 | 96.31 | 4 | nvfp4:nvfp4:nvfp4:nvfp4:nvfp4:nvfp4:nvfp4:q4_0/mxfp4:fp8:fp8:q4_0:fp8:fp8:fp8:fp8 |
| predictor | 36.1% | 97.12 | 96.42 | 4 | mxfp4:nvfp4:nvfp4:nvfp4:nvfp4:fp8:fp8:nvfp4/mxfp4:nvfp4:nvfp4:nvfp4:fp8:fp8:fp8:fp8 |
| predictor | 35.0% | 97.56 | 96.54 | 4 | fp8:fp8:fp8:nvfp4:fp8:nvfp4:nvfp4:nvfp4/nvfp4:nvfp4:nvfp4:nvfp4:fp8:nvfp4:nvfp4:nvfp4 |
| predictor | 33.5% | 97.11 | 96.26 | 4 | nvfp4:nvfp4:nvfp4:nvfp4:nvfp4:nvfp4:nvfp4:q4_0/mxfp4:nvfp4:nvfp4:q4_0:fp8:fp8:fp8:fp8 |
| predictor | 32.2% | 97.44 | 96.43 | 4 | fp8:nvfp4:fp8:nvfp4:fp8:nvfp4:nvfp4:nvfp4/nvfp4:nvfp4:nvfp4:nvfp4:nvfp4:nvfp4:nvfp4:nvfp4 |
| predictor | 32.2% | 97.25 | 96.38 | 4 | nvfp4:nvfp4:nvfp4:nvfp4:nvfp4:nvfp4:nvfp4:q4_0/nvfp4:nvfp4:nvfp4:nvfp4:fp8:nvfp4:fp8:fp8 |
| scan | 43.9% | 98.02 | 97.25 | 4 | none:none:fp8:fp8:fp8:nvfp4:nvfp4:nvfp4/nvfp4:fp8:nvfp4:q4_0:nvfp4:nvfp4:nvfp4:fp8 |
| scan | 43.9% | 98.03 | 97.13 | 4 | none:none:s4fp8:s4fp8:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4fp8:s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 |
| scan | 39.8% | 97.65 | 96.58 | 4 | none:none:fp8:nvfp4:nvfp4:nvfp4:nvfp4:nvfp4/nvfp4:q4_0:nvfp4:nvfp4:nvfp4:nvfp4:nvfp4:fp8 |
| scan | 39.8% | 97.75 | 96.83 | 4 | none:none:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 |
| scan | 39.1% | 97.44 | 96.64 | 4 | nvfp4/fp8 |
| scan | 36.3% | 97.85 | 96.94 | 4 | fp8:fp8:fp8:nvfp4:fp8:nvfp4:nvfp4:nvfp4/nvfp4:fp8:nvfp4:q4_0:nvfp4:nvfp4:nvfp4:fp8 |
| scan | 36.3% | 97.91 | 97.06 | 4 | s4fp8:s4fp8:s4fp8:s4nvfp4:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4fp8:s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 |
| scan | 33.4% | 97.50 | 96.51 | 4 | fp8:fp8:fp8:nvfp4:nvfp4:nvfp4:nvfp4:nvfp4/nvfp4:q4_0:nvfp4:q4_0:nvfp4:mxfp4:mxfp4:fp8 |
| scan | 33.4% | 97.61 | 96.62 | 4 | s4fp8:s4fp8:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4q4_0:s4nvfp4:s4q4_0:s4nvfp4:s4mxfp4:s4mxfp4:s4fp8 |
| scan | 30.9% | 97.34 | 96.33 | 4 | fp8:nvfp4:nvfp4:nvfp4:q4_0:nvfp4:nvfp4:nvfp4/nvfp4:q4_0:nvfp4:q4_0:nvfp4:nvfp4:nvfp4:fp8 |
| scan | 30.9% | 97.48 | 96.59 | 4 | s4fp8:s4nvfp4:s4nvfp4:s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4q4_0:s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 |
