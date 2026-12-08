| config | identical 64 | identical 128 | identical 192 | mean first divergence |
|---|---|---|---|---|
| none+nvfp4/fp8 | 10/30 | 8/30 | 7/30 | 68 |
| none+nvfp4:fp8:q4_0:fp8:fp8:q4_0/nvfp4:fp8:nvfp4:nvfp4:nvfp4:fp8 | 12/30 | 7/30 | 7/30 | 67 |
| none+fp8:nvfp4:nvfp4:fp8:fp8:q4_0/q4_0:nvfp4:nvfp4:nvfp4:nvfp4:fp8 | 13/30 | 8/30 | 7/30 | 72 |
| none+nvfp4:nvfp4:q4_0:fp8:fp8:q4_0/q4_0:nvfp4:nvfp4:nvfp4:nvfp4:fp8 | 10/30 | 7/30 | 6/30 | 62 |
| none+nvfp4/nvfp4 | 10/30 | 8/30 | 7/30 | 68 |
