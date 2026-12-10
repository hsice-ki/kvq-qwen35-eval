| config | length | depth 0.1 | depth 0.3 | depth 0.5 | depth 0.7 | depth 0.9 | all |
|---|---|---|---|---|---|---|---|
| none | 4096 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 50/50 |
| none | 16384 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 50/50 |
| none+nvfp4/fp8 | 4096 | 10/10 | 10/10 | 10/10 | 9/10 | 10/10 | 49/50 |
| none+nvfp4/fp8 | 16384 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 50/50 |
| none+none:nvfp4:nvfp4:fp8:fp8:q4_0/q4_0:fp8:mxfp4:nvfp4:nvfp4:fp8 | 4096 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 50/50 |
| none+none:nvfp4:nvfp4:fp8:fp8:q4_0/q4_0:fp8:mxfp4:nvfp4:nvfp4:fp8 | 16384 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 50/50 |
| none+none:s4nvfp4:s4nvfp4:s4fp8:s4fp8:s4q4_0/s4q4_0:s4fp8:s4mxfp4:s4nvfp4:s4nvfp4:s4fp8 | 4096 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 50/50 |
| none+none:s4nvfp4:s4nvfp4:s4fp8:s4fp8:s4q4_0/s4q4_0:s4fp8:s4mxfp4:s4nvfp4:s4nvfp4:s4fp8 | 16384 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 50/50 |
| none+nvfp4:fp8:q4_0:fp8:fp8:q4_0/nvfp4:fp8:nvfp4:nvfp4:nvfp4:fp8 | 4096 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 50/50 |
| none+nvfp4:fp8:q4_0:fp8:fp8:q4_0/nvfp4:fp8:nvfp4:nvfp4:nvfp4:fp8 | 16384 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 50/50 |
| none+s4nvfp4:s4fp8:s4q4_0:s4fp8:s4fp8:s4q4_0/s4nvfp4:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 | 4096 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 50/50 |
| none+s4nvfp4:s4fp8:s4q4_0:s4fp8:s4fp8:s4q4_0/s4nvfp4:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 | 16384 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 50/50 |
| none+s4fp8:s4nvfp4:s4nvfp4:s4fp8:s4fp8:s4q4_0/s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 | 4096 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 50/50 |
| none+s4fp8:s4nvfp4:s4nvfp4:s4fp8:s4fp8:s4q4_0/s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 | 16384 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 50/50 |
