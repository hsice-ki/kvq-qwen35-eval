| config | length | depth 0.1 | depth 0.3 | depth 0.5 | depth 0.7 | depth 0.9 | all |
|---|---|---|---|---|---|---|---|
| none | 4096 | 8/10 | 10/10 | 8/10 | 10/10 | 9/10 | 45/50 |
| none | 16384 | 9/10 | 10/10 | 10/10 | 10/10 | 9/10 | 48/50 |
| none+nvfp4/fp8 | 4096 | 8/10 | 10/10 | 9/10 | 10/10 | 10/10 | 47/50 |
| none+nvfp4/fp8 | 16384 | 9/10 | 10/10 | 10/10 | 10/10 | 9/10 | 48/50 |
| none+none:none:fp8:fp8:fp8:nvfp4:nvfp4:nvfp4/nvfp4:fp8:nvfp4:q4_0:nvfp4:nvfp4:nvfp4:fp8 | 4096 | 8/10 | 10/10 | 9/10 | 10/10 | 9/10 | 46/50 |
| none+none:none:fp8:fp8:fp8:nvfp4:nvfp4:nvfp4/nvfp4:fp8:nvfp4:q4_0:nvfp4:nvfp4:nvfp4:fp8 | 16384 | 9/10 | 10/10 | 10/10 | 10/10 | 10/10 | 49/50 |
| none+none:none:s4fp8:s4fp8:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4fp8:s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 | 4096 | 9/10 | 10/10 | 9/10 | 10/10 | 9/10 | 47/50 |
| none+none:none:s4fp8:s4fp8:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4fp8:s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 | 16384 | 9/10 | 10/10 | 10/10 | 10/10 | 10/10 | 49/50 |
| none+fp8:fp8:fp8:nvfp4:fp8:nvfp4:nvfp4:nvfp4/nvfp4:fp8:nvfp4:q4_0:nvfp4:nvfp4:nvfp4:fp8 | 4096 | 9/10 | 10/10 | 9/10 | 10/10 | 9/10 | 47/50 |
| none+fp8:fp8:fp8:nvfp4:fp8:nvfp4:nvfp4:nvfp4/nvfp4:fp8:nvfp4:q4_0:nvfp4:nvfp4:nvfp4:fp8 | 16384 | 9/10 | 10/10 | 10/10 | 10/10 | 9/10 | 48/50 |
| none+s4fp8:s4fp8:s4fp8:s4nvfp4:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4fp8:s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 | 4096 | 9/10 | 10/10 | 8/10 | 10/10 | 9/10 | 46/50 |
| none+s4fp8:s4fp8:s4fp8:s4nvfp4:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4fp8:s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 | 16384 | 9/10 | 10/10 | 10/10 | 10/10 | 9/10 | 48/50 |
| none+none:none:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 | 4096 | 8/10 | 10/10 | 9/10 | 10/10 | 9/10 | 46/50 |
| none+none:none:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 | 16384 | 9/10 | 10/10 | 10/10 | 10/10 | 9/10 | 48/50 |
