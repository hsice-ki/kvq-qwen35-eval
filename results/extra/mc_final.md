| set | config | acc | acc_norm | answers changed vs first config | n |
|---|---|---|---|---|---|
| ARC-Easy | none | 63.8 | 61.6 | 0 | 500 |
| ARC-Easy | none+nvfp4/fp8 | 63.4 | 61.2 | 9 | 500 |
| ARC-Easy | none+nvfp4:fp8:q4_0:fp8:fp8:q4_0/nvfp4:fp8:nvfp4:nvfp4:nvfp4:fp8 | 62.6 | 60.4 | 13 | 500 |
| ARC-Easy | none+fp8:nvfp4:nvfp4:fp8:fp8:q4_0/q4_0:nvfp4:nvfp4:nvfp4:nvfp4:fp8 | 63.2 | 61.0 | 7 | 500 |
| ARC-Easy | none+s4fp8:s4nvfp4:s4nvfp4:s4fp8:s4fp8:s4q4_0/s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 | 63.8 | 61.6 | 14 | 500 |
| ARC-Easy | none+nvfp4/nvfp4 | 63.8 | 60.0 | 24 | 500 |
| HellaSwag | none | 42.4 | 49.2 | 0 | 500 |
| HellaSwag | none+nvfp4/fp8 | 42.0 | 49.4 | 4 | 500 |
| HellaSwag | none+nvfp4:fp8:q4_0:fp8:fp8:q4_0/nvfp4:fp8:nvfp4:nvfp4:nvfp4:fp8 | 42.6 | 48.8 | 5 | 500 |
| HellaSwag | none+fp8:nvfp4:nvfp4:fp8:fp8:q4_0/q4_0:nvfp4:nvfp4:nvfp4:nvfp4:fp8 | 41.8 | 49.6 | 7 | 500 |
| HellaSwag | none+s4fp8:s4nvfp4:s4nvfp4:s4fp8:s4fp8:s4q4_0/s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 | 42.4 | 49.0 | 4 | 500 |
| HellaSwag | none+nvfp4/nvfp4 | 41.8 | 48.8 | 13 | 500 |
