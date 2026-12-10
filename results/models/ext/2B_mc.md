| set | config | acc | acc_norm | answers changed vs first config | n |
|---|---|---|---|---|---|
| ARC-Easy | none | 71.0 | 67.2 | 0 | 500 |
| ARC-Easy | none+nvfp4/fp8 | 71.4 | 67.6 | 19 | 500 |
| ARC-Easy | none+s4nvfp4:s4fp8:s4q4_0:s4fp8:s4fp8:s4q4_0/s4nvfp4:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 | 71.0 | 67.2 | 16 | 500 |
| ARC-Easy | none+none:s4nvfp4:s4nvfp4:s4fp8:s4fp8:s4q4_0/s4q4_0:s4fp8:s4mxfp4:s4nvfp4:s4nvfp4:s4fp8 | 70.8 | 67.2 | 13 | 500 |
| HellaSwag | none | 45.0 | 56.6 | 0 | 500 |
| HellaSwag | none+nvfp4/fp8 | 45.4 | 56.4 | 2 | 500 |
| HellaSwag | none+s4nvfp4:s4fp8:s4q4_0:s4fp8:s4fp8:s4q4_0/s4nvfp4:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 | 46.2 | 56.6 | 3 | 500 |
| HellaSwag | none+none:s4nvfp4:s4nvfp4:s4fp8:s4fp8:s4q4_0/s4q4_0:s4fp8:s4mxfp4:s4nvfp4:s4nvfp4:s4fp8 | 45.4 | 56.4 | 4 | 500 |
