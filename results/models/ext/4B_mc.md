| set | config | acc | acc_norm | answers changed vs first config | n |
|---|---|---|---|---|---|
| ARC-Easy | none | 81.0 | 76.4 | 0 | 500 |
| ARC-Easy | none+nvfp4/fp8 | 80.4 | 77.0 | 6 | 500 |
| ARC-Easy | none+s4fp8:s4fp8:s4fp8:s4nvfp4:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4fp8:s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 | 81.0 | 76.6 | 4 | 500 |
| ARC-Easy | none+none:none:s4fp8:s4fp8:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4fp8:s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 | 81.2 | 76.8 | 6 | 500 |
| HellaSwag | none | 51.8 | 65.8 | 0 | 500 |
| HellaSwag | none+nvfp4/fp8 | 51.6 | 65.6 | 11 | 500 |
| HellaSwag | none+s4fp8:s4fp8:s4fp8:s4nvfp4:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4fp8:s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 | 51.8 | 65.8 | 9 | 500 |
| HellaSwag | none+none:none:s4fp8:s4fp8:s4fp8:s4nvfp4:s4nvfp4:s4nvfp4/s4nvfp4:s4fp8:s4nvfp4:s4q4_0:s4nvfp4:s4nvfp4:s4nvfp4:s4fp8 | 52.0 | 66.0 | 8 | 500 |
