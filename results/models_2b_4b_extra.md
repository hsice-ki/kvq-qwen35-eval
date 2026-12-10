# 2B and 4B: remaining checks (issue #35)

Same allocations as `results/models_2b_4b.md`, picked from the 16-chunk run. `s4` = first 4 tokens unquantized. U = uniform nvfp4 K / fp8 V (39.1%). Mean top-1 vs bf16 (teacher-forced). Raw logs and scripts: `results/models/ext/`. All runs use a bf16 output matrix (`--head-bf16`).

## Long context (moby, 2 windows of 32K; 4B: 4 windows of 16K)
2B (32K):
| config | KV | top-1 | KL |
|---|---|---|---|
| U | 39.1% | 96.57 | 0.00321 |
| knapsack 41.3% | 41.3% | 96.98 | 0.00247 |
| knapsack 41.3% + sink | 41.3% | 97.00 | 0.00234 |
| A (0.8B allocation) | 37.2% | 96.94 | 0.00252 |
| A + sink | 37.2% | 97.08 | 0.00235 |
| B + sink | 35.4% | 97.10 | 0.00244 |
2B at 16K: U 96.74, A 96.98, A + sink 97.13, B + sink 97.10. 

4B (16K, 4 windows):
| config | KV | top-1 | KL |
|---|---|---|---|
| U | 39.1% | 96.89 | 0.00331 |
| knapsack 43.9% | 43.9% | 97.46 | 0.00218 |
| knapsack 43.9% + sink | 43.9% | 97.48 | 0.00209 |
| knapsack 39.8% + sink | 39.8% | 97.13 | 0.00276 |
| knapsack 36.3% | 36.3% | 97.26 | 0.00252 |
| knapsack 36.3% + sink | 36.3% | 97.36 | 0.00238 |
Not run: 4B at 32K and 64K, and 2B at 64K, ran out of memory on the 12 GB and 8 GB cards (linear-attention kernel allocation). 4B passkey at 32K also ran out of memory.

## Passkey retrieval (teacher-forced)
Easy (5-digit key stated twice, depths 10-90%): every config, including U, is 25/25 at each length: 2B at 4K/16K/32K, 4B at 4K/16K.
Hard (8-digit key stated once, 50 trials per cell):
| model | length | bf16 | U | best-size allocation | allocation + sink | larger allocation | larger + sink |
|---|---|---|---|---|---|---|---|
| 2B | 4K | 50/50 | 49/50 | 50/50 (A) | 50/50 | 50/50 (41.3%) | 50/50 |
| 2B | 16K | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 |
| 4B | 4K | 45/50 | 47/50 | 47/50 (36.3%) | 46/50 | 46/50 (43.9%) | 47/50 |
| 4B | 16K | 48/50 | 48/50 | 48/50 | 48/50 | 49/50 | 49/50 |
(2B also: B + sink 50/50 at both lengths. 4B also: 39.8% + sink 46/50 at 4K and 48/50 at 16K.) No config loses retrieval relative to bf16; bf16 itself misses 1-5 of 50 on 4B.

## Multiple-choice accuracy (500 questions each, standard error about 2.2 points)
| model | set | bf16 acc / acc_norm | U | allocation + sink (best size) | 43.9% / 41.3% + sink |
|---|---|---|---|---|---|
| 2B | ARC-Easy | 71.0 / 67.2 | 71.4 / 67.6 (19 changed) | A + sink 71.0 / 67.2 (16 changed) | 70.8 / 67.2 (13 changed) |
| 2B | HellaSwag | 45.0 / 56.6 | 45.4 / 56.4 (2) | 46.2 / 56.6 (3) | 45.4 / 56.4 (4) |
| 4B | ARC-Easy | 81.0 / 76.4 | 80.4 / 77.0 (6) | 36.3% + sink 81.0 / 76.6 (4) | 81.2 / 76.8 (6) |
| 4B | HellaSwag | 51.8 / 65.8 | 51.6 / 65.6 (11) | 51.8 / 65.8 (9) | 52.0 / 66.0 (8) |
All within 0.6 points of bf16 (noise level); 1-4% of answers change.

## Other domains (6 windows of 8192, top-1)
| config | 2B wikitext | 2B GSM8K | 4B wikitext | 4B GSM8K |
|---|---|---|---|---|
| U (39.1%) | 96.85 | 98.46 | 96.98 | 98.74 |
| knapsack 41.3% / 43.9% | 97.31 | 98.68 | 97.46 | 98.93 |
| + sink | 97.37 | 98.74 | 97.53 | 98.96 |
| A (37.2%) / knapsack 36.3% | 97.35 | 98.69 | 97.26 | 98.85 |
| + sink | 97.53 | 98.74 | 97.34 | 98.88 |
| B + sink (35.4%, 2B) / knapsack 39.8% + sink (4B) | 97.26 | 98.73 | 97.21 | 98.75 |
Wikitext is the hardest domain again; with sink, 37.2% (2B) and 36.3% (4B) stay above 97% on both texts.

## Conclusion
The 2B and 4B allocations hold up beyond the 8K chunk test: wikitext and math at 97.2-98.9% with sink, no loss on multiple-choice accuracy or passkey retrieval. Long context is weaker on 2B: at 32K only the sink variants are at or above 97% (A + sink 97.08); the plain A is at 96.94 and U at 96.57. 4B at 16K is above 97% for 36.3% (97.26, 97.36 with sink).

Not run: 4B at 32K/64K and 2B at 64K (out of memory), non-English text, sharing, other seeds.
