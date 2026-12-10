# Qwen3.5-2B and 4B (issue #23)

HF bf16 weights, same method as the 0.8B runs (fake-quant K/V, top-1 agreement with the unquantized model, 16 chunks of 2x8192 tokens: 8 moby, 8 mix). Sensitivity scan on the first 16K tokens of moby, then knapsack. `s4` = first 4 tokens unquantized. Raw tables, scans and scripts: `results/models/`. KL/top-1 use a bf16 output matrix (`--head-bf16`) to fit in memory.

Layout: 2B has 24 layers, 6 with a KV cache (2 KV heads x 256), same as 0.8B. 4B has 32 layers, 8 with a cache (4 KV heads x 256).

## Single-component sensitivity (KL x 1000, last attention layer V vs the rest)
| model | V last layer at fp8 | V last layer nvfp4 | V last layer q4_0 | typical other component, nvfp4 |
|---|---|---|---|---|
| 0.8B | 0.18 | 3.65 | 7.8 | see results/sens.json |
| 2B | 0.52 | 2.25 | 3.88 | 0.55-1.11 |
| 4B | 0.37 | 1.20 | 1.86 | 0.47-2.21 |
The last-layer V stays the most 4-bit-sensitive value cache on all three; on 4B, K of layer 0 (2.21) is almost as sensitive.

## 2B (16 chunks)
| config | KV | mean top-1 | min | chunks under 97% | mean KL |
|---|---|---|---|---|---|
| uniform nvfp4 K / fp8 V | 39.1% | 97.13 | 96.26 | 9 | 0.00322 |
| knapsack 41.3% | 41.3% | 97.44 | 96.71 | 8 | 0.00252 |
| knapsack 41.3% + sink | 41.3% | 97.53 | 96.86 | 5 | 0.00240 |
| 0.8B allocation A (transferred) | 37.2% | 97.40 | 96.68 | 7 | 0.00269 |
| A + sink | 37.2% | 97.51 | 96.81 | 6 | 0.00250 |
| 0.8B allocation B | 35.4% | 97.34 | 96.51 | 8 | 0.00267 |
| B + sink | 35.4% | 97.45 | 96.66 | 7 | 0.00247 |
| knapsack 37.8% | 37.8% | 97.17 | 96.18 | 9 | 0.00304 |
| knapsack 33.5% | 33.5% | 97.08 | 96.17 | 9 | 0.00321 |
On 2B the 0.8B allocation A transfers better than the 2B's own knapsack at 37.8%. The mean stays above 97% down to 35.4% (with sink), but chunk-level spread is wider than on 0.8B (std 0.7-0.85 vs 0.6-0.7), so 6-9 of 16 chunks fall just under 97%.

## 4B (16 chunks)
| config | KV | mean top-1 | min | chunks under 97% | mean KL |
|---|---|---|---|---|---|
| uniform nvfp4 K / fp8 V | 39.1% | 97.09 | 96.41 | 11 | 0.00680 |
| knapsack 43.9% | 43.9% | 97.67 | 96.97 | 1 | 0.00376 |
| knapsack 43.9% + sink | 43.9% | 97.72 | 97.13 | 0 | 0.00363 |
| knapsack 39.8% | 39.8% | 97.30 | 96.58 | 8 | 0.00490 |
| knapsack 39.8% + sink | 39.8% | 97.42 | 96.69 | 5 | 0.00464 |
| knapsack 36.3% | 36.3% | 97.50 | 96.71 | 4 | 0.00489 |
| **knapsack 36.3% + sink** | 36.3% | 97.58 | 97.01 | **0** | 0.00466 |
| knapsack 33.4% | 33.4% | 97.16 | 96.45 | 9 | 0.00594 |
| knapsack 33.4% + sink | 33.4% | 97.24 | 96.45 | 9 | 0.00560 |
| knapsack 30.9% + sink | 30.9% | 97.09 | 96.33 | 9 | 0.00630 |
4B: the best allocation is the 36.3% one with sink (all 16 chunks at or above 97.01%). The knapsack's 39.8% option is worse than the 36.3% one even though it is bigger, so the summed-error model is not monotonic in measured top-1; always measure.

## Conclusion
The finding carries over: per-layer allocation beats uniform formats on all three model sizes, and the sink tokens add 0.05-0.15 points. The best config differs: 0.8B 37.2% (97.6 with sink), 2B 37.2-41.3% (97.5), 4B 36.3% with sink (97.58, none under 97%).

Not run: 32K context, downstream accuracy and passkey on 2B/4B; sharing; other seeds.
