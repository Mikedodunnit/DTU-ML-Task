# Ablation Table

| config | mean accuracy | mean faithfulness | citation precision | citation recall | mean latency (s) | mean tool calls |
|---|---:|---:|---:|---:|---:|---:|
| **full** | **3.47** | **3.30** | **0.00** | **0.00** | **59.321** | **16.50** |
| baseline | **4.20** | **4.20** | **0.00** | **0.00** | **13.986** | **1.00** |
| no_planner | 3.67 | 3.60 | **0.00** | **0.00** | 122.335 | 10.43 |
| no_reflector | 3.70 | 3.57 | **0.00** | **0.00** | 165.065 | 12.60 |
| no_hybrid | 3.50 | 3.37 | **0.00** | **0.00** | 53.489 | 16.03 |
| no_reranker | 3.53 | 3.40 | **0.00** | **0.00** | 101.621 | 16.10 |
| no_citation_verifier | 3.73 | 3.80 | **0.00** | **0.00** | 96.379 | 10.17 |

## Accuracy By Question Type

| config | factoid | comparative | survey |
|---|---:|---:|---:|
| **full** | 3.00 | 4.20 | 3.20 |
| baseline | 4.00 | 4.60 | 4.00 |
| no_planner | 3.50 | 4.10 | 3.40 |
| no_reflector | 3.40 | 4.20 | 3.50 |
| no_hybrid | 2.90 | 4.20 | 3.40 |
| no_reranker | 3.20 | 3.90 | 3.50 |
| no_citation_verifier | 3.10 | 4.30 | 3.80 |
