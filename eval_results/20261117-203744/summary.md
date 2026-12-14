### Model comparison — run `20261117-203744` (judge: `mistral:7b`)

| Rank | Model | Quality | Faithfulness | Relevance | Keyword recall | Refusal acc. | Retrieval hit@5 | Avg latency | p95 latency | Tokens/s | Avg answer tokens |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **llama3.2:3b** (Meta) | 100% | 100% | 100% | 100% | 100% | 100% | 6.6s | 7.1s | 39.625 | 71 |
| 2 | **phi3.5** (Microsoft) | 100% | 100% | 100% | 100% | 100% | 100% | 11.5s | 13.2s | 34.5 | 113 |
| 3 | **mistral:7b** (Mistral AI) | 92% | 100% | 100% | 75% | 100% | 100% | 18.7s | 23.4s | 20.025 | 67 |

Quality = 0.4·faithfulness + 0.3·relevance + 0.3·keyword recall. Latency excludes model load. Retrieval is shared, so hit@5 is the same for every model.
