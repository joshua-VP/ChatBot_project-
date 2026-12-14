### Model comparison — run `20261117-204332` (judge: `mistral:7b`)

| Rank | Model | Quality | Faithfulness | Relevance | Keyword recall | Refusal acc. | Retrieval hit@5 | Avg latency | p95 latency | Tokens/s | Avg answer tokens |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **llama3.2:3b** (Meta) | 93% | 100% | 100% | 77% | 100% | 100% | 8.9s | 11.8s | 35.8 | 61 |
| 2 | **mistral:7b** (Mistral AI) | 89% | 91% | 92% | 82% | 100% | 100% | 32.6s | 42.6s | 13.2 | 98 |
| 3 | **phi3.5** (Microsoft) | 88% | 90% | 88% | 84% | 100% | 100% | 18.6s | 26.5s | 29.8 | 160 |

Quality = 0.4·faithfulness + 0.3·relevance + 0.3·keyword recall. Latency excludes model load. Retrieval is shared, so hit@5 is the same for every model.
