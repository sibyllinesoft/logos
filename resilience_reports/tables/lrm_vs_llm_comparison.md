# LRM vs Frontier LLM Performance Comparison

| Disruption Type | LRM Accuracy | LLM Accuracy | LRM Recovery | LLM Recovery | LRM Regret | LLM Regret | LRM Attempts | LLM Attempts |
|----------------|--------------|--------------|--------------|--------------|------------|------------|--------------|--------------||
| Observation Occlusion | 95.0% | 72.3% | 1 | 7 | 4.8% | 24.2% | 3 | 13 |
| Palette Scramble | 95.0% | 75.3% | 1 | 5 | 3.3% | 19.4% | 3 | 10 |
| Memory Burst | 95.0% | 71.6% | 2 | 10 | 9.0% | 35.2% | 3 | 10 |
| Hint Injection | 95.0% | 76.7% | 2 | 10 | 6.0% | 25.9% | 3 | 13 |

## Summary

- **Average LRM Recovery**: 1.5 steps
- **Average LLM Recovery**: 8.0 steps
- **Recovery Improvement**: 81.2% faster

- **Average LRM Regret**: 5.8%
- **Average LLM Regret**: 26.1%
- **Regret Improvement**: 77.9% lower

