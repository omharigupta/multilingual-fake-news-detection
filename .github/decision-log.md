# Decision Log

| Version | Decision | Reason |
|--------|--------|--------|
| v1 | Use multilingual embeddings | cross-lingual support |
| v1 | Use XLM-R XNLI | stance detection |
| v1 | Use zero-shot classification | avoid training |
| v1 | Use Indian news APIs | better relevance |
| v2 | Limit articles to 5 | performance |
| v2 | Add caching | reduce latency |
| v2 | Async processing | scalability |