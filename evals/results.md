# FinSight Evaluation Results

- **LLM Mode:** Live Ollama
- **Hybrid RAG Recall@5 (10 queries):** 100.0%
- **Avg Retrieval Latency:** 6.5 ms
- **Decision Accuracy (5 cases):** 80.0%
- **Pydantic Schema Validity Rate:** 100.0%
- **Citation Presence Rate:** 100.0%
- **Avg End-to-End Latency:** 4830.4 ms

## Per-Application Breakdown

| Case | Expected | Predicted | ML Delinquency Prob | Citations | Latency (ms) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| dec-01 | `APPROVE_PRIME` | `APPROVE_PRIME` | 0.0013 | 3 | 4368.5 |
| dec-02 | `APPROVE_STANDARD` | `APPROVE_STANDARD` | 0.0719 | 3 | 5848.1 |
| dec-03 | `MANUAL_REVIEW` | `DECLINE` | 0.4035 | 3 | 4136.6 |
| dec-04 | `DECLINE` | `DECLINE` | 0.8173 | 3 | 4564.0 |
| dec-05 | `DECLINE` | `DECLINE` | 0.9625 | 3 | 5235.1 |
