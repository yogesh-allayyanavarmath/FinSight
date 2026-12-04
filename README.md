<div align="center">

# FinSight — Agentic Credit Risk & Hybrid RAG Underwriting Engine

**A 100% free, open-source AI/ML underwriting system combining calibrated tabular credit risk modeling (`XGBoost`), Hybrid RAG (`Qdrant` + `BAAI/bge-small-en-v1.5` + `BM25`), agentic orchestration (`LangGraph` + local `Ollama`), and deterministic policy guardrails behind a `FastAPI` service.**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_Workflow-1C3C3C)](https://www.langchain.com/langgraph)
[![Qdrant](https://img.shields.io/badge/Qdrant-Hybrid_RRF-DC244C)](https://qdrant.tech/)
[![Ollama](https://img.shields.io/badge/Ollama-qwen2.5%3A3b-000000)](https://ollama.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

## Table of Contents

- [Architecture](#architecture)
- [Engineering Design Decisions](#engineering-design-decisions)
- [Verified Benchmarks & Live Output](#verified-benchmarks--live-output)
- [5-Minute Local Quickstart](#5-minute-local-quickstart)
- [Testing, Linting & Evaluations](#testing-linting--evaluations)
- [Docker Compose Setup](#docker-compose-setup)
- [Repository Structure](#repository-structure)

---

## Architecture

```mermaid
flowchart LR
    PDF["Borrower PDF Upload"] --> SEC["PDF Validation & Injection Sanitizer"]
    SEC --> EXT["PyMuPDF Profile Extractor"]
    EXT --> ML["Calibrated XGBoost Risk Scorer"]
    EXT --> RAG["Hybrid RAG Retriever (Qdrant RRF: BGE Dense + BM25 Sparse)"]
    POL["Underwriting Policy PDFs"] --> RAG
    ML --> AGENT["LangGraph Synthesis Node (Local Ollama JSON Schema)"]
    RAG --> AGENT
    AGENT --> GUARD["Deterministic Policy Guardrails"]
    GUARD --> MEMO["Cited UnderwritingMemo JSON"]
```

---

## Engineering Design Decisions

- **100% Free & Local Open-Source Stack:** Zero paid API keys required. Runs locally using `Ollama` (`qwen2.5:3b`), `FastEmbed` (`BAAI/bge-small-en-v1.5` + `Qdrant/bm25`), local `Qdrant`, `XGBoost`, `LangGraph`, and `FastAPI`.
- **Hybrid Retrieval with Reciprocal Rank Fusion (RRF):** Pure semantic search often misses exact numerical policy thresholds (e.g., `DTI <= 36.0%`, `FICO >= 720`, `0.45`). Fusing dense `BGE` embeddings with sparse `BM25` scores via `Qdrant` RRF achieves `100.0%` `Recall@5` across policy queries while preserving exact document/page citations.
- **ML + LLM Decision Guardrails:** A calibrated `XGBoost` classifier computes quantitative delinquency probability (`ROC-AUC: 0.8848`, `Brier: 0.0741`), and deterministic policy guardrails enforce hard decline/review rules over the LLM output so small local models cannot hallucinate out-of-policy approvals.
- **Security & Non-Blocking Serving:** Enforces `.pdf` magic-byte (`%PDF-`) and payload-size validation, neutralizes prompt-injection directives inside untrusted borrower notes, runs inference off the event loop (`anyio.to_thread.run_sync`), and returns structured HTTP `503`/`502` responses if `Ollama` is offline or returns invalid JSON.

---

## Verified Benchmarks & Live Output

### 1. Calibrated `XGBoost` Delinquency Model (`src/finsight/ml/train.py`)
Trained on 2,000 synthetic P2P loan records and evaluated on a 500-row stratified holdout split:

| Metric | Score |
| :--- | :---: |
| **ROC-AUC** | `0.8848` |
| **PR-AUC** | `0.6499` |
| **F1 Score** | `0.6066` |
| **Brier Score (Calibration)** | `0.0741` |

### 2. Hybrid RAG & End-to-End Evaluation (`evals/run_evals.py --live-ollama`)
Measured locally with `Qdrant` + `FastEmbed` (`BAAI/bge-small-en-v1.5` + `BM25`) + live `Ollama` (`qwen2.5:3b`):

- **Hybrid RAG Recall@5 (10 policy queries):** `100.0%` (`6.5 ms` avg retrieval latency)
- **Pydantic Schema Validity Rate:** `100.0%`
- **Policy Citation Presence Rate:** `100.0%`
- **Decision Accuracy (5 borrower tiers):** `80.0%` (`4/5` with live `qwen2.5:3b`; `100.0%` in offline guardrailed CI mode)
- **Avg End-to-End Latency (`qwen2.5:3b`):** `4830.4 ms`

| Case | Expected Tier | Live `qwen2.5:3b` Output | ML Delinquency Prob | Citations |
| :--- | :--- | :--- | :---: | :---: |
| `dec-01` | `APPROVE_PRIME` | `APPROVE_PRIME` | `0.0013` | 3 |
| `dec-02` | `APPROVE_STANDARD` | `APPROVE_STANDARD` | `0.0719` | 3 |
| `dec-03` | `MANUAL_REVIEW` | `DECLINE` | `0.4035` | 3 |
| `dec-04` | `DECLINE` | `DECLINE` | `0.8173` | 3 |
| `dec-05` | `DECLINE` | `DECLINE` | `0.9625` | 3 |

<details>
<summary>Sample Live <code>POST /analyze</code> JSON Response (<code>app_02_standard_approve.pdf</code>)</summary>

```json
{
  "applicant_id": "APP-2026-002",
  "applicant_name": "Rohan Kulkarni",
  "decision": "APPROVE_STANDARD",
  "delinquency_probability": 0.0719,
  "risk_band": "LOW",
  "key_risk_factors": [
    "Healthy DTI ratio (35.0% <= 36.0%)"
  ],
  "policy_citations": [
    {
      "doc_name": "commercial_p2p_underwriting_policy.pdf",
      "page_number": 1,
      "section": "Section 1: Core Credit Eligibility & Approval Tiers",
      "quote": "Commercial P2P Underwriting Policy (Page 1) Section 1: Core Credit Eligibility & Approval Tiers 1.1 Prime Tier (Auto-Approve Eligible) - Minimum FICO / Credit Score: 720 or higher..."
    },
    {
      "doc_name": "commercial_p2p_underwriting_policy.pdf",
      "page_number": 2,
      "section": "Section 2: Manual Review Triggers & Automatic Decline Rules",
      "quote": "Commercial P2P Underwriting Policy (Page 2) Section 2: Manual Review Triggers & Automatic Decline Rules 2.1 Mandatory Manual Review Escalation..."
    }
  ],
  "rationale": "The borrower meets the criteria for the Standard Tier as defined by the underwriting policy. Their credit score is 690 (660-719), DTI is 35.0% (<= 43.0%), LTI is 0.3333 (<= 0.55), and XGBoost delinquency probability is 0.0719 (< 0.45).",
  "conditions": []
}
```

</details>

---

## 5-Minute Local Quickstart

### 1. Prerequisites
- Python `3.11+`
- [Ollama](https://ollama.com/) installed locally:
  ```bash
  ollama pull qwen2.5:3b
  ```

### 2. Install & Initialize Data
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -e ".[dev]"
cp .env.example .env

# Generate synthetic policy PDFs, borrower PDFs, and training CSV
python scripts/generate_sample_data.py

# Train the XGBoost delinquency risk model
python -m finsight.ml.train

# Index underwriting policy PDFs into local Qdrant
python scripts/ingest_policies.py
```

### 3. Start the FastAPI Service & Test
Run without `--reload` when using local file-backed Qdrant storage (which locks `./qdrant_data` to a single process):

```bash
uvicorn finsight.api.main:app --host 127.0.0.1 --port 8000
```

Open interactive Swagger UI at `http://127.0.0.1:8000/docs` and upload any sample PDF from `data/applications/`, or test via `curl`:

```bash
curl http://127.0.0.1:8000/health

curl -X POST "http://127.0.0.1:8000/analyze" \
  -F "file=@data/applications/app_02_standard_approve.pdf"
```

---

## Testing, Linting & Evaluations

```bash
ruff check src scripts evals tests
pytest -v
python evals/run_evals.py               # Offline CI baseline
python evals/run_evals.py --live-ollama # Live local Ollama benchmark
```

---

## Docker Compose Setup

To run the API alongside a containerized `Qdrant` server (connecting to `Ollama` on the host):

```bash
docker compose up --build
```

*(Ensure `scripts/generate_sample_data.py`, `python -m finsight.ml.train`, and `QDRANT_URL=http://localhost:6333 python scripts/ingest_policies.py` have populated `./artifacts` and Qdrant.)*

---

## Repository Structure

```text
FinSight/
├── .github/workflows/ci.yml      # Automated ruff + pytest CI
├── Dockerfile & docker-compose.yml
├── LICENSE
├── evals/
│   ├── dataset.json              # Retrieval & underwriting benchmark cases
│   ├── run_evals.py              # Recall@5, schema & citation evaluator
│   └── results.md                # Generated evaluation report
├── scripts/
│   ├── generate_sample_data.py   # Synthetic policy/loan PDFs + CSV generator
│   └── ingest_policies.py        # Qdrant dense+sparse policy indexer
├── src/finsight/
│   ├── agent/                    # LangGraph workflow, schemas & Ollama client
│   ├── api/                      # FastAPI /health and /analyze endpoints
│   ├── ml/                       # XGBoost training & inference scorer
│   ├── rag/                      # PyMuPDF chunker, FastEmbed & Qdrant RRF
│   ├── config.py
│   └── security.py               # PDF magic-byte validation & injection filter
└── tests/                        # Unit & integration tests
```
