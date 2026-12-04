"""Automated evaluation harness for Hybrid RAG Recall@5, schema validity, citations, and latency."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from finsight.agent.llm import DecisionSynthesis, OllamaStructuredClient
from finsight.agent.schemas import UnderwritingMemo
from finsight.agent.workflow import UnderwritingWorkflow
from finsight.ml.scorer import CreditRiskScorer
from finsight.rag.chunker import chunk_policy_pdf
from finsight.rag.retriever import HybridPolicyRetriever


class RuleGroundedSynthesisClient:
    """Deterministic local synthesis client used when Ollama is offline during CI/evals."""

    def synthesize(self, system_prompt: str, user_prompt: str) -> DecisionSynthesis:
        del system_prompt
        # Extract key signals from user_prompt to propose an initial tier before guardrails run
        score_line = next(
            (ln for ln in user_prompt.splitlines() if ln.startswith("Credit Score:")), ""
        )
        score = int(score_line.split(":")[1].strip()) if ":" in score_line else 650

        if "risk_band=HIGH" in user_prompt or score < 620:
            decision = "DECLINE"
            rationale = "Borrower violates automatic decline thresholds per underwriting policy Section 2.2."
            conditions = ["Provide adverse action notice with quantitative risk factors."]
        elif "risk_band=LOW" in user_prompt and score >= 720:
            decision = "APPROVE_PRIME"
            rationale = "Borrower satisfies Prime Tier eligibility criteria in policy Section 1.1."
            conditions = ["Verify two most recent pay stubs prior to disbursement."]
        elif "risk_band=LOW" in user_prompt and score >= 660:
            decision = "APPROVE_STANDARD"
            rationale = "Borrower meets Standard Tier criteria under policy Section 1.2."
            conditions = ["Confirm W-2 and standard pricing schedule."]
        else:
            decision = "MANUAL_REVIEW"
            rationale = (
                "Application triggers mandatory manual review rules under policy Section 2.1."
            )
            conditions = ["Escalate to senior underwriter for utilization and tenure review."]

        return DecisionSynthesis(decision=decision, rationale=rationale, conditions=conditions)


def run_evaluation(use_live_ollama: bool = False) -> dict[str, object]:
    root = Path(__file__).resolve().parents[1]
    dataset = json.loads((root / "evals" / "dataset.json").read_text(encoding="utf-8"))

    # Index policies into an isolated in-memory Qdrant instance with real FastEmbed BGE+BM25
    from qdrant_client import QdrantClient

    retriever = HybridPolicyRetriever(
        collection_name="eval_policies",
        client=QdrantClient(":memory:"),
    )
    chunks = []
    for pdf_path in sorted((root / "data" / "policies").glob("*.pdf")):
        chunks.extend(chunk_policy_pdf(pdf_path))
    retriever.index_chunks(chunks)

    # 1. Retrieval Recall@5 evaluation
    retrieval_hits = 0
    retrieval_latencies_ms: list[float] = []
    for case in dataset["retrieval_cases"]:
        t0 = time.perf_counter()
        results = retriever.search(case["query"], top_k=5)
        retrieval_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        matched = any(
            r.doc_name == case["expected_doc"]
            and r.page_number == case["expected_page"]
            and case["must_contain"].lower() in r.text.lower()
            for r in results
        )
        if matched:
            retrieval_hits += 1

    recall_at_5 = retrieval_hits / len(dataset["retrieval_cases"])

    # 2. End-to-end decision evaluation
    scorer = CreditRiskScorer(root / "artifacts" / "risk_model.joblib")
    llm_mode = "Live Ollama"
    if use_live_ollama:
        ollama = OllamaStructuredClient()
        if not ollama.is_healthy():
            raise RuntimeError("Ollama is not reachable at configured OLLAMA_BASE_URL.")
        llm_client = ollama
    else:
        llm_mode = "Offline Guardrailed Baseline (Ollama-free CI mode)"
        llm_client = RuleGroundedSynthesisClient()

    workflow = UnderwritingWorkflow(scorer=scorer, retriever=retriever, llm_client=llm_client)

    schema_valid = 0
    citation_present = 0
    decision_matches = 0
    e2e_latencies_ms: list[float] = []
    case_rows: list[dict[str, object]] = []

    for case in dataset["decision_cases"]:
        pdf_bytes = (root / "data" / "applications" / case["pdf"]).read_bytes()
        t0 = time.perf_counter()
        memo = workflow.run(pdf_bytes)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        e2e_latencies_ms.append(elapsed_ms)

        if isinstance(memo, UnderwritingMemo):
            schema_valid += 1
        if len(memo.policy_citations) > 0:
            citation_present += 1
        if memo.decision == case["expected_decision"]:
            decision_matches += 1

        case_rows.append(
            {
                "id": case["id"],
                "expected": case["expected_decision"],
                "predicted": memo.decision,
                "prob": memo.delinquency_probability,
                "citations": len(memo.policy_citations),
                "latency_ms": round(elapsed_ms, 1),
            }
        )

    total_dec = len(dataset["decision_cases"])
    summary = {
        "llm_mode": llm_mode,
        "retrieval_cases": len(dataset["retrieval_cases"]),
        "recall_at_5": round(recall_at_5, 4),
        "avg_retrieval_ms": round(sum(retrieval_latencies_ms) / len(retrieval_latencies_ms), 1),
        "decision_cases": total_dec,
        "decision_accuracy": round(decision_matches / total_dec, 4),
        "schema_validity_rate": round(schema_valid / total_dec, 4),
        "citation_presence_rate": round(citation_present / total_dec, 4),
        "avg_e2e_ms": round(sum(e2e_latencies_ms) / len(e2e_latencies_ms), 1),
        "cases": case_rows,
    }
    return summary


def write_results_markdown(summary: dict[str, object], out_path: Path) -> None:
    lines = [
        "# FinSight Evaluation Results",
        "",
        f"- **LLM Mode:** {summary['llm_mode']}",
        f"- **Hybrid RAG Recall@5 ({summary['retrieval_cases']} queries):** {summary['recall_at_5'] * 100:.1f}%",
        f"- **Avg Retrieval Latency:** {summary['avg_retrieval_ms']} ms",
        f"- **Decision Accuracy ({summary['decision_cases']} cases):** {summary['decision_accuracy'] * 100:.1f}%",
        f"- **Pydantic Schema Validity Rate:** {summary['schema_validity_rate'] * 100:.1f}%",
        f"- **Citation Presence Rate:** {summary['citation_presence_rate'] * 100:.1f}%",
        f"- **Avg End-to-End Latency:** {summary['avg_e2e_ms']} ms",
        "",
        "## Per-Application Breakdown",
        "",
        "| Case | Expected | Predicted | ML Delinquency Prob | Citations | Latency (ms) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: |",
    ]
    for row in summary["cases"]:  # type: ignore[attr-defined]
        lines.append(
            f"| {row['id']} | `{row['expected']}` | `{row['predicted']}` | "
            f"{row['prob']:.4f} | {row['citations']} | {row['latency_ms']} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FinSight Hybrid RAG & Decision Evals")
    parser.add_argument("--live-ollama", action="store_true", help="Use live local Ollama server")
    args = parser.parse_args()

    summary = run_evaluation(use_live_ollama=args.live_ollama)
    out_path = Path(__file__).resolve().parent / "results.md"
    write_results_markdown(summary, out_path)
    print(f"Wrote evaluation summary to {out_path}")
    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, indent=2))


if __name__ == "__main__":
    main()
