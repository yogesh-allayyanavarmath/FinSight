"""Index all underwriting policy PDFs under data/policies into local Qdrant."""

from __future__ import annotations

from pathlib import Path

from finsight.rag.chunker import chunk_policy_pdf
from finsight.rag.retriever import HybridPolicyRetriever


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    policies_dir = root / "data" / "policies"
    pdf_paths = sorted(policies_dir.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(
            f"No policy PDFs found in {policies_dir}. Run scripts/generate_sample_data.py first."
        )

    all_chunks = []
    for pdf_path in pdf_paths:
        chunks = chunk_policy_pdf(pdf_path)
        all_chunks.extend(chunks)
        print(f"Chunked {pdf_path.name}: {len(chunks)} chunks")

    retriever = HybridPolicyRetriever()
    indexed = retriever.index_chunks(all_chunks)
    print(f"Indexed {indexed} policy chunks into Qdrant collection '{retriever.collection_name}'")


if __name__ == "__main__":
    main()
