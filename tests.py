import tempfile
import unittest
from pathlib import Path

from rag import HybridRAG


class HybridRAGTests(unittest.TestCase):
    def make_docs(self) -> tuple[tempfile.TemporaryDirectory, Path]:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        docs_path = Path(temp_dir.name) / "docs"
        docs_path.mkdir()
        (docs_path / "gateway.md").write_text(
            "The LLM gateway controls model routing, fallback providers, rate limits, and cost logs.",
            encoding="utf-8",
        )
        (docs_path / "rag.md").write_text(
            "Hybrid search combines keyword search and vector search to retrieve grounded document context.",
            encoding="utf-8",
        )
        return temp_dir, docs_path

    def test_ingest_creates_chunks(self):
        temp_dir, docs_path = self.make_docs()
        rag = HybridRAG(Path(temp_dir.name) / "index.json")
        summary = rag.ingest_folder(docs_path)
        self.assertEqual(summary["documents_indexed"], 2)
        self.assertEqual(summary["chunks_indexed"], 2)

    def test_hybrid_search_finds_exact_keyword_match(self):
        temp_dir, docs_path = self.make_docs()
        rag = HybridRAG(Path(temp_dir.name) / "index.json")
        rag.ingest_folder(docs_path)
        results = rag.search("fallback rate limits")
        self.assertEqual(results[0].chunk.source, "gateway.md")

    def test_answer_returns_citations(self):
        temp_dir, docs_path = self.make_docs()
        rag = HybridRAG(Path(temp_dir.name) / "index.json")
        rag.ingest_folder(docs_path)
        answer = rag.answer("How does hybrid search work?")
        self.assertGreaterEqual(len(answer["citations"]), 1)
        self.assertIn("source", answer["citations"][0])


if __name__ == "__main__":
    unittest.main()

