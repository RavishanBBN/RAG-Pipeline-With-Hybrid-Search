from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    section: int
    text: str
    tokens: dict[str, int]


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    keyword_score: float
    vector_score: float
    hybrid_score: float


class HybridRAG:
    def __init__(self, index_path: Path):
        self.index_path = index_path
        self.chunks: list[Chunk] = []
        self.document_frequency: Counter[str] = Counter()
        if index_path.exists():
            self.load()

    def ingest_folder(self, docs_path: Path) -> dict[str, Any]:
        if not docs_path.exists():
            raise FileNotFoundError(f"docs folder not found: {docs_path}")

        chunks: list[Chunk] = []
        for path in sorted(docs_path.glob("*")):
            if path.suffix.lower() not in {".txt", ".md"} or not path.is_file():
                continue
            chunks.extend(self._chunk_file(path))

        self.chunks = chunks
        self._rebuild_document_frequency()
        self.save()
        return {"documents_indexed": len({chunk.source for chunk in chunks}), "chunks_indexed": len(chunks)}

    def search(self, query: str, top_k: int = 4) -> list[SearchResult]:
        query_tokens = Counter(tokenize(query))
        if not query_tokens:
            return []

        results: list[SearchResult] = []
        for chunk in self.chunks:
            chunk_tokens = Counter(chunk.tokens)
            keyword = keyword_score(query_tokens, chunk_tokens)
            vector = cosine_score(query_tokens, chunk_tokens)
            hybrid = (0.55 * keyword) + (0.45 * vector)
            if hybrid > 0:
                results.append(SearchResult(chunk, keyword, vector, hybrid))

        return sorted(results, key=lambda result: result.hybrid_score, reverse=True)[:top_k]

    def answer(self, query: str, top_k: int = 4) -> dict[str, Any]:
        results = self.search(query, top_k=top_k)
        if not results:
            return {
                "answer": "I could not find relevant context in the indexed documents.",
                "citations": [],
                "results": [],
            }

        citation_labels = []
        answer_parts = []
        for idx, result in enumerate(results, start=1):
            label = f"[{idx}] {result.chunk.source} section {result.chunk.section}"
            citation_labels.append(
                {
                    "id": idx,
                    "source": result.chunk.source,
                    "section": result.chunk.section,
                    "score": round(result.hybrid_score, 4),
                }
            )
            answer_parts.append(f"{label}: {result.chunk.text}")

        answer = (
            "Based on the retrieved documents, the strongest context is:\n"
            + "\n".join(answer_parts)
            + "\n\nUse these citations to verify the answer."
        )
        return {
            "answer": answer,
            "citations": citation_labels,
            "results": [serialize_result(result) for result in results],
        }

    def save(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"chunks": [asdict(chunk) for chunk in self.chunks]}
        self.index_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self) -> None:
        payload = json.loads(self.index_path.read_text(encoding="utf-8"))
        self.chunks = [Chunk(**chunk) for chunk in payload.get("chunks", [])]
        self._rebuild_document_frequency()

    def _chunk_file(self, path: Path, max_words: int = 90) -> list[Chunk]:
        text = path.read_text(encoding="utf-8")
        paragraphs = [paragraph.strip() for paragraph in re.split(r"\n\s*\n", text) if paragraph.strip()]
        chunks: list[Chunk] = []
        current: list[str] = []
        section = 1

        for paragraph in paragraphs:
            if word_count(" ".join(current + [paragraph])) > max_words and current:
                chunks.append(make_chunk(path.name, section, " ".join(current)))
                current = []
                section += 1
            current.append(paragraph)

        if current:
            chunks.append(make_chunk(path.name, section, " ".join(current)))
        return chunks

    def _rebuild_document_frequency(self) -> None:
        self.document_frequency = Counter()
        for chunk in self.chunks:
            self.document_frequency.update(set(chunk.tokens))


def make_chunk(source: str, section: int, text: str) -> Chunk:
    return Chunk(
        id=f"{source}:{section}",
        source=source,
        section=section,
        text=text,
        tokens=dict(Counter(tokenize(text))),
    )


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN_RE.finditer(text)]


def word_count(text: str) -> int:
    return len(text.split())


def keyword_score(query_tokens: Counter[str], chunk_tokens: Counter[str]) -> float:
    matches = sum(min(count, chunk_tokens.get(token, 0)) for token, count in query_tokens.items())
    return matches / max(1, sum(query_tokens.values()))


def cosine_score(query_tokens: Counter[str], chunk_tokens: Counter[str]) -> float:
    dot = sum(count * chunk_tokens.get(token, 0) for token, count in query_tokens.items())
    query_norm = math.sqrt(sum(count * count for count in query_tokens.values()))
    chunk_norm = math.sqrt(sum(count * count for count in chunk_tokens.values()))
    if query_norm == 0 or chunk_norm == 0:
        return 0.0
    return dot / (query_norm * chunk_norm)


def serialize_result(result: SearchResult) -> dict[str, Any]:
    return {
        "chunk_id": result.chunk.id,
        "source": result.chunk.source,
        "section": result.chunk.section,
        "text": result.chunk.text,
        "keyword_score": round(result.keyword_score, 4),
        "vector_score": round(result.vector_score, 4),
        "hybrid_score": round(result.hybrid_score, 4),
    }

