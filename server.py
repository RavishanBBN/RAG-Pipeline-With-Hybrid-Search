from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from rag import HybridRAG


rag = HybridRAG(index_path=Path("data/index.json"))


class RAGHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/health":
            self._json(200, {"status": "ok", "chunks_indexed": len(rag.chunks)})
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        try:
            payload = self._read_json()
            if self.path == "/ingest":
                docs_path = Path(payload.get("docs_path", "sample_docs"))
                self._json(200, rag.ingest_folder(docs_path))
                return
            if self.path == "/query":
                query = payload.get("query", "")
                top_k = int(payload.get("top_k", 4))
                self._json(200, rag.answer(query, top_k=top_k))
                return
            self._json(404, {"error": "not found"})
        except FileNotFoundError as exc:
            self._json(400, {"error": str(exc)})
        except json.JSONDecodeError:
            self._json(400, {"error": "invalid JSON body"})

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("content-length", "0"))
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def _json(self, status: int, body: dict[str, Any]) -> None:
        encoded = json.dumps(body, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 8012), RAGHandler)
    print("Hybrid RAG service running at http://127.0.0.1:8012")
    print("POST /ingest with {'docs_path': 'sample_docs'} before querying.")
    server.serve_forever()


if __name__ == "__main__":
    main()

