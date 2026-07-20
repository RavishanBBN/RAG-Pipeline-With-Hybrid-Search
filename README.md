# RAG Pipeline With Hybrid Search

## Core idea

This project lets users ask questions over private documents and get grounded answers with citations. It combines keyword search and vector search, then uses an LLM to generate an answer from the best retrieved content.

The simple presentation line is: this turns company documents into a reliable question-answering system.

## Problem it solves

LLMs do not automatically know private company data, and they can hallucinate when they answer from memory. RAG solves this by retrieving relevant documents first, then asking the model to answer using those documents.

Hybrid search improves retrieval because keyword search is good for exact terms, IDs, names, and codes, while vector search is good for semantic meaning.

## Main users

- Employees searching internal knowledge.
- Support teams answering product questions.
- Legal, finance, or operations teams working with large document sets.
- Developers building knowledge assistants.

## MVP scope

1. Document upload or ingestion from a local folder.
2. Text extraction and chunking.
3. Embedding generation for chunks.
4. Keyword index.
5. Vector index.
6. Hybrid retrieval that merges keyword and vector results.
7. Optional reranking.
8. Answer generation with citations.
9. Feedback collection for answer quality.

## Architecture

The pipeline has two sides:

Ingestion side:

1. Load documents.
2. Extract text.
3. Split text into chunks.
4. Store chunks and metadata.
5. Generate embeddings.
6. Index chunks in keyword and vector search.

Query side:

1. Receive user question.
2. Search keyword index.
3. Search vector index.
4. Merge and rerank results.
5. Build a grounded prompt.
6. Generate answer with citations.
7. Store feedback and trace data.

## Step-by-step build plan

1. Define supported document types.
   Decision: start with PDF, TXT, and Markdown because they cover common use cases without making extraction too complex.

2. Build chunking.
   Decision: use paragraph-aware chunking because random fixed-size chunks can break meaning.

3. Add metadata.
   Decision: store source file, page, section, created date, and access level so answers can cite sources and respect permissions.

4. Build vector search.
   Decision: semantic search helps with questions that do not use the same words as the document.

5. Build keyword search.
   Decision: exact search is critical for product names, error codes, policy numbers, and technical terms.

6. Merge results.
   Decision: hybrid search is better than choosing only one retrieval method.

7. Add reranking.
   Decision: reranking improves final context quality before sending anything to the LLM.

8. Generate cited answers.
   Decision: citations make answers easier to trust and verify.

9. Add feedback.
   Decision: feedback creates training data for future evals and improvements.

## Important decisions and why

- RAG instead of fine-tuning: documents change often; RAG can update knowledge without retraining.
- Hybrid search: balances exact matching and semantic matching.
- Citations required: reduces blind trust in generated text.
- Chunk metadata: enables traceability and permissions.
- Reranking after retrieval: improves answer quality without searching the whole corpus with expensive methods.

## Demo flow

1. Upload a few documents.
2. Show chunks and indexed sources.
3. Ask a question with an exact term.
4. Ask a question phrased differently from the document.
5. Show cited answer.
6. Show source snippets used by the model.

## Success metrics

- Retrieval precision.
- Answer correctness.
- Citation accuracy.
- Lower hallucination rate.
- User feedback score.
- Time saved compared with manual search.

## Current MVP implementation

This folder now contains a runnable standard-library Python MVP:

- `rag.py`: ingestion, chunking, keyword scoring, vector-style cosine scoring, hybrid ranking, and cited answers.
- `server.py`: HTTP API exposing `/ingest`, `/query`, and `/health`.
- `tests.py`: unit tests for ingestion, retrieval, and citations.
- `sample_docs/`: small demo document set.
- `demo_query.json`: sample query body.

Run tests:

```bash
python tests.py
```

Run the service:

```bash
python server.py
```

Ingest sample documents from PowerShell:

```powershell
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8012/ingest `
  -ContentType "application/json" `
  -Body '{ "docs_path": "sample_docs" }'
```

Query the RAG service:

```powershell
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8012/query `
  -ContentType "application/json" `
  -Body (Get-Content .\demo_query.json -Raw)
```

The MVP uses local token counters instead of external embeddings. That keeps the demo dependency-free while preserving the real architecture: ingest documents, chunk them, score results, merge keyword and semantic-style signals, and return citations.
