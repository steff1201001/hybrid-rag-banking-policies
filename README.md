# Advanced Hybrid RAG System for Banking Policies & Product Knowledge

Python, LangChain/LlamaIndex, Hybrid Retrieval (Dense + BM25), Reranking, FastAPI, Chroma/pgvector

This repository is an end-to-end retrieval-augmented generation demo over synthetic Northbridge Bank policy and product documents. It combines dense embeddings with BM25 sparse search, fuses the ranked lists, reranks the candidates, cites sources, and refuses low-confidence out-of-scope questions.

## Resume highlights

- Designed and built an end-to-end Retrieval-Augmented Generation pipeline over synthetic banking policy and product documents, combining dense embeddings with BM25 sparse search and reciprocal rank fusion for improved retrieval quality.
- Implemented reranking, metadata filtering, and explicit source citations so answers remained grounded in retrieved chunks, with a confidence-based refusal mechanism to reduce hallucination risk on out-of-scope queries.
- Created a golden evaluation set and measured retrieval recall, citation accuracy, and answer faithfulness; iterated on chunking and ranking strategies to raise relevance of returned context.
- Exposed the system through a FastAPI endpoint and demo UI with structured logging of queries and retrieved context.

## Architecture

1. **Ingest.** Markdown files in `data/documents/` are parsed for YAML front matter (`doc_id`, `category`, `product_line`, and related fields). LangChain `RecursiveCharacterTextSplitter` splits each document into overlapping chunks.
2. **Index.** Chunks are embedded locally with `sentence-transformers/all-MiniLM-L6-v2` and stored in Chroma. A deterministic hashing embedder is used when MiniLM cannot be loaded, so tests can run offline. BM25 is built over the same chunk texts with `rank-bm25`.
3. **Retrieve.** A query is optionally filtered by metadata (`category`, `product_line`, `jurisdiction`). Dense Chroma search and BM25 each return candidates. Reciprocal rank fusion merges the two ranked lists.
4. **Rerank.** A local reranker scores fused candidates with lexical overlap, dense similarity, fusion rank, BM25 score, and a title match boost.
5. **Refuse or answer.** Confidence combines the top rerank score with query-term coverage in the retrieved context. Low-confidence or out-of-scope questions receive a refusal instead of a guessed answer.
6. **Generate.** If `OPENAI_API_KEY` is set, the service calls an OpenAI-compatible chat model and requires inline citations. Otherwise a local extractive generator answers only with sentences copied from retrieved chunks.
7. **Serve and log.** FastAPI exposes `/query`, `/health`, `/evaluate`, and a demo UI at `/`. Each query writes a JSON line to `logs/queries.jsonl` with the question, filters, retrieved chunks, citations, and answer.

Chroma is the default local vector store. The same retrieval interface can be pointed at pgvector in a production Postgres deployment; this demo keeps Chroma so the project runs without an external database.

## Corpus

`data/documents/` contains 14 synthetic documents covering overdrafts, wires, card rewards, mortgages, KYC/AML, disputes, privacy, fraud, personal loans, high-yield savings, CDs, business checking, HELOCs, and student checking.

`data/golden_eval.json` is the golden set: 16 in-scope questions with expected document IDs and answer keywords, plus 4 out-of-scope questions that should be refused.

## Evaluation

Metrics below were computed by `scripts/evaluate.py` on this repository after the MiniLM index was built. They are measured results from that run, not published benchmark numbers.

| Metric | Value |
| --- | --- |
| Golden items | 20 (16 in-scope, 4 out-of-scope) |
| Retrieval recall@5 | 1.0000 |
| Citation accuracy | 1.0000 |
| Mean answer faithfulness | 1.0000 |
| Answer keyword accuracy | 1.0000 |
| Refusal accuracy | 1.0000 |
| Embedding backend | minilm |
| Generator | extractive-local |

Faithfulness is the share of answer content tokens that appear in the retrieved chunks. Citation accuracy is the share of in-scope questions whose cited documents include the expected source. The hashing fallback also passed the automated test suite offline.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The first MiniLM run downloads `sentence-transformers/all-MiniLM-L6-v2`. To force the offline hashing embedder:

```bash
export RAG_EMBEDDING_BACKEND=hashing
```

Optional generation with a hosted model:

```bash
export OPENAI_API_KEY=your_key_here
```

## Run

```bash
export PYTHONPATH=src
python scripts/serve.py
```

Or run the container, which uses the offline hashing embedder:

```bash
docker build -t hybrid-rag-banking-policies .
docker run --rm -p 8000:8000 hybrid-rag-banking-policies
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000). The console loads service health, golden-set questions, metadata filters, cited answers, retrieved ranks, and a golden evaluation run.

Example API call:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the standard overdraft fee?", "category": "policy"}'
```

Run evaluation:

```bash
python scripts/evaluate.py
```

Run tests:

```bash
pytest
```

## Project layout

```
data/documents/          Synthetic banking policies and product sheets
data/golden_eval.json    Golden evaluation questions
src/hybrid_rag/          Retrieval, reranking, generation, API, and UI
scripts/evaluate.py      Golden-set evaluation runner
scripts/serve.py         FastAPI demo server
tests/                   Unit and API tests
docs/implementation-notes.md
```

## License

MIT. See [LICENSE](LICENSE).
