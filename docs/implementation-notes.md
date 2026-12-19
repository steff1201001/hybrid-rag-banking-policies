# Implementation notes

These notes record decisions and measurements from building the hybrid RAG demo in this repository.

## Corpus and chunking

The source set is 14 synthetic markdown documents with YAML front matter. After `RecursiveCharacterTextSplitter` with `chunk_size=420` and `chunk_overlap=80`, the index contained 44 chunks. Headings such as `## Fees and grace amount` were kept as split points so fee, eligibility, and rate sections tended to stay together.

An earlier extractive answerer stopped as soon as query tokens were covered. That caused the Business Checking fee question to keep a Student Checking sentence and skip the `$15` / `$5,000` waiver sentences. Removing the early stop and ranking sentences with title overlap plus chunk rank fixed that miss. The golden-set keyword accuracy moved from 0.875 to 1.000 after those generator changes.

## Embeddings

`RAG_EMBEDDING_BACKEND=auto` loads MiniLM when `sentence-transformers` and the model weights are available. The first successful load in this environment downloaded `sentence-transformers/all-MiniLM-L6-v2` and produced 384-dimensional vectors.

Chroma 1.5.9 initially installed `tokenizers==1.0.0`, which conflicted with the Transformers version pulled in by sentence-transformers (`tokenizers>=0.23.1,<0.24.0`). Pinning `tokenizers>=0.23.1,<0.24.0` restored MiniLM import while Chroma continued to work.

If MiniLM cannot be imported or downloaded, `HashingEmbedder` builds a signed hashing vector from unigrams and bigrams. That path is deterministic and was used to confirm the test suite can run without a model download.

## Hybrid retrieval and reranking

Dense search uses Chroma cosine distance. BM25 uses `rank_bm25.BM25Okapi` over the same chunks. Reciprocal rank fusion uses `k=60`. Metadata filters are applied to both retrievers before fusion.

The reranker is local rather than a cross-encoder so the demo stays CPU-friendly. The score is a weighted mix of lexical overlap (0.40), dense similarity (0.30), normalized fusion score (0.20), normalized BM25 (0.10), plus a small title boost, then clipped to 1.0.

A first reranker version could produce scores above 1.0 because the title boost was added after the weighted sum. Clipping kept confidence values in a readable range without changing ranking on the golden set.

## Refusal, citations, and generation

Refusal triggers when retrieved context covers too few query content terms, the top rerank score is weak, or the combined confidence is below 0.22. Out-of-scope prompts such as baking instructions and weather questions were refused in the evaluation run.

Citations are the chunks whose sentence markers appear in the answer. The extractive generator copies sentences from retrieved chunks and never invents rates or fees. If `OPENAI_API_KEY` is present, the OpenAI-compatible generator is used with the same numbered context and citation requirement.

Faithfulness is computed as the fraction of answer content tokens found in the retrieved context. Because the default generator is extractive, mean faithfulness on the golden run was 1.0000.

## Logging and API

Each query appends one JSON object to `logs/queries.jsonl`, including retrieved chunk text, ranks, citations, refusal flag, and latency. Direct file writes were added after pytest's logging capture left the stdlib file handler empty during tests.

FastAPI serves the demo UI at `/` and JSON endpoints at `/query`, `/health`, and `/evaluate`. A local smoke test returned the `$35` overdraft fee with `POL-OD-001` citations and refused the sourdough question.

## Measured evaluation

`scripts/evaluate.py` was run with MiniLM embeddings and the extractive generator:

- retrieval recall@5: 1.0000
- citation accuracy: 1.0000
- mean faithfulness: 1.0000
- answer keyword accuracy: 1.0000
- refusal accuracy: 1.0000

The same golden set was also scored with the hashing embedder. That offline run produced retrieval recall@5 1.0000, citation accuracy 1.0000, mean faithfulness 1.0000, answer keyword accuracy 1.0000, and refusal accuracy 1.0000.

These figures come from the 20-item synthetic golden set in this repository. They describe this demo corpus and should not be read as production banking-search benchmarks.

## Production notes

Chroma is the local store used here. A pgvector table with the same chunk IDs, metadata filters, and embedding dimension would be the natural production swap. The BM25 index, RRF fusion, reranker, refusal checks, and citation contract can stay unchanged.
