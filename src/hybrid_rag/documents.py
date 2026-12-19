"""Load synthetic banking policy and product documents."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass
class Document:
    doc_id: str
    title: str
    category: str
    product_line: str
    jurisdiction: str
    effective_date: str
    source_path: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    metadata: dict[str, Any]


def _parse_front_matter(raw: str) -> tuple[dict[str, Any], str]:
    if not raw.startswith("---"):
        return {}, raw
    parts = raw.split("---", 2)
    if len(parts) < 3:
        return {}, raw
    meta = yaml.safe_load(parts[1]) or {}
    body = parts[2].strip()
    return meta, body


def load_documents(data_dir: Path) -> list[Document]:
    documents: list[Document] = []
    for path in sorted(data_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        meta, body = _parse_front_matter(raw)
        doc_id = str(meta.get("doc_id") or path.stem)
        documents.append(
            Document(
                doc_id=doc_id,
                title=str(meta.get("title") or path.stem),
                category=str(meta.get("category") or "unknown"),
                product_line=str(meta.get("product_line") or "general"),
                jurisdiction=str(meta.get("jurisdiction") or "US"),
                effective_date=str(meta.get("effective_date") or ""),
                source_path=str(path),
                text=body,
                metadata=meta,
            )
        )
    if not documents:
        raise FileNotFoundError(f"No markdown documents found in {data_dir}")
    return documents


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 420,
    chunk_overlap: int = 80,
) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n# ", "\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[Chunk] = []
    for doc in documents:
        pieces = splitter.split_text(doc.text)
        for idx, piece in enumerate(pieces):
            chunk_id = f"{doc.doc_id}::chunk-{idx:03d}"
            metadata = {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "category": doc.category,
                "product_line": doc.product_line,
                "jurisdiction": doc.jurisdiction,
                "effective_date": doc.effective_date,
                "source_path": doc.source_path,
                "chunk_index": idx,
            }
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc.doc_id,
                    title=doc.title,
                    text=piece.strip(),
                    metadata=metadata,
                )
            )
    return chunks
