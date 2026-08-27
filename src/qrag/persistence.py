"""Serialize corpus artifacts (chunks, queries) to JSONL."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from qrag.data.schemas import Chunk, QueryExample


def save_chunks_jsonl(chunks: list[Chunk], path: str | Path) -> None:
    """Write chunks as one JSON object per line."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            row: dict[str, Any] = {
                "id": c.id,
                "document_id": c.document_id,
                "text": c.text,
                "token_start": c.token_start,
                "token_end": c.token_end,
                "metadata": c.metadata,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_chunks_jsonl(path: str | Path) -> list[Chunk]:
    """Load :func:`save_chunks_jsonl` output."""

    path = Path(path)
    chunks: list[Chunk] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            chunks.append(
                Chunk(
                    id=row["id"],
                    document_id=row["document_id"],
                    text=row["text"],
                    token_start=int(row["token_start"]),
                    token_end=int(row["token_end"]),
                    metadata=row.get("metadata") or {},
                )
            )
    return chunks


def save_queries_jsonl(queries: list[QueryExample], path: str | Path) -> None:
    """Write query examples including gold id sets."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for q in queries:
            row: dict[str, Any] = {
                "query_id": q.query_id,
                "query": q.query,
                "gold_document_ids": sorted(q.gold_document_ids),
                "gold_chunk_ids": sorted(q.gold_chunk_ids),
                "metadata": q.metadata,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_queries_jsonl(path: str | Path) -> list[QueryExample]:
    """Load :func:`save_queries_jsonl` output."""

    path = Path(path)
    queries: list[QueryExample] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            gd = frozenset(str(x) for x in row.get("gold_document_ids") or [])
            gc = frozenset(str(x) for x in row.get("gold_chunk_ids") or [])
            queries.append(
                QueryExample(
                    query_id=str(row["query_id"]),
                    query=str(row["query"]),
                    gold_document_ids=gd,
                    gold_chunk_ids=gc,
                    metadata=row.get("metadata") or {},
                )
            )
    return queries
