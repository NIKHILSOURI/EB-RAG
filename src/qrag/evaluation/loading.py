"""Load saved run artifacts (retrieval-only or full RAG)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class LoadedRun:
    """One experiment or retrieval evaluation directory."""

    root: Path
    kind: str  # "rag" | "retrieval"
    manifest: dict[str, Any]
    summary: dict[str, Any] | None
    retrieval_metrics: dict[str, Any] | None
    per_query_rows: list[dict[str, Any]] | None


def load_run_directory(path: str | Path) -> LoadedRun:
    """Load from a directory containing either RAG outputs or retrieval evaluation."""

    root = Path(path).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Not a directory: {root}")

    summary_path = root / "summary.json"
    rm_path = root / "retrieval_metrics.json"

    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        mf_path = root / "run_manifest.json"
        manifest: dict[str, Any] = {}
        if mf_path.is_file():
            manifest = json.loads(mf_path.read_text(encoding="utf-8"))
        per_query_path = root / "results.jsonl"
        per_query_rows: list[dict[str, Any]] | None = None
        if per_query_path.is_file():
            per_query_rows = []
            with per_query_path.open(encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    per_query_rows.append(json.loads(s))
        return LoadedRun(
            root=root,
            kind="rag",
            manifest=manifest,
            summary=summary,
            retrieval_metrics=None,
            per_query_rows=per_query_rows,
        )

    if rm_path.is_file():
        retrieval_metrics = json.loads(rm_path.read_text(encoding="utf-8"))
        mf_path = root / "run_manifest.json"
        manifest = {}
        if mf_path.is_file():
            manifest = json.loads(mf_path.read_text(encoding="utf-8"))
        return LoadedRun(
            root=root,
            kind="retrieval",
            manifest=manifest,
            summary=None,
            retrieval_metrics=retrieval_metrics,
            per_query_rows=None,
        )

    raise FileNotFoundError(
        f"No summary.json or retrieval_metrics.json under {root}"
    )


def model_row_label(manifest: dict[str, Any], retrieval_metrics: dict[str, Any] | None) -> str:
    """Human-readable model name for tables."""

    rep = manifest.get("reporting") or {}
    run_name = rep.get("run_name") if isinstance(rep, dict) else None
    if isinstance(run_name, str):
        lowered = run_name.lower()
        if "bm25" in lowered and "hybrid" in lowered:
            return "BM25+Dense hybrid"
        if "bm25" in lowered:
            return "BM25 lexical baseline"
        if "cross" in lowered or "rerank" in lowered:
            return "Cross-encoder reranker"

    rr = manifest.get("rerank") or {}
    stage = (
        rr.get("second_stage")
        or (retrieval_metrics or {}).get("second_stage")
        or manifest.get("second_stage")
    )
    if stage == "dense_only":
        return "Dense baseline"
    if stage == "classical_projection":
        return "Classical projection"
    if stage == "quantum":
        return "Quantum-inspired reranker"
    if stage == "bm25":
        return "BM25 lexical baseline"
    if stage == "bm25_hybrid":
        return "BM25+Dense hybrid"
    return str(stage or "unknown")


def dataset_label(manifest: dict[str, Any]) -> str:
    n = str(manifest.get("dataset_name", "")).lower()
    if "hotpot" in n:
        return "HotpotQA"
    if "natural" in n or n in {"nq"}:
        return "Natural Questions"
    return manifest.get("dataset_name", "unknown")
