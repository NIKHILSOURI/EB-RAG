# Reranking Upgrade Guide

This project keeps first-stage dense retrieval fixed, and treats classical/quantum components as shortlist rerankers.

## Retrieval stack

- Dense baseline: query embedding + FAISS search gives strong base recall.
- Classical reranker: projection head + cosine rescoring on dense shortlist.
- Quantum-inspired reranker: normalized projected states + quantum-inspired overlap, optionally fused with dense score.
- Hybrid fusion: dense/classical/quantum signals are normalized and fused by configurable weights.

## Why this design

- Better retrieval rank alone does not guarantee better answer quality.
- Dense retrieval is retained as a stable base.
- Quantum/classical rerankers refine candidate ordering.
- Diversity-aware final selection improves multi-hop evidence coverage by reducing redundant passages.

## New config controls

In experiment YAML:

- `retrieval.candidate_pool`: dense FAISS top-N.
- `retrieval.rerank_pool`: shortlist size passed to reranker.
- `retrieval.top_k`: final context size sent to generator.
- `quantum.fusion.*`: weighted score fusion settings.
- `quantum.diversity.*`: diversity-aware final top-k settings.
- `quantum.score_variant`: `overlap_squared`, `overlap_blend`, `feature_head`.
- `projection.train.*`: hard-negative mining, answer-aware positives, validation split, early stopping.

## Example commands

Baseline evaluation:

```powershell
python -m qrag.cli.main run-experiment --config configs/experiments/hotpot_baseline_dense.yaml
```

Classical reranker training:

```powershell
python -m qrag.cli.main train-projection --config configs/experiments/hotpot_baseline_projection.yaml
```

Quantum-inspired reranker training (same projection trainer, quantum inference path):

```powershell
python -m qrag.cli.main train-projection --config configs/experiments/hotpot_our_model.yaml
```

Fusion + diversity run:

```powershell
python -m qrag.cli.main run-experiment --config configs/experiments/hotpot_our_model.yaml
```

Ablation-style runs:

- Dense only: `quantum.enabled=false` and `projection.inference.enabled=false`.
- Classical only: `projection.inference.enabled=true`, `quantum.enabled=false`.
- Quantum only score: `quantum.fusion.enabled=false`.
- Dense+Quantum fusion: `quantum.fusion.enabled=true`.
- Dense+Quantum+diversity: enable both fusion and `quantum.diversity.enabled=true`.

## Training design updates

- Hard negatives are mined from dense shortlist and saved to `projection/mined_negatives.jsonl`.
- Positives are answer-aware when references are available (NQ/Hotpot answer fields).
- Multi-positive supervision is enabled (one training row per positive).
- Validation split and early stopping are used for stable checkpoints.

## Diagnostics and stress tests

- Per-query outputs now include dense/classical/quantum/final scores and unique source-doc count.
- Every run writes `stress_test_report.json` with latency, multi-source coverage, and failure-case sample.
- Hotpot runs also export `all_supporting_docs_covered_top_k` per query and `hotpot_all_supporting_docs_covered_rate` in summary.

## Ablation automation

Run full ablation + stress suite from a base config:

```powershell
python scripts/experiments/run_ablation_suite.py --config configs/experiments/hotpot_our_model.yaml --python .\.venv\Scripts\python.exe
```
