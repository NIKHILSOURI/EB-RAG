"""Run ablation/stress sweeps from one base config.

Example:
    python scripts/experiments/run_ablation_suite.py --config configs/experiments/hotpot_our_model.yaml
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from typing import Any

import yaml


def _set_nested(d: dict[str, Any], key: str, value: Any) -> None:
    cur = d
    parts = key.split(".")
    for p in parts[:-1]:
        nxt = cur.get(p)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[p] = nxt
        cur = nxt
    cur[parts[-1]] = value


def _build_jobs() -> list[tuple[str, dict[str, Any]]]:
    jobs: list[tuple[str, dict[str, Any]]] = []
    for alpha in (0.5, 0.6, 0.7, 0.8):
        jobs.append(
            (
                f"fusion_a{alpha}",
                {
                    "quantum.fusion.enabled": True,
                    "quantum.fusion.dense_weight": alpha,
                    "quantum.fusion.quantum_weight": 1.0 - alpha,
                    "quantum.fusion.classical_weight": 0.0,
                },
            )
        )
    for variant in ("overlap_squared", "overlap_blend", "feature_head"):
        jobs.append((f"variant_{variant}", {"quantum.score_variant": variant}))
    for cand, rerank in ((50, 20), (100, 20), (50, 10)):
        jobs.append(
            (
                f"pool_c{cand}_r{rerank}",
                {"retrieval.candidate_pool": cand, "retrieval.rerank_pool": rerank},
            )
        )
    for topk in (3, 5, 7):
        jobs.append((f"topk_{topk}", {"retrieval.top_k": topk}))
    jobs.append(
        (
            "diversity_on",
            {
                "quantum.diversity.enabled": True,
                "quantum.diversity.lambda_penalty": 0.2,
                "quantum.diversity.max_per_document": 1,
            },
        )
    )
    jobs.append(
        (
            "stress_noisy_candidates",
            {
                "evaluation.stress_enabled": True,
                "evaluation.stress_noise_fraction": 0.3,
                "evaluation.stress_noise_candidates": 1000,
            },
        )
    )
    jobs.append(
        (
            "stress_low_recall_first_stage",
            {
                "retrieval.candidate_pool": 20,
                "retrieval.rerank_pool": 10,
                "evaluation.stress_enabled": False,
            },
        )
    )
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--python", type=str, default="python")
    ap.add_argument("--tmp-dir", type=Path, default=Path("artifacts/tmp_configs/ablation_suite"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    base = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not isinstance(base, dict):
        raise SystemExit("Config root must be YAML mapping")

    args.tmp_dir.mkdir(parents=True, exist_ok=True)
    jobs = _build_jobs()
    for name, patch in jobs:
        cfg = yaml.safe_load(yaml.safe_dump(base))
        for k, v in patch.items():
            _set_nested(cfg, k, v)
        exp = cfg.setdefault("experiment", {})
        if isinstance(exp, dict):
            out = str(exp.get("output_subdir", "experiments/run"))
            exp["output_subdir"] = f"{out}_{name}"
        out_cfg = args.tmp_dir / f"{args.config.stem}_{name}.yaml"
        out_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        cmd = [args.python, "-m", "qrag.cli.main", "run-experiment", "--config", str(out_cfg)]
        print(" ".join(cmd))
        if not args.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
