"""Collect and analyse 2WikiMultiHopQA results for the paper."""
import json
import pathlib
import numpy as np
from scipy import stats

seeds = [11, 22, 33, 42, 55]
systems = {
    "Dense":    "results/2wikimultihopqa/dense/runs/run_seed{s}/summary.json",
    "ProjOnly": "results/2wikimultihopqa/classical/runs/run_seed{s}/summary.json",
    "EB-RAG":   "results/2wikimultihopqa/quantum/runs/run_seed{s}/summary.json",
}

# --- per-seed F1 and EM ---
data_f1 = {k: [] for k in systems}
data_em = {k: [] for k in systems}

print("Per-seed EM / F1:")
print(f"  {'Seed':<6} {'Dense-EM':>9} {'Proj-EM':>9} {'EBRAG-EM':>9}  "
      f"{'Dense-F1':>9} {'Proj-F1':>9} {'EBRAG-F1':>9}")
for s in seeds:
    row_em, row_f1 = [], []
    for name, tmpl in systems.items():
        p = pathlib.Path(tmpl.format(s=s))
        d = json.loads(p.read_text())
        row_em.append(d["mean_exact_match"])
        row_f1.append(d["mean_f1"])
        data_em[name].append(d["mean_exact_match"])
        data_f1[name].append(d["mean_f1"])
    print(f"  {s:<6} {row_em[0]:>9.4f} {row_em[1]:>9.4f} {row_em[2]:>9.4f}  "
          f"{row_f1[0]:>9.4f} {row_f1[1]:>9.4f} {row_f1[2]:>9.4f}")

print()
print("Mean +/- Std:")
for name in systems:
    em = np.array(data_em[name])
    f1 = np.array(data_f1[name])
    print(f"  {name:<10} EM={em.mean():.3f}+/-{em.std(ddof=1):.3f}  "
          f"F1={f1.mean():.3f}+/-{f1.std(ddof=1):.3f}")

# --- relative improvement ---
print()
d_f1 = np.mean(data_f1["Dense"])
e_f1 = np.mean(data_f1["EB-RAG"])
rel  = (e_f1 - d_f1) / d_f1 * 100
print(f"Relative F1 gain (EB-RAG over Dense): +{rel:.1f}%")

# --- paired one-tailed t-tests ---
print()
comparisons = [
    ("Dense",    "EB-RAG",   "Dense vs EB-RAG"),
    ("Dense",    "ProjOnly", "Dense vs Proj.Only"),
    ("ProjOnly", "EB-RAG",   "Proj.Only vs EB-RAG"),
]
print("Paired one-tailed t-tests (H1: second > first):")
print(f"  {'Comparison':<26} {'t(4)':>6}  {'p':>7}  sig")
for a, b, label in comparisons:
    t, p2 = stats.ttest_rel(data_f1[b], data_f1[a])
    p1 = p2 / 2
    sig = "***" if p1 < 0.001 else "**" if p1 < 0.01 else "*" if p1 < 0.05 else "n.s."
    print(f"  {label:<26} {t:>6.2f}  {p1:>7.4f}  {sig}")

# --- seed-42 retrieval @k ---
print()
print("HR@k  (seed 42):")
print(f"  {'System':<10} HR@1   HR@3   HR@5   HR@10")
for name, tmpl in systems.items():
    p = pathlib.Path(tmpl.format(s=42))
    d = json.loads(p.read_text())
    hr = d["retrieval_metrics_macro"]["hit_rate_at_k"]
    print(f"  {name:<10} {hr['1']:.3f}  {hr['3']:.3f}  {hr['5']:.3f}  {hr['10']:.3f}")

# --- supporting-doc coverage ---
print()
print("Supporting-doc metrics (seed 42):")
print(f"  {'System':<10} Prec   Rec    F1     Cov")
for name, tmpl in systems.items():
    p = pathlib.Path(tmpl.format(s=42))
    d = json.loads(p.read_text())
    prec = d.get("mean_support_precision", 0)
    rec  = d.get("mean_support_recall", 0)
    f1s  = d.get("mean_support_f1", 0)
    cov  = d.get("hotpot_all_supporting_docs_covered_rate", 0)
    prec = prec or 0.0; rec = rec or 0.0; f1s = f1s or 0.0; cov = cov or 0.0
    print(f"  {name:<10} {prec:.3f}  {rec:.3f}  {f1s:.3f}  {cov:.3f}")
