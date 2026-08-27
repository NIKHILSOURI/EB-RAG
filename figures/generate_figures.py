"""
Generate all paper figures for:
  "Embedding-Space Evidence Bridging for Multi-Hop Retrieval-Augmented Generation"
Output: figures/*.pdf  (300 dpi PNG fallback also saved)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from pathlib import Path

OUT = Path(__file__).parent
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

IEEE_COL  = 3.5   # single column inches
IEEE_FULL = 7.16  # double column inches

BLUE   = "#2166AC"
ORANGE = "#D6604D"
GREEN  = "#4DAC26"
GRAY   = "#999999"
LIGHT  = "#F0F0F0"

# ─────────────────────────────────────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────────────────────────────────────

seeds = [11, 22, 33, 42, 55]

dense_em  = [0.2985, 0.2995, 0.2905, 0.3025, 0.3000]
dense_f1  = [0.4351, 0.4373, 0.4257, 0.4341, 0.4309]

class_em  = [0.3525, 0.3540, 0.3245, 0.3260, 0.3325]
class_f1  = [0.4996, 0.5017, 0.4649, 0.4719, 0.4739]

our_em    = [0.3370, 0.3630, 0.3605, 0.3310, 0.3415]
our_f1    = [0.4790, 0.5138, 0.5143, 0.4748, 0.4852]

def stats(vals):
    a = np.array(vals)
    m  = a.mean()
    s  = a.std(ddof=1)
    ci = 1.96 * s / np.sqrt(len(a))
    return m, s, ci

# Seed-42 retrieval @k
ks = [1, 3, 5, 10]
dense_hr   = [0.762,  0.8955, 0.933,  0.962]
class_hr   = [0.7925, 0.911,  0.9435, 0.964]
our_hr     = [0.795,  0.9305, 0.953,  0.974]

dense_rec  = [0.381,   0.600,   0.67325, 0.74525]
class_rec  = [0.39625, 0.64175, 0.71275, 0.779]
our_rec    = [0.3975,  0.65975, 0.725,   0.7915]

dense_ndcg  = [0.762,  0.6257, 0.6627, 0.6916]
class_ndcg  = [0.7925, 0.6648, 0.7008, 0.7273]
our_ndcg    = [0.795,  0.6786, 0.7116, 0.7382]

# Support facts (seed 42)
support = {
    "Dense":      {"prec": 0.1550, "rec": 0.7455, "f1": 0.2564, "cov": 0.5285},
    "Classical":  {"prec": 0.1616, "rec": 0.7790, "f1": 0.2674, "cov": 0.5940},
    "Ours":       {"prec": 0.1643, "rec": 0.7923, "f1": 0.2719, "cov": 0.6105},
}

# Ablations (F1, seed-42)
abl_labels = [
    "Full model",
    "w/o Projection\n(A1)",
    "Cosine scoring\n(A2)",
    "Plain MLP\n(A3)",
    "Pure state K=1\n(A4)",
    "w/o Bridge\n(A5)",
    "MMR diversity\n(A6)",
]
abl_f1 = [0.4748, 0.4335, 0.4856, 0.4812, 0.4815, 0.4688, 0.4776]
abl_em = [0.3310, 0.3015, 0.3375, 0.3340, 0.3345, 0.3260, 0.3295]


# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 1 — System Architecture
# ═══════════════════════════════════════════════════════════════════════════
def fig_architecture():
    fig, ax = plt.subplots(figsize=(IEEE_FULL, 2.6))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 3.2)
    ax.axis("off")

    def box(ax, x, y, w, h, label, sublabel=None, color="#D6EAF8", lw=1.2):
        rect = FancyBboxPatch((x, y), w, h,
                              boxstyle="round,pad=0.08",
                              linewidth=lw, edgecolor="#2C3E50",
                              facecolor=color, zorder=3)
        ax.add_patch(rect)
        cy = y + h / 2 + (0.12 if sublabel else 0)
        ax.text(x + w/2, cy, label, ha="center", va="center",
                fontsize=8, fontweight="bold", zorder=4)
        if sublabel:
            ax.text(x + w/2, y + h/2 - 0.18, sublabel, ha="center", va="center",
                    fontsize=6.5, color="#555555", zorder=4)

    def arrow(ax, x1, y, x2, label=None, color="#2C3E50"):
        ax.annotate("", xy=(x2, y), xytext=(x1, y),
                    arrowprops=dict(arrowstyle="-|>", color=color,
                                   lw=1.2, mutation_scale=10),
                    zorder=5)
        if label:
            mx = (x1 + x2) / 2
            ax.text(mx, y + 0.14, label, ha="center", va="bottom",
                    fontsize=6, color="#555555", zorder=6)

    def varrow(ax, x, y1, y2, label=None, color="#C0392B"):
        ax.annotate("", xy=(x, y2), xytext=(x, y1),
                    arrowprops=dict(arrowstyle="-|>", color=color,
                                   lw=1.2, mutation_scale=9),
                    zorder=5)
        if label:
            ax.text(x + 0.15, (y1+y2)/2, label, va="center",
                    fontsize=6, color=color, zorder=6)

    # Row 1 — main pipeline  (y = 1.9)
    y1 = 1.85
    box(ax, 0.1,  y1, 1.5, 0.75, "Query",          "Natural language\nquestion",     "#EBF5FB")
    box(ax, 1.9,  y1, 1.6, 0.75, "Encoder",         "MiniLM-L6-v2\n+ Projection",    "#D6EAF8")
    box(ax, 3.75, y1, 1.7, 0.75, "FAISS Index",     "Top-100\ncandidates",            "#D6EAF8")
    box(ax, 5.7,  y1, 1.8, 0.75, "Evidence Bridge", "PRF: blend top-3\ndoc embeddings","#FDEBD0", lw=2.0)
    box(ax, 7.75, y1, 1.7, 0.75, "Re-ranking",      "Bures-score\n+ fusion",          "#D5F5E3")
    box(ax, 9.7,  y1, 1.6, 0.75, "Top-k Docs",      "k=10 diverse\nresults",          "#D5F5E3")
    box(ax, 11.5, y1, 1.6, 0.75, "LLM Generator",   "llama3.2-3b\nOllama",            "#F9EBEA")
    box(ax, 13.3, y1, 1.5, 0.75, "Answer",          "Generated\nresponse",            "#EBF5FB")

    cy1 = y1 + 0.375
    arrow(ax, 1.6,  cy1, 1.9)
    arrow(ax, 3.5,  cy1, 3.75, "embed")
    arrow(ax, 5.45, cy1, 5.7,  "top-3")
    arrow(ax, 7.5,  cy1, 7.75, "ψ_enriched")
    arrow(ax, 9.45, cy1, 9.7)
    arrow(ax, 11.3, cy1, 11.5)
    arrow(ax, 13.1, cy1, 13.3)

    # Row 2 — training pipeline (y = 0.3)
    y2 = 0.3
    box(ax, 1.9,  y2, 1.6, 0.65, "Hard Neg.\nMining",  "Candidate pool\n= 100",  "#FEF9E7")
    box(ax, 3.75, y2, 1.7, 0.65, "InfoNCE\nTraining",  "τ=0.07, 15 ep\n12 hard neg", "#FEF9E7")
    box(ax, 5.7,  y2, 1.8, 0.65, "Checkpoint",         "best.pt\nvalidation loss", "#FEF9E7")

    cy2 = y2 + 0.325
    arrow(ax, 3.5,  cy2, 3.75)
    arrow(ax, 5.45, cy2, 5.7)

    # vertical arrow: checkpoint → projection head
    varrow(ax, 6.6, y2 + 0.65, y1, "load weights")

    # Bridge detail callout box
    bx, by = 5.1, 0.05
    ax.text(5.6, 0.18, r"$\psi_{bridge}=\mathrm{mean}(\psi_{d_1},\psi_{d_2},\psi_{d_3})$",
            fontsize=6.5, color="#7D3C98", style="italic", zorder=6)
    ax.text(5.6, 0.02, r"$\psi_{enr}=\mathrm{normalize}(\psi_q + \alpha\cdot\psi_{bridge})$",
            fontsize=6.5, color="#7D3C98", style="italic", zorder=6)

    # section labels
    ax.text(0.1, 3.05, "INFERENCE", fontsize=7.5, fontweight="bold",
            color="#2C3E50", va="top")
    ax.text(1.9, 1.05, "TRAINING", fontsize=7.5, fontweight="bold",
            color="#7D6608", va="top")

    ax.set_title("Figure 1: System Architecture — Evidence-Bridged Neural Re-ranking Pipeline",
                 fontsize=8.5, pad=6)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_architecture.pdf")
    fig.savefig(OUT / "fig1_architecture.png")
    plt.close(fig)
    print("Saved fig1_architecture")


# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Main Results (EM + F1, multi-seed mean ± CI)
# ═══════════════════════════════════════════════════════════════════════════
def fig_main_results():
    fig, axes = plt.subplots(1, 2, figsize=(IEEE_FULL, 2.2), sharey=False)

    models = ["Dense\nBaseline", "Classical\nProjection", "Ours\n(Bridge)"]
    colors = [GRAY, BLUE, GREEN]
    hatches = ["//", "..", ""]

    em_stats  = [stats(dense_em),  stats(class_em),  stats(our_em)]
    f1_stats  = [stats(dense_f1),  stats(class_f1),  stats(our_f1)]

    x = np.arange(3)
    w = 0.55

    for ax, data, ylabel, title in [
        (axes[0], em_stats, "Exact Match",  "(a) Exact Match"),
        (axes[1], f1_stats, "F1 Score",     "(b) F1 Score"),
    ]:
        means = [d[0] for d in data]
        cis   = [d[2] for d in data]

        bars = ax.bar(x, means, width=w, yerr=cis, capsize=4,
                      color=colors, hatch=hatches,
                      error_kw=dict(elinewidth=1.2, ecolor="#333333"),
                      edgecolor="#333333", linewidth=0.8, zorder=3)

        for bar, m, ci in zip(bars, means, cis):
            ax.text(bar.get_x() + bar.get_width()/2,
                    m + ci + 0.004,
                    f"{m:.3f}", ha="center", va="bottom",
                    fontsize=7, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=8.5)
        ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
        ymin = min(means) * 0.93
        ymax = max(m + ci for m, ci in zip(means, cis)) * 1.10
        ax.set_ylim(ymin, ymax)

        # delta annotations above "Ours" bar
        delta_em = means[2] - means[1]
        ax.annotate(f"+{delta_em:.3f} vs Classical",
                    xy=(x[2], means[2] + cis[2] + 0.018),
                    fontsize=6.5, ha="center", color=GREEN, fontweight="bold")

    fig.tight_layout()
    fig.savefig(OUT / "fig2_main_results.pdf")
    fig.savefig(OUT / "fig2_main_results.png")
    plt.close(fig)
    print("Saved fig2_main_results")


# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 3 — Ablation Study (horizontal bar, F1 delta)
# ═══════════════════════════════════════════════════════════════════════════
def fig_ablation():
    # Exclude the full-model row (index 0); show only the 6 ablation variants.
    # Sort from most negative delta to most positive for visual clarity.
    base = abl_f1[0]
    variants = [
        ("No Projection Head (A1)",   abl_f1[1] - base),
        ("No Evidence Bridge (A5)",   abl_f1[5] - base),
        ("No Diversity Re-rank (A6)", abl_f1[6] - base),
        ("Standard MLP Head (A3)",    abl_f1[3] - base),
        ("Single-Pass Scoring (A4)",  abl_f1[4] - base),
        ("Cosine Scoring (A2)",       abl_f1[2] - base),
    ]
    # already sorted negative-to-positive; verify order is correct
    labels_abl = [v[0] for v in variants]
    deltas_abl = [v[1] for v in variants]

    fig, ax = plt.subplots(figsize=(IEEE_COL + 0.6, 2.6))

    colors_abl = [ORANGE if d < 0 else BLUE for d in deltas_abl]
    y = np.arange(len(labels_abl))

    bars = ax.barh(y, deltas_abl, height=0.55,
                   color=colors_abl, edgecolor="white",
                   linewidth=0.8, zorder=3)

    # Delta value labels — short and bold, placed just outside each bar
    for bar, d in zip(bars, deltas_abl):
        sign = "+" if d >= 0 else ""
        pad  = 0.0015 if d >= 0 else -0.0015
        ha   = "left"  if d >= 0 else "right"
        ax.text(d + pad, bar.get_y() + bar.get_height() / 2,
                f"{sign}{d:.3f}",
                va="center", ha=ha, fontsize=8.5, fontweight="bold",
                color="#222222")

    ax.axvline(0, color="#333333", linewidth=1.3, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels(labels_abl, fontsize=8.5)
    ax.set_xlabel(r"$\Delta$F1 vs. EB-RAG (full system)", fontsize=9)
    ax.xaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
    ax.set_xlim(-0.052, 0.018)

    neg_patch = mpatches.Patch(color=ORANGE, label="Component helps (removal hurts)")
    pos_patch = mpatches.Patch(color=BLUE,   label="Component not needed")

    ax.set_title("Ablation: F1 Impact per Design Choice\n(HotpotQA, seed 42)",
                 fontsize=9, pad=5)
    fig.tight_layout()
    # Legend placed below the axes, outside the plot area
    fig.legend(handles=[neg_patch, pos_patch], fontsize=7.5,
               loc="lower center", bbox_to_anchor=(0.5, -0.04),
               ncol=2, framealpha=0.95, edgecolor="#cccccc")
    fig.subplots_adjust(bottom=0.22)
    fig.savefig(OUT / "fig3_ablation.pdf")
    fig.savefig(OUT / "fig3_ablation.png")
    plt.close(fig)
    print("Saved fig3_ablation")


# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 4 — Retrieval Metrics @k  (HitRate + Recall)
# ═══════════════════════════════════════════════════════════════════════════
def fig_retrieval_at_k():
    fig, axes = plt.subplots(1, 2, figsize=(IEEE_FULL, 2.2))

    for ax, (d_vals, c_vals, o_vals), ylabel, title in [
        (axes[0],
         (dense_hr, class_hr, our_hr),
         "Hit Rate@k",
         "(a) Hit Rate@k"),
        (axes[1],
         (dense_rec, class_rec, our_rec),
         "Recall@k",
         "(b) Recall@k"),
    ]:
        styles = [("--", "o", GRAY, "Dense"), ("-.", "s", BLUE, "Classical"), ("-", "^", GREEN, "Ours (Bridge)")]
        for (ls, mk, col, lbl), vals in zip(styles, [d_vals, c_vals, o_vals]):
            ax.plot(ks, vals, linestyle=ls, marker=mk, color=col,
                    linewidth=1.5, markersize=5, label=lbl, zorder=3)
        ax.set_xticks(ks)
        ax.set_xlabel("k")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=8.5)
        ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
        ax.legend(fontsize=7, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(OUT / "fig4_retrieval_at_k.pdf")
    fig.savefig(OUT / "fig4_retrieval_at_k.png")
    plt.close(fig)
    print("Saved fig4_retrieval_at_k")


# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 5 — Multi-Hop Support Facts (HotpotQA-specific)
# ═══════════════════════════════════════════════════════════════════════════
def fig_support_facts():
    fig, ax = plt.subplots(figsize=(IEEE_COL, 2.4))

    models_s = list(support.keys())
    metrics  = ["prec", "rec", "f1", "cov"]
    labels_m = ["Support\nPrecision", "Support\nRecall", "Support\nF1", "All Docs\nCovered"]

    x = np.arange(len(labels_m))
    w = 0.22
    offsets = [-w, 0, w]
    colors_s = [GRAY, BLUE, GREEN]

    for i, (model, offset, col) in enumerate(zip(models_s, offsets, colors_s)):
        vals = [support[model][m] for m in metrics]
        ax.bar(x + offset, vals, width=w, label=model,
               color=col, edgecolor="#333333", linewidth=0.7, zorder=3)
        for xi, v in zip(x + offset, vals):
            ax.text(xi, v + 0.006, f"{v:.3f}", ha="center", va="bottom",
                    fontsize=6, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(labels_m, fontsize=7.5)
    ax.set_ylabel("Score")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.legend(fontsize=7, framealpha=0.9, loc="upper left")
    ax.set_ylim(0, 1.05)
    ax.set_title("Figure 5: Multi-Hop Support Fact Metrics\n(HotpotQA, seed 42)",
                 fontsize=8.5, pad=4)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_support_facts.pdf")
    fig.savefig(OUT / "fig5_support_facts.png")
    plt.close(fig)
    print("Saved fig5_support_facts")


# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 6 — Per-Seed Results (line plot, distinct markers, shaded mean band)
# ═══════════════════════════════════════════════════════════════════════════
def fig_per_seed():
    fig, axes = plt.subplots(1, 2, figsize=(IEEE_FULL, 2.5),
                             gridspec_kw={"wspace": 0.35})

    x = np.arange(len(seeds))
    tick_labels = [str(s) for s in seeds]

    # Each system: (em_vals, f1_vals, color, linestyle, marker, label)
    configs = [
        (dense_em,  dense_f1,  GRAY,  "--", "o", "Dense"),
        (class_em,  class_f1,  BLUE,  "-.", "s", "Proj. Only"),
        (our_em,    our_f1,    GREEN, "-",  "^", "EB-RAG"),
    ]

    for ax, metric_idx, ylabel, title in [
        (axes[0], 0, "Exact Match", "(a) Exact Match"),
        (axes[1], 1, "F1 Score",    "(b) F1 Score"),
    ]:
        for em_vals, f1_vals, col, ls, mk, lbl in configs:
            vals = np.array(em_vals if metric_idx == 0 else f1_vals)
            mu   = vals.mean()

            # Data line with distinct markers; mean encoded in the label
            ax.plot(x, vals, linestyle=ls, marker=mk, color=col,
                    linewidth=1.8, markersize=6,
                    label=f"{lbl}  (mean={mu:.3f})",
                    markerfacecolor="white", markeredgewidth=1.8,
                    markeredgecolor=col, zorder=4)

            # Mean as a thin horizontal rule — no text annotation
            ax.hlines(mu, xmin=-0.3, xmax=len(seeds) - 0.7,
                      linestyle=":", color=col, linewidth=1.0,
                      alpha=0.55, zorder=2)

        ax.set_xticks(x)
        ax.set_xticklabels(tick_labels, fontsize=8.5)
        ax.set_xlabel("Random seed", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(title, fontsize=9)
        ax.set_xlim(-0.4, len(seeds) - 0.4)
        ax.yaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
        # No per-axis legend — use a single shared legend below

    fig.tight_layout()
    # Single shared legend centred below both subplots, outside the axes
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels,
               loc="lower center", bbox_to_anchor=(0.5, -0.04),
               ncol=3, fontsize=8, framealpha=0.95, edgecolor="#cccccc")
    fig.subplots_adjust(bottom=0.22)
    fig.savefig(OUT / "fig6_per_seed.pdf")
    fig.savefig(OUT / "fig6_per_seed.png")
    plt.close(fig)
    print("Saved fig6_per_seed")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    fig_architecture()
    fig_main_results()
    fig_ablation()
    fig_retrieval_at_k()
    fig_support_facts()
    fig_per_seed()
    print("\nAll figures saved to:", OUT.resolve())
