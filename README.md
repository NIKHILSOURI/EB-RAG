# Q-RAG

**Q-RAG** is a research-oriented **retrieval-augmented generation (RAG)** toolkit. It combines:

1. **Dense retrieval** (sentence embeddings + FAISS)
2. **Second-stage reranking** (classical learned projection **or** quantum-inspired similarity on projected states)
3. **Answer generation** (Hugging Face Transformers **or** a local **Ollama** server)

You can benchmark retrieval alone, train projection heads, and run **end-to-end experiments** that save prompts, retrieved passages, answers, and **retrieval + answer + grounding + (optional) Hotpot support metrics**, timings, and **`run_manifest.json`** for reproducible comparisons.

---

## Project overview

- **Goal:** A full RAG stack with clear stages, YAML configs, and saved artifacts under `artifacts/`.
- **Fixed by design:** The **embedding model** and **FAISS index** are built once; reranking only reorders a **shortlist** (it does not rebuild the index).
- **Configs:** Set models in **`configs/default.yaml`**—do not hardcode model names in code. Use `embedding.model_name`, `generation.hf_model` or `generation.ollama_model`, etc.
- **Evaluation / reporting:** `evaluation.*` and `reporting.*` in YAML control multi-cutoff metrics (`ks`), toggles (hit rate, faithfulness, Hotpot support), and merged **CSV / JSON / Markdown** (optional LaTeX) tables via **`compare-runs`**.

---

## Architecture (high level)

```
Query → query embedding → FAISS top-N → optional rerank → top-k chunks
     → prompt (system + passages + question + instructions) → LLM → answer
```

End-to-end experiment outputs go to `artifacts/<artifacts_dir>/<experiment.output_subdir>/` (e.g. `artifacts/nq_csv/experiments/latest/`):

| File | Contents |
|------|-----------|
| `results.jsonl` | Per query: chunk/document ids, **scores**, prompt, generated answer, gold refs, EM/F1, faithfulness, context metrics at each **k** in `evaluation.ks`, per-stage **timings** (ms), Hotpot support fields when applicable |
| `summary.json` | Macro means: retrieval (`retrieval_metrics_macro`), EM/F1, faithfulness, context means per **k**, optional Hotpot support means, **`timing_summary`**, query counts |
| `run_manifest.json` | Snapshot of embedding model, generator, **top_k**, **candidate pool**, rerank mode—use when comparing runs |

Retrieval-only evaluation (no generation) also writes **`artifacts/<artifacts_dir>/evaluation/retrieval_metrics.json`** (+ **`run_manifest.json`** there). Merged comparison tables default to **`artifacts/reports/<natural_questions|hotpotqa>/`** (see `reporting.report_dir`).

---

## Models (three types)

1. **Encoder (retrieval)** — e.g. `sentence-transformers/all-MiniLM-L6-v2`. Same model embeds queries and chunks.
2. **Reranker (optional)** — **Classical:** MLP + cosine on candidates. **Quantum-inspired:** normalized state and configurable similarity—see `quantum:` in YAML.
3. **Generator** — **Hugging Face** (`generation.backend: huggingface`) or **Ollama** (`generation.backend: ollama`).

---

## Prerequisites (Windows)

Install these first:

- **Python 3.10 or 3.11** — from [python.org](https://www.python.org/downloads/) (check “Add Python to PATH” during setup).
- **Git** — from [git-scm.com](https://git-scm.com/download/win) or your package manager.
- **Ollama for Windows** — from the [Ollama download page](https://ollama.com/download). After install, the app can run in the background; the CLI should work in PowerShell. Ollama supports automatic updates via the app.

Open **PowerShell** and verify:

```powershell
python --version
git --version
ollama --version
```

If `ollama --version` prints a version, Ollama is on your PATH.

---

## Open the project folder

Your project root should contain at least:

`configs/`, `src/`, `tests/`, `pyproject.toml`

Example:

```powershell
cd C:\path\to\your\Q-RAG
```

(Use your real path—the folder name may differ.)

---

## Create and activate a virtual environment (Windows)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks scripts, run **once** for your user account:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then activate again:

```powershell
.\.venv\Scripts\Activate.ps1
```

---

## Install Q-RAG

From the **project root** (with the venv activated):

```powershell
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

That installs the `qrag` package in **editable** mode and dev tools like `pytest`.

**Linux / macOS** (brief):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

---

## Install and test Ollama

1. Install Ollama from the [official download page](https://ollama.com/download) if you have not already.
2. Start Ollama (often it stays running in the tray after the first launch).
3. Pull a **small** instruct model first (easier on laptops). Good defaults for local testing on Windows:

```powershell
ollama pull qwen2.5:1.5b-instruct
```

If your machine has more RAM/GPU headroom and you want better quality:

```powershell
ollama pull qwen2.5:7b-instruct
```

Quick sanity check:

```powershell
ollama run qwen2.5:1.5b-instruct
```

Type a question; you should get a reply. Exit that session when done.

---

## Configure Ollama in YAML

Edit `configs/default.yaml` and set the **`generation`** block to use Ollama. Field names match this repository’s schema:

```yaml
generation:
  backend: ollama
  ollama_base_url: http://127.0.0.1:11434
  ollama_model: qwen2.5:1.5b-instruct
  max_new_tokens: 128
```

`http://localhost:11434` works the same as `127.0.0.1`. Other keys (`hf_model`, `hf_task`, …) are ignored when `backend` is `ollama`.

**For controlled experiments:** keep the **same generator** (same `ollama_model`, same `max_new_tokens`, same `ollama_base_url`) when you compare **dense baseline**, **classical projection**, and **quantum-inspired** reranking. Only change retrieval/rerank settings between runs so comparisons stay fair.

---

## Evaluation metrics and comparison tables

This repository includes a structured evaluation and reporting layer: metrics are computed from saved runs, and comparison tables are generated as **CSV**, **JSON**, and **Markdown** (optional **LaTeX**).

### Metric groups

| Group | Metrics | Notes |
|-------|-----------|--------|
| **Retrieval** | Recall@k, MRR@k, nDCG@k, Precision@k, Hit Rate@k | Macro-averaged over queries with gold chunks. Cutoffs come from `evaluation.ks` and `retrieval.top_k`. |
| **Answer** | Exact Match (EM), token F1 | Only for queries with reference answers in metadata. |
| **Grounding / context** | Context precision@k, context recall@k | Chunk-level vs `gold_chunk_ids`. |
| **Faithfulness** | Lexical overlap (default) | Share of normalized answer tokens found in retrieved text. Optional `faithfulness_mode: llm_judge` is a hook (no judge wired by default). |
| **HotpotQA-specific** | Support precision / recall / F1 | **Paragraph-title approximation:** gold titles from `supporting_facts`; retrieved titles from chunk `document_title` (requires re-`build-corpus` after upgrading). Not sentence-level supporting-facts F1. |
| **Efficiency** | `query_embed_ms`, `dense_retrieval_ms`, `rerank_ms`, `generation_ms` | Per-query in `results.jsonl`; means in `summary.json` → `timing_summary`. |

### Where outputs are saved

| Artifact | Location |
|----------|----------|
| Retrieval-only eval | `artifacts/<artifacts_dir>/evaluation/retrieval_metrics.json` + `run_manifest.json` |
| End-to-end RAG | `artifacts/<artifacts_dir>/<experiment.output_subdir>/results.jsonl`, `summary.json`, `run_manifest.json` |
| Merged comparison tables | `artifacts/reports/<natural_questions|hotpotqa>/` (default; set `reporting.report_dir`) |

### YAML knobs (`configs/default.yaml`)

- **`evaluation`:** `ks`, toggles for precision/hit-rate/context/faithfulness/Hotpot support, export flags (`save_csv`, `save_json`, …).
- **`reporting`:** `report_dir`, `num_qualitative_examples`, qualitative/runtime inclusion flags.

### CLI: compare runs and export tables

After you have **three** experiment directories (same dataset settings, different rerank mode)—each folder should contain `summary.json` and `run_manifest.json` from `run-experiment` (or `evaluation/retrieval_metrics.json` for retrieval-only):

```powershell
python -m qrag.cli.main compare-runs `
  --runs artifacts/nq_csv/experiments/dense_only artifacts/nq_csv/experiments/projection artifacts/nq_csv/experiments/quantum `
  --config configs/nq_csv_ollama.yaml `
  --out artifacts/reports/natural_questions
```

Using config for default output directory:

```powershell
python -m qrag.cli.main build-report-tables --config configs/nq_csv_ollama.yaml --runs path1 path2 path3
```

**LaTeX:** add `--latex` to `compare-runs`, or convert a CSV later:

```powershell
python -m qrag.cli.main export-latex-tables --csv artifacts/reports/natural_questions/combined_summary.csv --tex artifacts/reports/natural_questions/combined_summary.tex
```

**Qualitative export** (optional): point to a `results.jsonl` and optional baseline for win/loss deltas:

```powershell
python -m qrag.cli.main compare-runs --runs ... --out ... `
  --qualitative-results artifacts/nq_csv/experiments/latest/results.jsonl `
  --qualitative-baseline artifacts/nq_csv/experiments/baseline/results.jsonl
```

**Fair comparison:** `compare-runs` warns when manifests disagree on embedding model, generator, `retrieval_top_k`, or dataset name. Do not merge incompatible runs without understanding the warning.

### Scripts (wrappers)

Equivalent entry points live under `scripts/` (`compare_runs.py`, `build_report_tables.py`, `export_latex_tables.py`) and call the same CLI modules.

---

## Dataset setup

### Natural Questions (JSONL)

The [official Natural Questions](https://github.com/google-research-datasets/natural-questions) release is large. For development, use a **simplified JSONL** format: one JSON object per line with at least:

- `question`
- `document_text` **or** `context`

Recommended: `id`, `document_id`, `answer` or `answers`.

Create a folder and add your file:

```powershell
mkdir data\natural_questions
```

Example minimal file `data\natural_questions\sample_nq.jsonl` (good for **smoke tests only**—use more lines for real experiments):

```json
{"id":"1","question":"What is the capital of France?","document_text":"France is a country in Europe. The capital of France is Paris.","answers":["Paris"]}
{"id":"2","question":"Who created Python?","document_text":"Python is a programming language created by Guido van Rossum.","answers":["Guido van Rossum"]}
{"id":"3","question":"What is the tallest mountain in the world?","document_text":"Mount Everest is the tallest mountain in the world.","answers":["Mount Everest"]}
```

Point your config at it (see below). See also `docs/datasets.md`.

### HotpotQA (JSON)

[HotpotQA](https://hotpotqa.github.io/) is multi-hop; useful when you want harder retrieval. Create a folder and place an official JSON file, for example:

```powershell
mkdir data\hotpotqa
```

Example path after download:

`data/hotpotqa/hotpot_dev_distractor_v1.json`

Other common files: `hotpot_train_v1.1.json`, `hotpot_dev_distractor_v1.json`.

---

## Configure a Natural Questions run

In `configs/default.yaml`:

```yaml
dataset:
  name: natural_questions
  source_path: data/natural_questions/sample_nq.jsonl
  max_samples: 100
```

Start with **100 or fewer** examples until the full pipeline works, then increase. Paths are relative to the **project root** unless you use an absolute path.

---

## Quick start (5 steps)

1. Complete **Prerequisites**, **venv**, **pip install**, and (for Ollama) **pull a model** and set **`generation`** in YAML as above.
2. **Build the corpus** (chunking + query JSONL):

   ```powershell
   python -m qrag.cli.main build-corpus --config configs/default.yaml
   ```

   Expect outputs under `artifacts/corpus/`.

3. **Embeddings** then **FAISS index**:

   ```powershell
   python -m qrag.cli.main build-embeddings --config configs/default.yaml
   python -m qrag.cli.main build-index --config configs/default.yaml
   ```

4. **Evaluate retrieval** (do this before generation for clear reporting):

   ```powershell
   python -m qrag.cli.main evaluate-retrieval --config configs/default.yaml
   ```

   Metrics at each **k** in `evaluation.ks` are in **`metrics_at_k`**; results are saved under **`artifacts/<artifacts_dir>/evaluation/`**. Re-run under different rerank settings (`projection.inference`, `quantum.enabled`) for comparisons—**keep the same embedding model and FAISS index**.

5. **Full RAG experiment** (retrieve → rerank → prompt → LLM → save metrics when refs exist):

   ```powershell
   python -m qrag.cli.main run-experiment --config configs/default.yaml
   ```

   Outputs: `results.jsonl`, `summary.json`, `run_manifest.json` under **`artifacts/<artifacts_dir>/<experiment.output_subdir>/`**.

---

## Full command reference (copy-paste)

Run from the **project root**. Use `--config` to point at another YAML file if needed.

| Command | Purpose |
|---------|---------|
| `python -m qrag.cli.main build-corpus --config configs/default.yaml` | Load dataset, chunk, write `artifacts/corpus/` |
| `python -m qrag.cli.main build-embeddings --config configs/default.yaml` | Encode chunks |
| `python -m qrag.cli.main build-index --config configs/default.yaml` | Build FAISS index |
| `python -m qrag.cli.main evaluate-retrieval --config configs/default.yaml` | Retrieval metrics; writes `evaluation/retrieval_metrics.json` |
| `python -m qrag.cli.main train-projection --config configs/default.yaml` | Train classical projection head |
| `python -m qrag.cli.main run-experiment --config configs/default.yaml` | End-to-end RAG + per-query/summary metrics + manifest |
| `python -m qrag.cli.main compare-runs --runs <dirs...> [--out DIR] [--config CFG]` | Merge runs into CSV/JSON/Md (optional `--latex`, qualitative flags) |
| `python -m qrag.cli.main build-report-tables --config CFG --runs <dirs...>` | Same as compare-runs with config-driven default output path |
| `python -m qrag.cli.main export-latex-tables --csv X.csv --tex Y.tex` | Convert a table CSV to a minimal `.tex` tabular |
| `pytest tests/ -q` | Unit tests |

---

## Switch to HotpotQA

Edit `configs/default.yaml`:

```yaml
dataset:
  name: hotpotqa
  source_path: data/hotpotqa/hotpot_dev_distractor_v1.json
  max_samples: 200
```

Then repeat **in order**:

```powershell
python -m qrag.cli.main build-corpus --config configs/default.yaml
python -m qrag.cli.main build-embeddings --config configs/default.yaml
python -m qrag.cli.main build-index --config configs/default.yaml
python -m qrag.cli.main evaluate-retrieval --config configs/default.yaml
python -m qrag.cli.main run-experiment --config configs/default.yaml
```

HotpotQA is **multi-hop**, so improvements from better reranking may show up more clearly than on tiny single-passage smoke tests.

---

## Train classical projection (optional)

```powershell
python -m qrag.cli.main train-projection --config configs/default.yaml
```

Enable at inference:

```yaml
projection:
  inference:
    enabled: true
    checkpoint_path: artifacts/projection/best.pt
```

**Quantum-inspired reranking:**

```yaml
quantum:
  enabled: true
```

If both `quantum.enabled` and `projection.inference.enabled` are true, **quantum reranking is used** (a warning is printed). Keep **candidate pool**, **embedding model**, and **generator** fixed when comparing methods.

---

## Suggested experiment order

Do not jump straight to huge runs:

1. **Smoke test** — tiny NQ JSONL, verify corpus → embeddings → index → retrieval → generation.
2. **Medium NQ subset** — increase `max_samples` gradually.
3. **HotpotQA dev distractor** — multi-hop stress test.
4. **Full comparison tables** — use **separate** `experiment.output_subdir` (or separate `artifacts_dir`) per system, then **`compare-runs`** to emit merged tables under **`artifacts/reports/...`**. Compare dense vs classical projection vs quantum on **both** datasets where relevant.

Report **retrieval metrics** (including Precision@k, Hit Rate@k), **answer metrics** (EM, F1), **grounding** (context precision/recall, faithfulness), and **Hotpot support** (title-level approximation) **as appropriate**—see the metric table in **Evaluation metrics and comparison tables**.

---

## Practical settings (Windows / local hardware)

- **Generator:** experiment YAMLs use `qwen2.5:1.5b-instruct` for speed; try `qwen2.5:3b-instruct` or larger when you need quality over throughput.
- **Embedding:** keep a small/medium sentence model unless you have a strong GPU.
- **Data:** keep `max_samples` modest at first (e.g. 100), then scale up.
- **Generation:** `max_new_tokens: 128` or `256` for debugging; increase if answers truncate.
- **Retrieval:** use a smaller `retrieval.top_k` or `experiment.max_queries` while debugging to save time.

Ollama on Windows is official, but **large** models need **RAM/VRAM**—start small, then scale.

---

## Output files

Under **`artifacts/<artifacts_dir>/<experiment.output_subdir>/`** (e.g. `experiments/latest`):

- **`results.jsonl`** — one JSON object per query: retrieval ids, **scores**, document ids, prompt, generated answer, gold references, EM, F1, faithfulness, context metrics at each **k**, **timings** (ms), optional Hotpot support fields.
- **`summary.json`** — macro metrics, **`retrieval_metrics_macro`**, per-**k** context means, **`timing_summary`**, query counts with/without references.
- **`run_manifest.json`** — frozen settings for fair comparison across runs.

Retrieval-only eval: **`artifacts/<artifacts_dir>/evaluation/retrieval_metrics.json`**.

Comparison tables (after **`compare-runs`**): **`artifacts/reports/<dataset_slug>/`** with `retrieval_comparison`, `generation_comparison`, `combined_summary`, `runtime_table`, etc. (see that section for the full list).

---

## Troubleshooting

| Problem | What to try |
|--------|-------------|
| `Config not found` | Run commands from the project root, or pass a full path to `--config`. |
| PowerShell won’t run `Activate.ps1` | `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser`, then activate again. |
| `Embeddings missing or not aligned` | Run `build-embeddings` after `build-corpus`; rebuild index if you change chunks. |
| Ollama errors | Confirm `ollama --version` works; pull the model name in `generation.ollama_model`; match `ollama_base_url` to your server (default port 11434). |
| Hugging Face slow / rate limits | Set `HF_TOKEN`; or use smaller models. |
| CUDA OOM (HF generator) | Smaller `hf_model`, CPU (`hf_device: -1`), or use Ollama instead. |
| Quantum + projection | Random MLP if no checkpoint—train `train-projection` or set `checkpoint_path`. |

---

## Development

```powershell
pytest tests/ -q
```

---

## License

Follow the licenses of upstream models and datasets you use (Hugging Face, Ollama, Natural Questions, HotpotQA, 2WikiMultiHopQA).
