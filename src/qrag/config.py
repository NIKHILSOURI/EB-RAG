"""YAML configuration loading for Q-RAG."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml


@dataclass
class PathsConfig:
    """Filesystem locations."""

    data_dir: str = "data"
    artifacts_dir: str = "artifacts"


@dataclass
class DatasetConfig:
    """Dataset selection and limiting."""

    name: str = "natural_questions"
    source_path: str = "data/natural_questions/sample_nq.jsonl"
    max_samples: int | None = 100


@dataclass
class ChunkingConfig:
    """Document chunking parameters."""

    chunk_size: int = 512
    overlap: int = 50
    tokenizer_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class EmbeddingConfig:
    """Dense embedding model settings."""

    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = 16
    #: Token cap passed to SentenceTransformer tokenization. ``None`` = use the
    #: backbone's ``max_position_embeddings`` (avoids ST shipping e.g. 256 for MiniLM while chunks use 512).
    max_seq_length: int | None = None


@dataclass
class IndexConfig:
    """FAISS index defaults."""

    top_n: int = 10


@dataclass
class RetrievalConfig:
    """Retrieval evaluation settings."""

    top_k: int = 10
    candidate_pool: int = 50
    rerank_pool: int = 20
    mode: str = "dense"
    hybrid_alpha: float = 0.5


@dataclass
class DiversityConfig:
    """Diversity-aware final context selection after reranking."""

    enabled: bool = False
    method: str = "mmr"          # "mmr" (greedy MMR) or "quantum" (Gram-Schmidt in ψ-space)
    lambda_penalty: float = 0.15
    max_per_document: int = 1


@dataclass
class FusionConfig:
    """Hybrid score fusion over dense/classical/quantum scores."""

    enabled: bool = True
    normalization: str = "minmax"
    dense_weight: float = 0.7
    classical_weight: float = 0.0
    quantum_weight: float = 0.3


@dataclass
class EvaluationConfig:
    """Metric computation and per-run export flags."""

    max_queries: int | None = None
    ks: list[int] | None = None
    compute_precision_at_k: bool = True
    compute_hit_rate: bool = True
    compute_context_metrics: bool = True
    compute_faithfulness: bool = True
    faithfulness_mode: str = "lexical"
    compute_hotpot_support: bool = True
    save_per_query: bool = True
    save_csv: bool = True
    save_json: bool = True
    save_markdown: bool = True
    save_latex: bool = False
    stress_enabled: bool = False
    stress_noise_fraction: float = 0.0
    stress_noise_candidates: int = 0


@dataclass
class ReportingConfig:
    """Paper-style report aggregation (tables under ``report_dir``)."""

    report_dir: str = "artifacts/reports"
    run_name: str | None = None
    include_runtime_metrics: bool = True
    include_qualitative_examples: bool = True
    num_qualitative_examples: int = 20


@dataclass
class ProjectionTrainConfig:
    """Hyperparameters for projection-head training."""

    loss: str = "infonce"
    margin: float = 0.2
    temperature: float = 0.07
    epochs: int = 5
    lr: float = 1e-3
    batch_size: int = 8
    num_negatives: int = 7
    candidate_pool: int = 50
    hard_negatives: int = 4
    random_negatives: int = 3
    answer_aware_positives: bool = True
    save_mined_examples: bool = True
    validation_split: float = 0.1
    early_stopping_patience: int = 2
    weight_decay: float = 0.01
    checkpoint_subdir: str = "projection"


@dataclass
class ProjectionInferenceConfig:
    """Rerank FAISS shortlists with a trained projection."""

    enabled: bool = False
    checkpoint_path: str = "artifacts/projection/best.pt"
    rerank_pool: int = 50


@dataclass
class ProjectionConfig:
    """Learned projection applied only after dense retrieval."""

    head_type: str = "mlp"
    hidden_dim: int = 256
    output_dim: int | None = None
    dropout: float = 0.1
    train: ProjectionTrainConfig = field(default_factory=ProjectionTrainConfig)
    inference: ProjectionInferenceConfig = field(default_factory=ProjectionInferenceConfig)


@dataclass
class QuantumConfig:
    """Quantum-inspired second-stage reranking (dense top-N only).

    New DM-RAG fields:

    * ``num_query_samples`` — K Monte Carlo dropout passes for mixed-state query
      (density matrix representation).  ``1`` = pure state (no MC dropout).
    * ``use_entangled_bridge`` — enable entangled bridge state scoring for
      multi-hop queries (HotpotQA).  ``False`` for single-hop (NQ).
    * ``entangle_alpha`` — weight of the bridge document ψ in the entangled state
      ``ψ_ent = normalize(ψ_q + α · ψ_bridge)``.
    * ``entangle_blend`` — blend ratio β: ``final = (1-β)·base + β·entangled``.
    """

    enabled: bool = False
    epsilon: float = 1e-8
    ablation: str | None = None
    use_projection: bool = True
    similarity: str = "quantum"
    score_variant: str = "overlap_blend"
    overlap_blend_alpha: float = 0.3
    hidden_dim: int = 256
    output_dim: int | None = None
    dropout: float = 0.1
    checkpoint_path: str | None = None
    rerank_pool: int | None = None
    # Density matrix: mixed-state query representation
    num_query_samples: int = 1
    # Entangled bridge state for multi-hop reasoning
    use_entangled_bridge: bool = False
    entangle_alpha: float = 0.4
    entangle_blend: float = 0.35
    # Number of top documents averaged into the bridge state (1 = original single-doc bridge)
    num_bridge_docs: int = 1
    fusion: FusionConfig = field(default_factory=FusionConfig)
    diversity: DiversityConfig = field(default_factory=DiversityConfig)


@dataclass
class GenerationConfig:
    """LLM backend for end-to-end RAG (models set in YAML, not hardcoded in code)."""

    backend: str = "huggingface"
    hf_model: str = "google/flan-t5-small"
    hf_task: str = "text2text-generation"
    max_new_tokens: int = 128
    hf_device: int | str | None = None
    ollama_model: str = "llama3"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_timeout_s: float = 300.0
    ollama_retries: int = 2
    ollama_retry_backoff_s: float = 2.0
    system_instruction: str | None = None
    answer_instruction: str | None = None


@dataclass
class ExperimentConfig:
    """Full RAG experiment outputs under ``artifacts/<output_subdir>``."""

    output_subdir: str = "experiments/latest"
    max_queries: int | None = None
    parallel_workers: int = 1


@dataclass
class QRAGConfig:
    """Top-level application config."""

    seed: int = 42
    paths: PathsConfig = field(default_factory=PathsConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    index: IndexConfig = field(default_factory=IndexConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    projection: ProjectionConfig = field(default_factory=ProjectionConfig)
    quantum: QuantumConfig = field(default_factory=QuantumConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    reporting: ReportingConfig = field(default_factory=ReportingConfig)


def _as_paths_config(d: dict[str, Any]) -> PathsConfig:
    return PathsConfig(
        data_dir=d.get("data_dir", PathsConfig.data_dir),
        artifacts_dir=d.get("artifacts_dir", PathsConfig.artifacts_dir),
    )


def _as_dataset_config(d: dict[str, Any]) -> DatasetConfig:
    return DatasetConfig(
        name=d.get("name", DatasetConfig.name),
        source_path=d.get("source_path", DatasetConfig.source_path),
        max_samples=d.get("max_samples", DatasetConfig.max_samples),
    )


def _as_chunking_config(d: dict[str, Any]) -> ChunkingConfig:
    return ChunkingConfig(
        chunk_size=d.get("chunk_size", ChunkingConfig.chunk_size),
        overlap=d.get("overlap", ChunkingConfig.overlap),
        tokenizer_model_name=d.get(
            "tokenizer_model_name", ChunkingConfig.tokenizer_model_name
        ),
    )


def _as_embedding_config(d: dict[str, Any]) -> EmbeddingConfig:
    raw_msl = d.get("max_seq_length", EmbeddingConfig.max_seq_length)
    max_seq_length = None if raw_msl is None else int(raw_msl)
    return EmbeddingConfig(
        model_name=d.get("model_name", EmbeddingConfig.model_name),
        batch_size=d.get("batch_size", EmbeddingConfig.batch_size),
        max_seq_length=max_seq_length,
    )


def _as_index_config(d: dict[str, Any]) -> IndexConfig:
    return IndexConfig(top_n=d.get("top_n", IndexConfig.top_n))


def _as_retrieval_config(d: dict[str, Any]) -> RetrievalConfig:
    return RetrievalConfig(
        top_k=d.get("top_k", RetrievalConfig.top_k),
        candidate_pool=int(d.get("candidate_pool", RetrievalConfig.candidate_pool)),
        rerank_pool=int(d.get("rerank_pool", RetrievalConfig.rerank_pool)),
        mode=str(d.get("mode", RetrievalConfig.mode)),
        hybrid_alpha=float(d.get("hybrid_alpha", RetrievalConfig.hybrid_alpha)),
    )


def _as_evaluation_config(d: dict[str, Any]) -> EvaluationConfig:
    ks = d.get("ks", EvaluationConfig.ks)
    ks_list: list[int] | None = None
    if ks is not None:
        ks_list = [int(x) for x in ks]
    return EvaluationConfig(
        max_queries=d.get("max_queries", EvaluationConfig.max_queries),
        ks=ks_list,
        compute_precision_at_k=bool(
            d.get("compute_precision_at_k", EvaluationConfig.compute_precision_at_k)
        ),
        compute_hit_rate=bool(d.get("compute_hit_rate", EvaluationConfig.compute_hit_rate)),
        compute_context_metrics=bool(
            d.get("compute_context_metrics", EvaluationConfig.compute_context_metrics)
        ),
        compute_faithfulness=bool(
            d.get("compute_faithfulness", EvaluationConfig.compute_faithfulness)
        ),
        faithfulness_mode=str(d.get("faithfulness_mode", EvaluationConfig.faithfulness_mode)),
        compute_hotpot_support=bool(
            d.get("compute_hotpot_support", EvaluationConfig.compute_hotpot_support)
        ),
        save_per_query=bool(d.get("save_per_query", EvaluationConfig.save_per_query)),
        save_csv=bool(d.get("save_csv", EvaluationConfig.save_csv)),
        save_json=bool(d.get("save_json", EvaluationConfig.save_json)),
        save_markdown=bool(d.get("save_markdown", EvaluationConfig.save_markdown)),
        save_latex=bool(d.get("save_latex", EvaluationConfig.save_latex)),
        stress_enabled=bool(d.get("stress_enabled", EvaluationConfig.stress_enabled)),
        stress_noise_fraction=float(
            d.get("stress_noise_fraction", EvaluationConfig.stress_noise_fraction)
        ),
        stress_noise_candidates=int(
            d.get("stress_noise_candidates", EvaluationConfig.stress_noise_candidates)
        ),
    )


def _as_reporting_config(d: dict[str, Any]) -> ReportingConfig:
    rn = d.get("run_name", ReportingConfig.run_name)
    return ReportingConfig(
        report_dir=str(d.get("report_dir", ReportingConfig.report_dir)),
        run_name=None if rn is None else str(rn),
        include_runtime_metrics=bool(
            d.get("include_runtime_metrics", ReportingConfig.include_runtime_metrics)
        ),
        include_qualitative_examples=bool(
            d.get("include_qualitative_examples", ReportingConfig.include_qualitative_examples)
        ),
        num_qualitative_examples=int(
            d.get("num_qualitative_examples", ReportingConfig.num_qualitative_examples)
        ),
    )


def _as_projection_train_config(d: dict[str, Any]) -> ProjectionTrainConfig:
    return ProjectionTrainConfig(
        loss=d.get("loss", ProjectionTrainConfig.loss),
        margin=float(d.get("margin", ProjectionTrainConfig.margin)),
        temperature=float(d.get("temperature", ProjectionTrainConfig.temperature)),
        epochs=int(d.get("epochs", ProjectionTrainConfig.epochs)),
        lr=float(d.get("lr", ProjectionTrainConfig.lr)),
        batch_size=int(d.get("batch_size", ProjectionTrainConfig.batch_size)),
        num_negatives=int(d.get("num_negatives", ProjectionTrainConfig.num_negatives)),
        candidate_pool=int(d.get("candidate_pool", ProjectionTrainConfig.candidate_pool)),
        hard_negatives=int(d.get("hard_negatives", ProjectionTrainConfig.hard_negatives)),
        random_negatives=int(d.get("random_negatives", ProjectionTrainConfig.random_negatives)),
        answer_aware_positives=bool(
            d.get("answer_aware_positives", ProjectionTrainConfig.answer_aware_positives)
        ),
        save_mined_examples=bool(
            d.get("save_mined_examples", ProjectionTrainConfig.save_mined_examples)
        ),
        validation_split=float(d.get("validation_split", ProjectionTrainConfig.validation_split)),
        early_stopping_patience=int(
            d.get("early_stopping_patience", ProjectionTrainConfig.early_stopping_patience)
        ),
        weight_decay=float(d.get("weight_decay", ProjectionTrainConfig.weight_decay)),
        checkpoint_subdir=d.get(
            "checkpoint_subdir", ProjectionTrainConfig.checkpoint_subdir
        ),
    )


def _as_projection_inference_config(d: dict[str, Any]) -> ProjectionInferenceConfig:
    return ProjectionInferenceConfig(
        enabled=bool(d.get("enabled", ProjectionInferenceConfig.enabled)),
        checkpoint_path=d.get(
            "checkpoint_path", ProjectionInferenceConfig.checkpoint_path
        ),
        rerank_pool=int(d.get("rerank_pool", ProjectionInferenceConfig.rerank_pool)),
    )


def _as_projection_config(d: dict[str, Any]) -> ProjectionConfig:
    out = d.get("output_dim", ProjectionConfig.output_dim)
    out_int: int | None = None if out is None else int(out)
    return ProjectionConfig(
        head_type=d.get("head_type", ProjectionConfig.head_type),
        hidden_dim=int(d.get("hidden_dim", ProjectionConfig.hidden_dim)),
        output_dim=out_int,
        dropout=float(d.get("dropout", ProjectionConfig.dropout)),
        train=_as_projection_train_config(d.get("train") or {}),
        inference=_as_projection_inference_config(d.get("inference") or {}),
    )


def _as_diversity_config(d: dict[str, Any]) -> DiversityConfig:
    return DiversityConfig(
        enabled=bool(d.get("enabled", DiversityConfig.enabled)),
        method=str(d.get("method", DiversityConfig.method)),
        lambda_penalty=float(d.get("lambda_penalty", DiversityConfig.lambda_penalty)),
        max_per_document=int(d.get("max_per_document", DiversityConfig.max_per_document)),
    )


def _as_fusion_config(d: dict[str, Any]) -> FusionConfig:
    return FusionConfig(
        enabled=bool(d.get("enabled", FusionConfig.enabled)),
        normalization=str(d.get("normalization", FusionConfig.normalization)),
        dense_weight=float(d.get("dense_weight", FusionConfig.dense_weight)),
        classical_weight=float(d.get("classical_weight", FusionConfig.classical_weight)),
        quantum_weight=float(d.get("quantum_weight", FusionConfig.quantum_weight)),
    )


def _as_quantum_config(d: dict[str, Any]) -> QuantumConfig:
    out = d.get("output_dim", QuantumConfig.output_dim)
    out_int: int | None = None if out is None else int(out)
    ck = d.get("checkpoint_path", QuantumConfig.checkpoint_path)
    rp = d.get("rerank_pool", QuantumConfig.rerank_pool)
    ab = d.get("ablation", QuantumConfig.ablation)
    return QuantumConfig(
        enabled=bool(d.get("enabled", QuantumConfig.enabled)),
        epsilon=float(d.get("epsilon", QuantumConfig.epsilon)),
        ablation=None if ab is None else str(ab),
        use_projection=bool(d.get("use_projection", QuantumConfig.use_projection)),
        similarity=str(d.get("similarity", QuantumConfig.similarity)),
        score_variant=str(d.get("score_variant", QuantumConfig.score_variant)),
        overlap_blend_alpha=float(
            d.get("overlap_blend_alpha", QuantumConfig.overlap_blend_alpha)
        ),
        hidden_dim=int(d.get("hidden_dim", QuantumConfig.hidden_dim)),
        output_dim=out_int,
        dropout=float(d.get("dropout", QuantumConfig.dropout)),
        checkpoint_path=None if ck is None else str(ck),
        rerank_pool=None if rp is None else int(rp),
        num_query_samples=int(d.get("num_query_samples", QuantumConfig.num_query_samples)),
        use_entangled_bridge=bool(
            d.get("use_entangled_bridge", QuantumConfig.use_entangled_bridge)
        ),
        entangle_alpha=float(d.get("entangle_alpha", QuantumConfig.entangle_alpha)),
        entangle_blend=float(d.get("entangle_blend", QuantumConfig.entangle_blend)),
        num_bridge_docs=int(d.get("num_bridge_docs", QuantumConfig.num_bridge_docs)),
        fusion=_as_fusion_config(d.get("fusion") or {}),
        diversity=_as_diversity_config(d.get("diversity") or {}),
    )


def _as_generation_config(d: dict[str, Any]) -> GenerationConfig:
    dev = d.get("hf_device", GenerationConfig.hf_device)
    if isinstance(dev, str) and dev.lower() in {"null", "none", ""}:
        dev = None
    return GenerationConfig(
        backend=str(d.get("backend", GenerationConfig.backend)),
        hf_model=str(d.get("hf_model", GenerationConfig.hf_model)),
        hf_task=str(d.get("hf_task", GenerationConfig.hf_task)),
        max_new_tokens=int(d.get("max_new_tokens", GenerationConfig.max_new_tokens)),
        hf_device=dev,
        ollama_model=str(d.get("ollama_model", GenerationConfig.ollama_model)),
        ollama_base_url=str(d.get("ollama_base_url", GenerationConfig.ollama_base_url)),
        ollama_timeout_s=float(
            d.get("ollama_timeout_s", GenerationConfig.ollama_timeout_s)
        ),
        ollama_retries=int(d.get("ollama_retries", GenerationConfig.ollama_retries)),
        ollama_retry_backoff_s=float(
            d.get("ollama_retry_backoff_s", GenerationConfig.ollama_retry_backoff_s)
        ),
        system_instruction=d.get("system_instruction", GenerationConfig.system_instruction),
        answer_instruction=d.get("answer_instruction", GenerationConfig.answer_instruction),
    )


def _as_experiment_config(d: dict[str, Any]) -> ExperimentConfig:
    mq = d.get("max_queries", ExperimentConfig.max_queries)
    pw = d.get("parallel_workers", ExperimentConfig.parallel_workers)
    return ExperimentConfig(
        output_subdir=str(d.get("output_subdir", ExperimentConfig.output_subdir)),
        max_queries=None if mq is None else int(mq),
        parallel_workers=max(1, int(pw)),
    )


def _finalize_quantum_config(q: QuantumConfig) -> QuantumConfig:
    """Apply ``quantum.ablation`` preset over explicit flags if set."""

    if not q.ablation:
        return q
    key = str(q.ablation).lower().strip()
    if key in {"full", "none", "default"}:
        return replace(q, ablation=None)
    if key == "no_projection":
        return replace(q, use_projection=False, similarity="quantum", ablation=None)
    if key == "projection_cosine":
        return replace(q, use_projection=True, similarity="cosine", ablation=None)
    if key == "projection_quantum":
        return replace(q, use_projection=True, similarity="quantum", ablation=None)
    raise ValueError(
        "quantum.ablation must be one of: full, no_projection, projection_cosine, "
        f"projection_quantum; got {q.ablation!r}"
    )


def load_config(path: str | Path) -> QRAGConfig:
    """Load ``QRAGConfig`` from a YAML file.

    Args:
        path: Path to the YAML config.

    Returns:
        Parsed configuration.
    """

    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("Config root must be a mapping")

    paths = _as_paths_config(raw.get("paths") or {})
    dataset = _as_dataset_config(raw.get("dataset") or {})
    chunking = _as_chunking_config(raw.get("chunking") or {})
    embedding = _as_embedding_config(raw.get("embedding") or {})
    index = _as_index_config(raw.get("index") or {})
    retrieval = _as_retrieval_config(raw.get("retrieval") or {})
    evaluation = _as_evaluation_config(raw.get("evaluation") or {})
    projection = _as_projection_config(raw.get("projection") or {})
    quantum = _finalize_quantum_config(_as_quantum_config(raw.get("quantum") or {}))
    generation = _as_generation_config(raw.get("generation") or {})
    experiment = _as_experiment_config(raw.get("experiment") or {})
    reporting = _as_reporting_config(raw.get("reporting") or {})
    seed = int(raw.get("seed", QRAGConfig.seed))

    return QRAGConfig(
        seed=seed,
        paths=paths,
        dataset=dataset,
        chunking=chunking,
        embedding=embedding,
        index=index,
        retrieval=retrieval,
        evaluation=evaluation,
        projection=projection,
        quantum=quantum,
        generation=generation,
        experiment=experiment,
        reporting=reporting,
    )


def find_project_root(start: Path) -> Path:
    """Walk upward from ``start`` (file or directory) until ``pyproject.toml`` is found.

    Use this so configs work from any depth (e.g. ``configs/experiments/foo.yaml``).
    """

    p = start.resolve()
    if p.is_file():
        p = p.parent
    while True:
        if (p / "pyproject.toml").is_file():
            return p
        parent = p.parent
        if parent == p:
            raise ValueError(
                f"Could not find project root (pyproject.toml) above {start!r}"
            )
        p = parent


def resolve_path(project_root: str | Path, maybe_relative: str | Path) -> Path:
    """Resolve ``maybe_relative`` against the project root if not absolute.

    Args:
        project_root: Repository root (directory containing ``configs/``, ``data/``, etc.).
        maybe_relative: Path from project root or absolute path.

    Returns:
        Absolute ``Path``.
    """

    p = Path(maybe_relative)
    if p.is_absolute():
        return p
    return (Path(project_root).resolve() / p).resolve()
