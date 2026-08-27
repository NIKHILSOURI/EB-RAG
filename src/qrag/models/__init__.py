"""Retrieval models."""

from qrag.models.classical_projection import (
    ProjectionReranker,
    build_reranker_from_checkpoint,
    load_projection_head_from_checkpoint,
    save_projection_checkpoint,
)
from qrag.models.dense_retriever import DenseRetriever, RetrievalHit
from qrag.models.pipeline import CandidateReranker, DenseRerankPipeline
from qrag.models.projection_heads import (
    LinearProjection,
    MLPProjection,
    build_projection_head,
)
from qrag.models.quantum_rag import (
    QuantumReranker,
    QuantumSimilarityMode,
    build_quantum_reranker_from_config,
    normalize_quantum_state,
    quantum_similarity_scores,
)

__all__ = [
    "DenseRetriever",
    "RetrievalHit",
    "LinearProjection",
    "MLPProjection",
    "build_projection_head",
    "ProjectionReranker",
    "save_projection_checkpoint",
    "load_projection_head_from_checkpoint",
    "build_reranker_from_checkpoint",
    "DenseRerankPipeline",
    "CandidateReranker",
    "QuantumReranker",
    "QuantumSimilarityMode",
    "normalize_quantum_state",
    "quantum_similarity_scores",
    "build_quantum_reranker_from_config",
]
