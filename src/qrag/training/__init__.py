"""Projection-head training on frozen dense embeddings."""

from qrag.training.dataset import ProjectionTrainingExample, build_projection_training_dataset
from qrag.training.losses import contrastive_infonce_loss, triplet_margin_cosine_loss
from qrag.training.trainer import ProjectionTrainer

__all__ = [
    "ProjectionTrainingExample",
    "build_projection_training_dataset",
    "triplet_margin_cosine_loss",
    "contrastive_infonce_loss",
    "ProjectionTrainer",
]
