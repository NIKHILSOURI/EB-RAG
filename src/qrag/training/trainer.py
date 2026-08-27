"""Train projection heads with Adam; save checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Literal

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from qrag.models.classical_projection import projection_checkpoint_meta, save_projection_checkpoint
from qrag.training.dataset import ProjectionTensorDataset
from qrag.training.losses import born_rule_infonce_loss, contrastive_infonce_loss, triplet_margin_cosine_loss

LossKind = Literal["triplet", "infonce", "born_rule"]


def _collate_batch(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    q = torch.stack([b["query"] for b in batch], dim=0)
    p = torch.stack([b["positive"] for b in batch], dim=0)
    n = torch.stack([b["negatives"] for b in batch], dim=0)
    return {"query": q, "positive": p, "negatives": n}


class ProjectionTrainer:
    """Fit a shared projection on top of frozen embeddings."""

    def __init__(
        self,
        head: nn.Module,
        *,
        device: torch.device | None = None,
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        loss: LossKind = "infonce",
        margin: float = 0.2,
        temperature: float = 0.07,
        embedding_model_name: str = "",
        head_type: str = "mlp",
        head_meta: dict[str, int | float | str],
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.head = head.to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.head.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )
        self.loss_kind: LossKind = loss
        self.margin = margin
        self.temperature = temperature
        self.embedding_model_name = embedding_model_name
        self.head_type = head_type
        self.head_meta = head_meta

    def _loss_fn(
        self,
        q: torch.Tensor,
        p: torch.Tensor,
        n: torch.Tensor,
    ) -> torch.Tensor:
        zq = self.head(q)
        zp = self.head(p)
        zn = self.head(n.reshape(-1, n.shape[-1])).reshape(n.shape[0], n.shape[1], -1)

        if self.loss_kind == "triplet":
            return triplet_margin_cosine_loss(zq, zp, zn, margin=self.margin)
        if self.loss_kind == "infonce":
            return contrastive_infonce_loss(zq, zp, zn, temperature=self.temperature)
        if self.loss_kind == "born_rule":
            return born_rule_infonce_loss(zq, zp, zn, temperature=self.temperature)
        raise ValueError(f"Unknown loss: {self.loss_kind}")

    def fit(
        self,
        rows: list,
        *,
        batch_size: int,
        epochs: int,
        checkpoint_dir: str | Path,
        seed: int = 42,
        num_workers: int = 0,
        show_progress: bool = True,
        on_epoch_end: Callable[[int, float], None] | None = None,
        validation_split: float = 0.1,
        early_stopping_patience: int = 2,
    ) -> None:
        """Train for ``epochs`` and write ``best.pt`` / ``last.pt`` under ``checkpoint_dir``."""

        torch.manual_seed(seed)
        np.random.default_rng(seed)

        ds = ProjectionTensorDataset(rows)
        n_total = len(ds)
        n_val = int(max(0, min(n_total - 1, round(n_total * float(validation_split)))))
        n_train = max(1, n_total - n_val)
        train_ds, val_ds = torch.utils.data.random_split(
            ds,
            [n_train, n_val],
            generator=torch.Generator().manual_seed(seed),
        )
        loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=_collate_batch,
            num_workers=num_workers,
            pin_memory=self.device.type == "cuda",
        )
        val_loader = (
            DataLoader(
                val_ds,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=_collate_batch,
                num_workers=num_workers,
                pin_memory=self.device.type == "cuda",
            )
            if n_val > 0
            else None
        )

        ckpt_dir = Path(checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        meta = projection_checkpoint_meta(
            self.head_type,
            input_dim=int(self.head_meta["input_dim"]),
            hidden_dim=int(self.head_meta.get("hidden_dim", self.head_meta["input_dim"])),
            output_dim=int(self.head_meta["output_dim"]),
            dropout=float(self.head_meta.get("dropout", 0.0)),
            embedding_model_name=self.embedding_model_name,
        )

        best = float("inf")
        bad_epochs = 0
        for epoch in range(1, epochs + 1):
            iterator = loader
            if show_progress:
                iterator = tqdm(loader, desc=f"Epoch {epoch}/{epochs}", leave=False)  # type: ignore[assignment]

            self.head.train()
            total = 0.0
            n_steps = 0
            for batch in iterator:
                q = batch["query"].to(self.device)
                p = batch["positive"].to(self.device)
                n = batch["negatives"].to(self.device)

                self.optimizer.zero_grad(set_to_none=True)
                loss = self._loss_fn(q, p, n)
                loss.backward()
                self.optimizer.step()

                total += float(loss.detach().cpu())
                n_steps += 1

            mean_train_loss = total / max(1, n_steps)
            mean_val_loss = mean_train_loss
            if val_loader is not None:
                self.head.eval()
                vtot = 0.0
                vsteps = 0
                with torch.inference_mode():
                    for batch in val_loader:
                        q = batch["query"].to(self.device)
                        p = batch["positive"].to(self.device)
                        n = batch["negatives"].to(self.device)
                        vtot += float(self._loss_fn(q, p, n).detach().cpu())
                        vsteps += 1
                mean_val_loss = vtot / max(1, vsteps)
            if on_epoch_end is not None:
                on_epoch_end(epoch, mean_val_loss)

            last_path = ckpt_dir / "last.pt"
            save_projection_checkpoint(
                last_path,
                self.head,
                meta,
                extra={"epoch": epoch, "train_loss": mean_train_loss, "val_loss": mean_val_loss},
            )
            if mean_val_loss < best:
                best = mean_val_loss
                bad_epochs = 0
                save_projection_checkpoint(
                    ckpt_dir / "best.pt",
                    self.head,
                    meta,
                    extra={"epoch": epoch, "train_loss": mean_train_loss, "val_loss": mean_val_loss},
                )
            else:
                bad_epochs += 1
                if bad_epochs >= int(max(1, early_stopping_patience)):
                    break
