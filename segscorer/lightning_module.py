"""LightningModule wrapping the SegmentationScorer + triplet loss.

Mirrors mia-muvit's ``WrappedModel`` conventions (AdamW betas (0.9, 0.95), LinearLR
warmup -> CosineAnnealingLR) but optimises only the trainable heads -- the volume encoder
is frozen.
"""

import lightning.pytorch as pl
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from .scorer import SegmentationScorer
from .losses import TripletScorerLoss

# metrics pulled from the loss history and logged each step
_LOG_METRICS = [
    "triplet_loss", "precision_reg", "score_reg", "triplet_acc",
    "score_gap", "score_good", "score_worse", "mean_precision",
]


class SegScorer(pl.LightningModule):
    def __init__(
        self,
        model_cfg: dict | None = None,
        loss_cfg: dict | None = None,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.05,
        warmup_epochs: int = 5,
        max_epochs: int = 100,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model = SegmentationScorer(**(model_cfg or {}))
        self.criterion = TripletScorerLoss(**(loss_cfg or {}))
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs

    def _step(self, batch, prefix: str):
        scores, precision, labels = self.model.score_triplet(batch)
        loss = self.criterion(scores, precision, labels)
        if torch.isnan(loss):
            raise ValueError(f"NaN loss at step {self.global_step}")

        bs = scores.shape[0]
        self.log(f"{prefix}loss", loss, on_step=(prefix == "train/"), on_epoch=True,
                 prog_bar=True, sync_dist=True, batch_size=bs)
        hist = self.criterion.loss_history
        for k in _LOG_METRICS:
            if hist.get(k):
                self.log(f"{prefix}{k}", hist[k][-1], on_step=False, on_epoch=True,
                         prog_bar=(k in ("triplet_acc", "score_gap")),
                         sync_dist=True, batch_size=bs)
        self.criterion.reset_history()
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train/")

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val/")

    def configure_optimizers(self):
        params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            params, betas=(0.9, 0.95), lr=self.learning_rate,
            weight_decay=self.weight_decay)
        warmup_epochs = min(self.warmup_epochs, max(self.max_epochs - 1, 1))
        warmup = LinearLR(optimizer, start_factor=1e-2, end_factor=1.0,
                          total_iters=warmup_epochs)
        cosine = CosineAnnealingLR(optimizer, T_max=max(self.max_epochs - warmup_epochs, 1))
        scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine],
                                 milestones=[warmup_epochs])
        return [optimizer], [{"scheduler": scheduler}]
