"""LightningModule wrapping the SegmentationScorer + triplet loss.

Mirrors mia-muvit's ``WrappedModel`` conventions (AdamW betas (0.9, 0.95), LinearLR
warmup -> CosineAnnealingLR) but optimises only the trainable heads -- the volume encoder
is frozen.
"""

import lightning.pytorch as pl
import torch
from lightning.pytorch.utilities import grad_norm, rank_zero_warn
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from .scorer import SegmentationScorer
from .losses import TripletScorerLoss

# metrics pulled from the loss history and logged each step
_LOG_METRICS = [
    "triplet_loss", "precision_reg", "score_reg", "triplet_acc",
    "score_gap", "score_good", "score_worse", "mean_precision", "pull_frac", "same_label_gap",
]

# A single non-finite step is skipped, not fatal (see `_skip_nonfinite`). This many in a
# row means the model itself is gone, and there is no point burning the rest of the job.
_MAX_CONSECUTIVE_NONFINITE = 20


class SegScorer(pl.LightningModule):
    def __init__(
        self,
        model_cfg: dict | None = None,
        loss_cfg: dict | None = None,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.05,
        warmup_epochs: int = 5,
        max_epochs: int = 100,
        encoder_lr: float | None = None,
        unfreeze_encoder_epoch: int | None = None,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model = SegmentationScorer(**(model_cfg or {}))
        self.criterion = TripletScorerLoss(**(loss_cfg or {}))
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        # encoder fine-tuning: the model's last `train_encoder_layers` blocks join training at
        # `unfreeze_encoder_epoch` (None = never), with their own lr (default lr / 10)
        self.encoder_lr = encoder_lr if encoder_lr is not None else learning_rate * 0.1
        self.unfreeze_encoder_epoch = unfreeze_encoder_epoch
        self._nonfinite_streak = 0

    def _skip_nonfinite(self, what: str, detail: str):
        """Warn about a non-finite loss/gradient and count it; abort if they keep coming.

        ``detail`` should say enough to identify the culprit after the fact -- the crash this
        replaced only reported "NaN loss at step N", which is not enough to tell a bad score
        from a blown-up loss term.
        """
        self._nonfinite_streak += 1
        rank_zero_warn(
            f"non-finite {what} at step {self.global_step}, skipping "
            f"({self._nonfinite_streak} in a row) -- {detail}")
        if self._nonfinite_streak >= _MAX_CONSECUTIVE_NONFINITE:
            raise ValueError(
                f"{self._nonfinite_streak} consecutive non-finite steps ending at step "
                f"{self.global_step}; the model is not recoverable")

    def _step(self, batch, prefix: str):
        scores, precision, labels = self.model.score_triplet(batch)
        loss = self.criterion(scores, precision, labels)
        bs = scores.shape[0]
        hist = self.criterion.loss_history

        # epoch mean of this = the fraction of steps that were skipped
        finite = bool(torch.isfinite(loss))
        self.log(f"{prefix}nonfinite", float(not finite), on_step=False, on_epoch=True,
                 sync_dist=True, batch_size=bs)
        if not finite:
            terms = " ".join(f"{k}={hist[k][-1]:.4g}" for k in
                             ("triplet_loss", "precision_reg", "score_reg") if hist.get(k))
            self._skip_nonfinite(
                f"{prefix}loss",
                f"loss={float(loss):.4g} {terms} "
                f"scores=[{float(scores.min()):.4g}, {float(scores.max()):.4g}] "
                f"precision=[{float(precision.min()):.4g}, {float(precision.max()):.4g}]")
            # returning None skips the backward + optimizer step for this batch. Do NOT log
            # the loss: ModelCheckpoint monitors train/loss, and one NaN in the epoch
            # aggregate would poison the monitor and silently stop all checkpointing.
            self.criterion.reset_history()
            return None
        self._nonfinite_streak = 0

        self.log(f"{prefix}loss", loss, on_step=(prefix == "train/"), on_epoch=True,
                 prog_bar=True, sync_dist=True, batch_size=bs)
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

    def on_before_optimizer_step(self, optimizer):
        """Log the pre-clip grad norm, and drop the step if the gradients went non-finite.

        Lightning calls this hook before `gradient_clip_val` is applied, so the logged norm is
        the true one. Clipping cannot rescue NaN gradients (clipping NaN gives NaN), and in
        fp32 there is no GradScaler doing the implicit inf-skip that mixed precision gave us.
        """
        norm = grad_norm(self.model, norm_type=2).get("grad_2.0_norm_total")
        if norm is None:
            return
        if torch.isfinite(norm):
            self.log("train/grad_norm", norm, on_step=True, on_epoch=False, batch_size=1)
        else:
            self.zero_grad(set_to_none=True)
            self._skip_nonfinite("gradients", f"grad_norm={float(norm):.4g}")

    def on_train_epoch_start(self):
        """Unfreeze the encoder's trainable blocks once ``unfreeze_encoder_epoch`` is reached
        (also re-applies after a resume, since requires_grad is not checkpointed)."""
        ep = self.unfreeze_encoder_epoch
        if (ep is not None and self.current_epoch >= ep and self.model.train_encoder_layers > 0
                and not self.model._encoder_trainable):
            self.model.set_encoder_trainable(True)
            rank_zero_warn(f"epoch {self.current_epoch}: unfreezing the last "
                           f"{self.model.train_encoder_layers} encoder blocks (lr {self.encoder_lr:g})")

    def configure_optimizers(self):
        # heads in one group; the encoder's trainable blocks in a second, lower-lr group that is
        # present from the start (AdamW skips params whose .grad is None, so it is inert until
        # the blocks are unfrozen) -- the LR schedule then covers both groups uniformly.
        enc = self.model.encoder_trainable_params()
        enc_ids = {id(p) for p in self.model.encoder.parameters()}
        heads = [p for p in self.model.parameters() if id(p) not in enc_ids and p.requires_grad]
        groups = [{"params": heads, "lr": self.learning_rate}]
        if enc:
            groups.append({"params": enc, "lr": self.encoder_lr})
        optimizer = torch.optim.AdamW(
            groups, betas=(0.9, 0.95), lr=self.learning_rate,
            weight_decay=self.weight_decay)
        warmup_epochs = min(self.warmup_epochs, max(self.max_epochs - 1, 1))
        warmup = LinearLR(optimizer, start_factor=1e-2, end_factor=1.0,
                          total_iters=warmup_epochs)
        cosine = CosineAnnealingLR(optimizer, T_max=max(self.max_epochs - warmup_epochs, 1))
        scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine],
                                 milestones=[warmup_epochs])
        return [optimizer], [{"scheduler": scheduler}]
