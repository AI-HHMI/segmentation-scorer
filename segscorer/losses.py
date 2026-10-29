"""Precision-weighted triplet ranking loss for the segmentation-quality scorer.

Ported verbatim (algebra unchanged) from posetail-next
``posetail/posetail/losses_scorer.py::TripletScorerLoss``, itself ported from
miss-alignment (bioRxiv 2026.04.29.721716,
``miss_alignment/models/models.py::TripletMarginRankingLoss``).

Convention: **higher score = cleaner / better mask**. Each sample contributes one
(good, worse, anchor) triplet, so the loss batch is ``N`` triplets, stacked ``[N, 3]``
with columns ordered (good, worse, anchor) and labels in ``{+1 (clean), -1 (corrupt)}``:
good is always +1, worse always -1, anchor inherits its source's label. The two
same-label entries form the "close" pair (their scores should agree -> invariance);
the odd one out is "distant" and is pushed ``margin`` past it on the correct side.
"""

from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class TripletScorerLoss(nn.Module):
    """Precision-weighted triplet margin ranking loss over score triplets.

    ``forward`` returns a single scalar ``total`` that already includes the
    precision- and score-regularisers; component metrics are accumulated in
    ``self.loss_history`` and read out via :meth:`collapse_history`.
    """

    def __init__(self, margin=0.5, precision_reg_weight=0.01, score_reg_weight=0.0,
                 reduction='mean', same_label_pull_weight=1.0, same_label_pull_selective=False):
        """``same_label_pull_weight`` scales ``|s_close0 - s_close1|``, the pull between the two
        same-label members (1.0 = the ported algebra). The pull makes the distant member compete
        against the *worse* of the two close views (hardest-positive mining); applied to every
        row it can drive a fresh scorer to a constant score. ``same_label_pull_selective``
        applies it only to rows already ranked right against both close members (Selectively
        Contrastive triplets, Xuan et al., ECCV 2020), as adopted in tailcyclenet's scorer.
        """
        super().__init__()
        if float(same_label_pull_weight) < 0:
            raise ValueError("same_label_pull_weight must be non-negative")
        self.same_label_pull_weight = float(same_label_pull_weight)
        self.same_label_pull_selective = bool(same_label_pull_selective)
        self.margin = margin
        self.precision_reg_weight = precision_reg_weight
        self.score_reg_weight = score_reg_weight
        self.reduction = reduction
        self.loss_history = defaultdict(list)

    def forward(self, scores, precisions, labels):
        """scores/precisions/labels: each ``[N, 3]`` (columns = good, worse, anchor).

        ``precisions`` are per-sample confidences in (0, 1) (sigmoid of the scorer's
        precision head). Returns the scalar total loss (triplet + precision_reg +
        score_reg) and appends per-call scalars to ``loss_history`` for logging.
        """
        # The majority sign per row identifies the same-label ("close") pair; the odd
        # one out is "distant". With good=+1, worse=-1, anchor=+-1 each row sums to +-1.
        example_type = rearrange(labels.sum(dim=-1), 'n -> n 1')
        close_mask = labels == example_type
        distant_mask = labels != example_type

        close_scores = rearrange(scores[close_mask], '(n p) -> n p', p=2)
        distant_scores = rearrange(scores[distant_mask], 'n -> n 1')
        close_prec = rearrange(precisions[close_mask], '(n p) -> n p', p=2)
        distant_prec = rearrange(precisions[distant_mask], 'n -> n 1')

        # close pair should agree; distant should sit `margin` past it on the correct
        # side (example_type sign selects the direction: cleaner = higher score).
        pull = torch.abs(close_scores[..., 0] - close_scores[..., 1])
        signed = (distant_scores - close_scores) * example_type     # <0 = ranked right
        pull_gate = torch.ones_like(pull)
        if self.same_label_pull_selective:
            # no positive pull on a HARD row -- one whose distant member is not yet ranked
            # past BOTH close members. The gate is detached; it only picks the rows.
            pull_gate = (signed.max(dim=-1).values < 0).detach().to(pull.dtype)
        dist_pos = self.same_label_pull_weight * pull * pull_gate
        dist_neg = torch.min(signed, dim=-1).values
        triplet_losses = F.relu(dist_pos + dist_neg + self.margin)

        # downweight triplets where any member is uncertain (geometric mean of precisions)
        all_prec = torch.cat([close_prec, distant_prec], dim=-1)
        triplet_precision = all_prec.prod(dim=-1).pow(1.0 / 3.0)
        weighted = triplet_losses * triplet_precision

        if self.reduction == 'sum':
            triplet_loss = weighted.sum()
        else:
            triplet_loss = weighted.mean()

        # keep confidence from collapsing toward zero: 0 at precision=1, ->inf as precision->0
        precision_reg = -torch.log(precisions.clamp_min(1e-6)).mean() * self.precision_reg_weight

        # The triplet loss only constrains score *differences*, so the absolute level is
        # unconstrained and drifts. A small L2 on the raw scores anchors the level near 0.
        score_reg = self.score_reg_weight * scores.pow(2).mean()
        total = triplet_loss + precision_reg + score_reg

        # ---- logging metrics (good=col 0, worse=col 1 by construction) ----
        good_s, worse_s = scores[:, 0], scores[:, 1]
        with torch.no_grad():
            triplet_acc = (good_s > worse_s).float().mean()
            score_gap = (good_s - worse_s).mean()                # >0 means good is cleaner
            self.loss_history['scorer_loss'].append(float(total.detach()))
            self.loss_history['triplet_loss'].append(float(triplet_loss.detach()))
            self.loss_history['precision_reg'].append(float(precision_reg.detach()))
            self.loss_history['score_reg'].append(float(score_reg.detach()))
            self.loss_history['triplet_acc'].append(float(triplet_acc))
            self.loss_history['score_gap'].append(float(score_gap))
            self.loss_history['score_good'].append(float(good_s.mean()))
            self.loss_history['score_worse'].append(float(worse_s.mean()))
            self.loss_history['mean_precision'].append(float(precisions.mean()))
            self.loss_history['pull_frac'].append(float(pull_gate.mean()))
            self.loss_history['same_label_gap'].append(float(pull.mean()))

        return total

    def collapse_history(self, prefix=''):
        summary = {}
        for name, losses in self.loss_history.items():
            if len(losses):
                summary[f'{prefix}{name}'] = float(np.nanmean(losses))
        return summary

    def reset_history(self):
        self.loss_history = defaultdict(list)
