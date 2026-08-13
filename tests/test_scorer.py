"""Smoke tests -- no HF download, no GPU required.

Builds a SegmentationScorer with a random-init (small-but-valid) encoder, pushes a synthetic
single-instance-mask triplet (with a slice-drop ``present`` mask) through ``score_triplet`` +
``TripletScorerLoss``, and checks shapes, finiteness, the all-dropped guard, and that gradients
flow to the trainable heads but NOT the frozen encoder.
"""

import pytest
import torch

from segscorer.scorer import SegmentationScorer
from segscorer.losses import TripletScorerLoss
from segscorer.lightning_module import SegScorer, _MAX_CONSECUTIVE_NONFINITE
from segscorer.mask_encoder import mask_to_input


ENC_KW = dict(in_channels=1, levels=(1,), patch_size=8, num_layers=2, dim=128, heads=4)
D = H = W = 16  # volume spatial size (multiple of patch_size); W is the slice axis
B = 2
S = W           # number of slices (slice_axis=2 -> last spatial axis)


def _make_scorer():
    return SegmentationScorer(
        pretrained_hf=None, encoder_kwargs=ENC_KW,
        mask_total_stride=8, decoder_layers=2, decoder_heads=4, pool_heads=4,
        score_hidden=32, use_precision=True,
    )


def _cube_mask():
    m = torch.zeros(B, D, H, W, dtype=torch.uint8)
    m[:, 4:12, 4:12, 4:12] = 1          # a single-instance binary cube
    return m


def _make_batch(present=None):
    img = torch.randn(B, 1, 1, D, H, W)
    good = _cube_mask()
    worse = good.clone()
    worse[:, 4:12, 4:12, 8:12] = 0      # drop half -> worse
    anchor = good.clone()
    if present is None:
        present = torch.ones(B, S, dtype=torch.bool)
    return {
        "good": {"img": img, "mask": good, "present": present},
        "worse": {"mask": worse, "present": present},
        "anchor": {"img": img, "mask": anchor, "present": present},
        "anchor_label": torch.tensor([1.0, -1.0]),
    }


def test_mask_to_input_shape():
    m = _cube_mask()[0]                  # (D, H, W)
    feats = mask_to_input(m)
    assert feats.shape == (1, D, H, W)
    assert feats.max() == 1.0 and feats.min() == 0.0


def test_score_triplet_shapes_and_grad():
    model = _make_scorer()
    batch = _make_batch()
    scores, precision, labels = model.score_triplet(batch)
    assert scores.shape == (B, 3)
    assert precision.shape == (B, 3)
    assert labels.shape == (B, 3)
    assert torch.all((precision > 0) & (precision < 1))

    criterion = TripletScorerLoss(margin=0.5, precision_reg_weight=0.01,
                                  score_reg_weight=0.001)
    loss = criterion(scores, precision, labels)
    assert torch.isfinite(loss)
    loss.backward()

    assert not any(p.requires_grad for p in model.encoder.parameters())
    assert all(p.grad is None for p in model.encoder.parameters())
    assert any(p.grad is not None
               for mod in (model.mask_encoder, model.decoder, model.attn_pool,
                           model.score_feature, model.score_head)
               for p in mod.parameters())


def test_all_dropped_present_no_nan():
    """A fully-dropped present mask must not produce NaN (all-dropped pooling guard)."""
    model = _make_scorer()
    present = torch.zeros(B, S, dtype=torch.bool)     # every slice dropped
    scores, precision, labels = model.score_triplet(_make_batch(present))
    assert torch.isfinite(scores).all()
    assert torch.isfinite(precision).all()


def test_forward_inference():
    model = _make_scorer().eval()
    img = torch.randn(1, 1, 1, D, H, W)
    mask = torch.zeros(1, D, H, W, dtype=torch.uint8)
    mask[:, 4:12, 4:12, 4:12] = 1
    with torch.no_grad():
        score, precision = model(img, None, mask)
    assert score.shape == (1,)
    assert precision.shape == (1,)


def test_nonfinite_step_is_skipped_not_fatal():
    """One NaN step must be skipped (return None -> no backward), not kill the job; a good
    step resets the streak; a model that stays NaN still aborts eventually."""
    module = SegScorer(model_cfg=dict(
        pretrained_hf=None, encoder_kwargs=ENC_KW, mask_total_stride=8,
        decoder_layers=2, decoder_heads=4, pool_heads=4, score_hidden=32))
    batch = _make_batch()
    good_score_triplet = module.model.score_triplet

    def nan_score_triplet(_batch):
        return (torch.full((B, 3), float("nan"), requires_grad=True),
                torch.full((B, 3), 0.5),
                torch.tensor([[1.0, -1.0, 1.0], [1.0, -1.0, -1.0]]))

    module.model.score_triplet = nan_score_triplet
    assert module.training_step(batch, 0) is None
    assert module.validation_step(batch, 0) is None
    assert module._nonfinite_streak == 2

    module.model.score_triplet = good_score_triplet          # a good step clears the streak
    assert torch.isfinite(module.training_step(batch, 0))
    assert module._nonfinite_streak == 0

    module.model.score_triplet = nan_score_triplet           # ... but a dead model still stops
    with pytest.raises(ValueError):
        for _ in range(_MAX_CONSECUTIVE_NONFINITE):
            module.training_step(batch, 0)


def test_scale_aware_encoder_needs_pixel_size():
    """A scale-aware encoder (as in the LICONN checkpoints) only works if ``pixel_size``
    is threaded from the miao sample through to ``encoder``. Without the plumbing, muvit's
    ContinuousFourierScaleEmbedding raises."""
    model = SegmentationScorer(
        pretrained_hf=None, encoder_kwargs={**ENC_KW, "scale_embed": "continuous_fourier"},
        mask_total_stride=8, decoder_layers=2, decoder_heads=4, pool_heads=4,
        score_hidden=32,
    )
    batch = _make_batch()
    px = torch.full((B, 1, 3), 9.0)          # (B, L, ndim), one level

    with pytest.raises(ValueError):          # no pixel_size -> muvit refuses
        model.score_triplet(batch)

    for side in ("good", "anchor"):
        batch[side]["pixel_size"] = px
    scores, precision, _ = model.score_triplet(batch)
    assert scores.shape == (B, 3)
    assert torch.isfinite(scores).all() and torch.isfinite(precision).all()
