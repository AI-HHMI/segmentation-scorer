"""Smoke tests -- no HF download, no GPU required.

Builds a SegmentationScorer with a random-init (small-but-valid) encoder, pushes a
synthetic triplet through ``score_triplet`` + ``TripletScorerLoss``, and checks shapes,
finiteness, and that gradients flow to the trainable heads but NOT the frozen encoder.
"""

import torch

from segscorer.scorer import SegmentationScorer
from segscorer.losses import TripletScorerLoss
from segscorer.mask_encoder import mask_to_features


# small-but-valid encoder: dim large enough that _split_rope_dims keeps min > 8
ENC_KW = dict(in_channels=1, levels=(1,), patch_size=8, num_layers=2, dim=128, heads=4)
D = H = W = 16  # volume spatial size (multiple of patch_size)
B = 2


def _make_scorer():
    return SegmentationScorer(
        pretrained_hf=None, encoder_kwargs=ENC_KW,
        mask_total_stride=8, decoder_layers=2, decoder_heads=4, pool_heads=4,
        score_hidden=32, use_precision=True,
    )


def _make_batch():
    img = torch.randn(B, 1, 1, D, H, W)
    label = torch.zeros(B, D, H, W, dtype=torch.long)
    label[:, 4:12, 4:12, 4:12] = 1          # a foreground cube
    label[:, 4:8, 4:8, 4:8] = 2             # a second instance
    worse = label.clone()
    worse[:, 4:12, 4:12, 8:12] = 0          # drop half -> worse
    anchor = label.clone()
    return {
        "good": {"img": img, "label": label},
        "worse": {"label": worse},
        "anchor": {"img": img, "label": anchor},
        "anchor_label": torch.tensor([1.0, -1.0]),
    }


def test_mask_to_features_shapes():
    label = torch.zeros(D, H, W, dtype=torch.long)
    label[2:10, 2:10, 2:10] = 1
    label[2:6, 2:6, 2:6] = 2
    feats = mask_to_features(label)
    assert feats.shape == (2, D, H, W)
    assert feats[0].sum() > 0          # foreground present
    assert feats[1].sum() > 0          # boundary present (two instances touch)


def test_score_triplet_shapes_and_grad():
    model = _make_scorer()
    batch = _make_batch()
    scores, precision, labels = model.score_triplet(batch)
    assert scores.shape == (B, 3)
    assert precision.shape == (B, 3)
    assert labels.shape == (B, 3)
    assert torch.all((precision > 0) & (precision < 1))
    assert torch.equal(labels[:, 0], torch.ones(B))
    assert torch.equal(labels[:, 1], -torch.ones(B))

    criterion = TripletScorerLoss(margin=0.5, precision_reg_weight=0.01,
                                  score_reg_weight=0.001)
    loss = criterion(scores, precision, labels)
    assert torch.isfinite(loss)

    loss.backward()

    # frozen encoder gets no grad; trainable heads do
    enc_grads = [p.grad for p in model.encoder.parameters()]
    assert all(g is None for g in enc_grads)
    assert not any(p.requires_grad for p in model.encoder.parameters())

    trainable_with_grad = [
        p.grad is not None
        for mod in (model.mask_encoder, model.decoder, model.attn_pool,
                    model.score_feature, model.score_head)
        for p in mod.parameters()
    ]
    assert any(trainable_with_grad)


def test_forward_inference():
    model = _make_scorer().eval()
    img = torch.randn(1, 1, 1, D, H, W)
    label = torch.zeros(1, D, H, W, dtype=torch.long)
    label[:, 4:12, 4:12, 4:12] = 1
    with torch.no_grad():
        score, precision = model(img, None, label)
    assert score.shape == (1,)
    assert precision.shape == (1,)
