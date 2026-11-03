"""SegmentationScorer -- the posetail ScorerEncoder analog for segmentation masks.

Pipeline (one mask trajectory over a volume -> one scalar quality score):
  1. frozen mia-muvit encoder  : volume -> volume tokens + coords
  2. MaskEncoder2d (per slice)  : mask  -> mask tokens
  3. CrossAttentionDecoder      : mask tokens attend to volume tokens -> latents
  4. AttentionPooling (PMA)     : latents -> one latent per volume
  5. score / precision heads    : latent -> scalar score (higher = better) + confidence

``encode_volume`` is split out (like posetail's ``encode_scene``) so the good and worse
members of a triplet reuse the same frozen volume features.
"""

import torch
import torch.nn as nn

from muvit.mae import MuViTMAE3d
from muvit.encoders import MuViTEncoder3d

from .mask_encoder import MaskEncoder2d, mask_to_input
from .attention import CrossAttentionDecoder, AttentionPooling


class SegmentationScorer(nn.Module):
    def __init__(
        self,
        pretrained_hf: str | None = "ai-hhmi/muvit_mae_nisb_base",
        encoder_kwargs: dict | None = None,
        mask_total_stride: int = 16,
        mask_slice_axis: int = 2,
        decoder_layers: int = 4,
        decoder_heads: int = 8,
        pool_heads: int = 8,
        score_hidden: int = 64,
        use_precision: bool = True,
        train_encoder_layers: int = 0,
    ):
        super().__init__()

        # --- frozen volume encoder ---------------------------------------------------
        if pretrained_hf:
            mae = MuViTMAE3d.from_hf(pretrained_hf)
            self.encoder = mae.encoder
        else:
            # random-init encoder for tests / from-scratch runs
            kw = dict(in_channels=1, levels=(1,), patch_size=8, num_layers=4,
                      dim=128, heads=4)
            if encoder_kwargs:
                kw.update(encoder_kwargs)
            self.encoder = MuViTEncoder3d(**kw)

        # The encoder starts frozen. ``train_encoder_layers`` = how many of its *last* blocks
        # become trainable when ``set_encoder_trainable(True)`` is called (the LightningModule
        # does this at ``unfreeze_encoder_epoch``); the patch embedding and earlier blocks stay
        # frozen, so autograd only builds a graph from the first trainable block on.
        self.encoder.requires_grad_(False)
        self.encoder.eval()
        n_blocks = len(self.encoder.layers)
        if not 0 <= train_encoder_layers <= n_blocks:
            raise ValueError(f"train_encoder_layers={train_encoder_layers} but the encoder has {n_blocks} blocks")
        self.train_encoder_layers = int(train_encoder_layers)
        self._encoder_trainable = False
        dim = self.encoder.dim
        self.dim = dim
        context_ndim = self.encoder.ndim  # 3

        # --- trainable heads ---------------------------------------------------------
        self.mask_encoder = MaskEncoder2d(
            embed_dim=dim, in_channels=1, total_stride=mask_total_stride,
            slice_axis=mask_slice_axis)
        self.decoder = CrossAttentionDecoder(
            dim=dim, num_layers=decoder_layers, heads=decoder_heads,
            context_ndim=context_ndim)
        self.attn_pool = AttentionPooling(dim, num_heads=pool_heads)

        self.score_feature = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, score_hidden), nn.SiLU())
        self.score_head = nn.Linear(score_hidden, 1, bias=False)
        self.precision_head = nn.Linear(score_hidden, 1) if use_precision else None

    # ---------------------------------------------------------------------------------
    # Volume encoding (frozen) -- split out so good+worse reuse the same features.
    # ---------------------------------------------------------------------------------
    def encoder_trainable_params(self):
        """Parameters of the last ``train_encoder_layers`` encoder blocks (empty if 0)."""
        if self.train_encoder_layers == 0:
            return []
        return [p for blk in self.encoder.layers[-self.train_encoder_layers:] for p in blk.parameters()]

    def set_encoder_trainable(self, on: bool = True):
        """Unfreeze (or re-freeze) the last ``train_encoder_layers`` encoder blocks."""
        for p in self.encoder_trainable_params():
            p.requires_grad_(on)
        self._encoder_trainable = bool(on) and self.train_encoder_layers > 0

    def encode_volume(self, img: torch.Tensor, bbox: torch.Tensor | None = None,
                      pixel_size: torch.Tensor | None = None):
        """img: ``(B, L, C, D, H, W)``; bbox: ``(B, L, 2, 3)`` or None; pixel_size
        ``(B, L, 3)`` or None -- required by scale-aware encoders (``scale_embed:
        continuous*``), ignored by discrete ones. Passed through in the zarr's own unit,
        exactly as miao emits it (matches muvit's own trainers).
        Returns (volume_tokens ``[B, N, D]``, coords ``[B, N, 3]``) -- without grad while the
        encoder is frozen, with grad through its trainable blocks once unfrozen."""
        if self._encoder_trainable and torch.is_grad_enabled():
            tokens, coords, _level_idx = self.encoder(img, bbox=bbox, pixel_size=pixel_size)
        else:
            with torch.no_grad():
                tokens, coords, _level_idx = self.encoder(img, bbox=bbox, pixel_size=pixel_size)
        return tokens, coords

    def score(self, volume_tokens, volume_coords, mask, present=None):
        """volume_tokens ``[B, N, D]``, volume_coords ``[B, N, 3]``, ``mask`` single-instance
        binary volume ``(B, D, H, W)``, ``present`` ``(B, S)`` bool over the slice axis (which
        slices carry a mask). Returns (score ``[B]``, precision ``[B]``)."""
        feats = mask_to_input(mask).to(volume_tokens.dtype)          # (B, 1, D, H, W)
        mask_tokens, pad_mask = self.mask_encoder(feats, present)     # (B, N_m, D), (B, N_m)
        latents = self.decoder(mask_tokens, volume_tokens, volume_coords)
        pooled = self.attn_pool(latents, key_padding_mask=pad_mask)  # (B, D)
        feat = self.score_feature(pooled)
        scores = self.score_head(feat)[..., 0]                      # (B,)
        if self.precision_head is not None:
            precision = torch.sigmoid(self.precision_head(feat)[..., 0])
        else:
            precision = torch.ones_like(scores)
        return scores, precision

    def forward(self, img, bbox, mask, present=None, pixel_size=None):
        """Single-sample inference: returns (score ``[B]``, precision ``[B]``)."""
        vt, vc = self.encode_volume(img, bbox, pixel_size)
        return self.score(vt, vc, mask, present)

    def score_triplet(self, batch):
        """Score a (good, worse, anchor) triplet. good+worse share the volume features;
        anchor is an independently-augmented view (its own volume encode).

        ``batch`` keys:
          good/worse/anchor: dicts. good & anchor carry ``img`` ``(B,L,C,D,H,W)`` + ``bbox``
            ``(B,L,2,3)`` + ``pixel_size`` ``(B,L,3)`` + ``mask`` ``(B,D,H,W)`` + ``present``
            ``(B,S)``; worse carries ``mask`` (+ shares good's volume and good's ``present``).
          anchor_label: ``[B]`` in {+1, -1}.

        Returns scores, precision, labels each ``[B, 3]`` (columns good, worse, anchor).
        """
        good, worse, anchor = batch['good'], batch['worse'], batch['anchor']

        vt, vc = self.encode_volume(good['img'], good.get('bbox'), good.get('pixel_size'))
        good_s, good_p = self.score(vt, vc, good['mask'], good.get('present'))
        # worse shares good's volume AND good's slice-drop pattern (missingness is not a
        # good-vs-worse signal).
        worse_s, worse_p = self.score(vt, vc, worse['mask'], good.get('present'))

        avt, avc = self.encode_volume(anchor['img'], anchor.get('bbox'),
                                      anchor.get('pixel_size'))
        anc_s, anc_p = self.score(avt, avc, anchor['mask'], anchor.get('present'))

        scores = torch.stack([good_s, worse_s, anc_s], dim=-1)       # (B, 3)
        precision = torch.stack([good_p, worse_p, anc_p], dim=-1)
        anchor_label = batch['anchor_label'].to(scores.device).to(scores.dtype)
        ones = torch.ones_like(good_s)
        labels = torch.stack([ones, -ones, anchor_label], dim=-1)    # (B, 3)
        return scores, precision, labels
