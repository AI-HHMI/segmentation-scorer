"""Cross-attention decoder + attention pooling for the segmentation scorer.

The decoder reuses mia-muvit's ``TransformerDecoderLayer`` (self-attn over mask tokens ->
cross-attn with volume tokens -> FF). Following that module's own convention, queries
(mask tokens) get NO rotary embedding; only the context keys (volume tokens) do, driven
by the volume ``coords`` the encoder returns. The pooling head is a Set-Transformer PMA
(learned seed query + MHA + rFF), adapted from posetail's ``AttentionPooling`` to a flat
``[B, N, D] -> [B, D]`` token set.
"""

import torch
import torch.nn as nn

from muvit.bblocks import TransformerDecoderLayer


class CrossAttentionDecoder(nn.Module):
    """Stack of ``TransformerDecoderLayer`` blocks: mask tokens attend to volume tokens.

    Args:
        dim: token dim ``D`` (matches the volume encoder + mask encoder output).
        num_layers: number of decoder blocks.
        heads: attention heads.
        context_ndim: spatial dimensionality of the volume coords used for context RoPE
            (3 for 3D volumes).
        rotary_base, dropout, ff_mult: passed through to ``TransformerDecoderLayer``.
    """

    def __init__(self, dim: int, num_layers: int = 4, heads: int = 8,
                 context_ndim: int = 3, rotary_base: int = 10000, dropout: float = 0.0,
                 ff_mult: int = 4):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerDecoderLayer(
                dim=dim,
                heads=heads,
                rotary_dim=None,               # mask-token queries get no RoPE
                rotary_dim_context=context_ndim,  # volume-key RoPE over 3D coords
                rotary_base=rotary_base,
                dropout=dropout,
                ff_mult=ff_mult,
                with_cross_attn=True,
            )
            for _ in range(num_layers)
        ])

    def forward(self, mask_tokens: torch.Tensor, volume_tokens: torch.Tensor,
                volume_coords: torch.Tensor) -> torch.Tensor:
        """mask_tokens ``[B, N_m, D]``; volume_tokens ``[B, N_v, D]``; volume_coords
        ``[B, N_v, ndim]``. Returns latents ``[B, N_m, D]``."""
        x = mask_tokens
        for layer in self.layers:
            x = layer(
                x,
                context=volume_tokens,
                coords=None,                  # no query RoPE
                context_coords=volume_coords,
                attention_mode="all",
            )
        return x


class AttentionPooling(nn.Module):
    """Set-Transformer PMA over a flat token set: ``[B, N, D] -> [B, D]``.

    A learned seed query cross-attends (``nn.MultiheadAttention``) over the token set, with
    a LayerNorm on the keys/values and a post-attention rFF residual. Adapted from
    posetail's ``AttentionPooling`` (which pools a 5-D ``[b, t, k, cams, d]`` set with
    camera/time semantics that do not apply here).
    """

    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 4.0):
        super().__init__()
        self.dim = dim
        self.query = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.query, std=0.02)

        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_out = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ff = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor = None) -> torch.Tensor:
        """x: ``[B, N, D]``; key_padding_mask: ``[B, N]`` bool (True = drop). Returns ``[B, D]``."""
        if key_padding_mask is not None:
            # all-dropped guard: a row masked everywhere would softmax over all -inf -> NaN;
            # force-unmask it (its pooled value is then meaningless but finite).
            all_dropped = key_padding_mask.all(dim=1)
            if all_dropped.any():
                key_padding_mask = key_padding_mask.clone()
                key_padding_mask[all_dropped] = False
        kv = self.norm_kv(x)
        q = self.query.expand(x.shape[0], -1, -1)                    # [B, 1, D]
        pooled, _ = self.attn(q, kv, kv, key_padding_mask=key_padding_mask,
                              need_weights=False)
        pooled = pooled + self.ff(self.norm_out(pooled))            # [B, 1, D]
        return pooled[:, 0]                                         # [B, D]
