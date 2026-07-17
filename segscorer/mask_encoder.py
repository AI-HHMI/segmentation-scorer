"""2D per-slice mask encoder.

Reimplements SAM2's ``MaskDownSampler`` conv stack (``sam2/modeling/memory_encoder.py``)
as a standalone module -- sam2 is NOT a runtime dependency. The encoder is applied
weight-shared to every slice of the volume along a chosen sequence axis: treating the
volume as a stack of 2D slices makes each slice a "frame" and the whole segmentation a
"trajectory across the volume", the direct analog of posetail's per-frame track encoding.

Input to the module is a 2-channel per-slice mask representation (foreground + instance
boundary); output is a flat sequence of mask tokens ``[B, S*n, D]`` where ``S`` is the
number of slices and ``n`` the per-slice token count after downsampling.
"""

import math

import torch
import torch.nn as nn
from einops import rearrange, repeat


class LayerNorm2d(nn.Module):
    """Channel-first LayerNorm over the channel dim of an ``(N, C, H, W)`` tensor.

    Reimplemented locally (identical to sam2/detectron2/ConvNeXt's ``LayerNorm2d``) so
    we do not import sam2.
    """

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x


def mask_to_input(mask: torch.Tensor) -> torch.Tensor:
    """Turn a single-instance binary mask into the 1-channel float input SAM2 expects.

    SAM2's mask encoder ingests one mask channel (`Conv2d(1, ...)`); a 0/1 mask needs no
    sigmoid. Adds the channel axis.

    Args:
        mask: mask tensor, spatial shape ``(..., D, H, W)`` (any leading dims), 0/1 or bool.
    Returns:
        float tensor ``(..., 1, D, H, W)``.
    """
    return (mask > 0).to(torch.float32).unsqueeze(-4)


class MaskEncoder2d(nn.Module):
    """Weight-shared 2D conv down-sampler applied per slice.

    Args:
        embed_dim: output token dim ``D`` (must match the volume-encoder dim).
        in_channels: mask feature channels (2 = foreground + boundary).
        kernel_size, stride, padding, total_stride: conv-stack geometry; ``total_stride``
            must be an integer power of ``stride`` and sets the in-plane downsampling.
        slice_axis: spatial axis of the volume treated as the slice/sequence axis. Given
            a volume ``(B, C, D, H, W)`` (spatial ``D,H,W`` -> axes 0,1,2), default 2 = the
            last spatial axis (``W``, typically ``Z``).
    """

    def __init__(self, embed_dim: int, in_channels: int = 1, kernel_size: int = 3,
                 stride: int = 2, padding: int = 1, total_stride: int = 16,
                 slice_axis: int = 2, activation=nn.GELU):
        super().__init__()
        num_layers = int(math.log2(total_stride) // math.log2(stride))
        assert stride ** num_layers == total_stride, (
            f"total_stride={total_stride} must be a power of stride={stride}")
        self.slice_axis = slice_axis
        self.embed_dim = embed_dim
        self.in_channels = in_channels

        encoder = nn.Sequential()
        mask_in, mask_out = in_channels, in_channels
        for _ in range(num_layers):
            mask_out = mask_in * (stride ** 2)
            encoder.append(nn.Conv2d(mask_in, mask_out, kernel_size=kernel_size,
                                     stride=stride, padding=padding))
            encoder.append(LayerNorm2d(mask_out))
            encoder.append(activation())
            mask_in = mask_out
        encoder.append(nn.Conv2d(mask_out, embed_dim, kernel_size=1))
        self.encoder = encoder

        # Learned token substituted for absent (dropped) slices -- SAM2's `no_mask_embed`
        # / posetail's `missing_point`. Keeps dropped slices finite and consistent.
        self.no_mask_embed = nn.Parameter(torch.zeros(embed_dim))
        nn.init.normal_(self.no_mask_embed, std=0.02)

    def forward(self, mask_feats: torch.Tensor, present: torch.Tensor | None = None):
        """mask_feats: ``(B, C, D, H, W)`` float; ``present``: ``(B, S)`` bool over the slice
        axis (True = mask present, False = dropped/absent).

        Returns ``(tokens (B, S*n, D), pad_mask (B, S*n) bool)`` where ``pad_mask`` is True for
        tokens of dropped slices (to be excluded from pooling). ``S`` = size of ``slice_axis``;
        ``n`` = per-slice token count after downsampling.
        """
        b = mask_feats.shape[0]
        # move the chosen spatial slice axis to just after batch: (B, S, C, H2, W2)
        spatial_axis = 2 + self.slice_axis  # spatial dims start at index 2
        x = mask_feats.movedim(spatial_axis, 1)                       # (B, S, C, H2, W2)
        s = x.shape[1]
        x = rearrange(x, 'b s c h w -> (b s) c h w')
        x = self.encoder(x)                                          # (B*S, D, h', w')
        n = x.shape[-1] * x.shape[-2]
        x = rearrange(x, '(b s) d h w -> b s (h w) d', b=b, s=s)      # (B, S, n, D)

        if present is None:
            pad_mask = torch.zeros(b, s * n, dtype=torch.bool, device=x.device)
        else:
            present = present.to(x.device).bool()                    # (B, S)
            # substitute the learned no-mask token for dropped slices
            drop = ~present                                          # (B, S)
            x = torch.where(drop[:, :, None, None], self.no_mask_embed.to(x.dtype), x)
            pad_mask = repeat(drop, 'b s -> b (s n)', n=n)           # True == drop

        tokens = rearrange(x, 'b s n d -> b (s n) d')
        return tokens, pad_mask
