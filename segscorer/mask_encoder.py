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
from einops import rearrange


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


def mask_to_features(label: torch.Tensor) -> torch.Tensor:
    """Turn an integer instance-label volume into a 2-channel float representation.

    channel 0 = foreground (``label > 0``); channel 1 = instance boundary (a voxel whose
    6-neighbourhood contains a *different* label id). The boundary channel makes
    merge/split corruptions visible -- they leave the binary foreground unchanged.

    Args:
        label: integer tensor, spatial shape ``(..., D, H, W)`` (any leading dims).
    Returns:
        float tensor ``(..., 2, D, H, W)``.
    """
    label = label.long()
    fg = (label > 0).to(torch.float32)

    # A boundary voxel differs from at least one axis-neighbour. For each spatial axis,
    # flag both voxels straddling a label change, then gate to foreground so only real
    # instance edges (not the background field) are marked.
    boundary = torch.zeros_like(label, dtype=torch.bool)
    for axis in (-3, -2, -1):
        a = label.movedim(axis, -1)
        neq = a[..., 1:] != a[..., :-1]                 # (..., N-1) along this axis
        side = torch.zeros_like(a, dtype=torch.bool)
        side[..., :-1] |= neq                           # low side of each change
        side[..., 1:] |= neq                            # high side of each change
        boundary = boundary | side.movedim(-1, axis)
    boundary = boundary.to(torch.float32) * fg

    return torch.stack([fg, boundary], dim=-4)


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

    def __init__(self, embed_dim: int, in_channels: int = 2, kernel_size: int = 3,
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

    def forward(self, mask_feats: torch.Tensor) -> torch.Tensor:
        """mask_feats: ``(B, C, D, H, W)`` float. Returns ``(B, S*n, D)`` mask tokens.

        ``S`` = size of ``slice_axis``; ``n`` = per-slice token count after downsampling.
        """
        b = mask_feats.shape[0]
        # move the chosen spatial slice axis to just after batch: (B, S, C, H2, W2)
        spatial_axis = 2 + self.slice_axis  # spatial dims start at index 2
        x = mask_feats.movedim(spatial_axis, 1)                       # (B, S, C, H2, W2)
        s = x.shape[1]
        x = rearrange(x, 'b s c h w -> (b s) c h w')
        x = self.encoder(x)                                          # (B*S, D, h', w')
        x = rearrange(x, '(b s) d h w -> b (s h w) d', b=b, s=s)
        return x
