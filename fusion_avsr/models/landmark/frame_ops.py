"""Batch-independent normalization and padding-mask helpers for temporal landmark modules.

BatchNorm computes statistics across the batch and time axes, so zero-padded
frames change the statistics every real frame is normalized with. The layers
here normalize over channels only, at each time step, so a sample's output
depends only on its own real frames.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn


class FrameLayerNorm(nn.Module):
    """LayerNorm over the channel dimension at every (time, space) position.

    Accepts ``(N, C, ...)`` tensors; the channel axis is dimension 1.
    """

    def __init__(self, channels: int) -> None:
        """Build the normalization layer.

        Args:
            channels: Size of the channel dimension (dimension 1).
        """
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize each position's channel vector.

        Args:
            x: ``(N, C, ...)`` tensor.

        Returns:
            A tensor of the same shape as ``x``.
        """
        return self.norm(x.movedim(1, -1)).movedim(-1, 1)


def zero_padded_frames(x: torch.Tensor, frame_mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Zero every padded frame so temporal convolutions see the same zeros as an unpadded run.

    Args:
        x: ``(N, C, T, ...)`` tensor, time on dimension 2.
        frame_mask: ``(N, T)`` bool tensor, True for real frames. If
            ``None``, ``x`` is returned unchanged.

    Returns:
        A tensor of the same shape as ``x``.
    """
    if frame_mask is None:
        return x
    trailing_ones = [1] * (x.dim() - 3)
    mask = frame_mask.to(x.dtype).view(frame_mask.shape[0], 1, frame_mask.shape[1], *trailing_ones)
    return x * mask
