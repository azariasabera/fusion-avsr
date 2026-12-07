"""Shared interface for every encoder (audio, appearance, landmark).

Every encoder returns an ``EncoderOutput``: a ``(B, T, D)`` feature
sequence plus a ``(B, T)`` validity mask, at the encoder's own native
frame rate. Encoders never resample or align in time -- that is the
fusion module's job, using each encoder's ``frame_rate_hz``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class EncoderOutput:
    """One encoder's output for a batch.

    Attributes:
        features: ``(B, T, D)`` float tensor.
        mask: ``(B, T)`` bool tensor, True for real frames, False for padding.
    """

    features: torch.Tensor
    mask: torch.Tensor


class BaseEncoder(nn.Module, ABC):
    """Base class for all encoders: a fixed output contract plus freezing helpers."""

    @property
    @abstractmethod
    def output_dim(self) -> int:
        """Feature dimension ``D`` of ``EncoderOutput.features``."""

    @property
    @abstractmethod
    def frame_rate_hz(self) -> float:
        """Number of output frames per second of input."""

    @abstractmethod
    def forward(self, *inputs: torch.Tensor) -> EncoderOutput:
        """Encode a padded batch.

        Args:
            *inputs: The encoder's padded input tensor(s) (one for audio,
                patches + coordinates for landmarks), followed by a
                ``(B,)`` long ``lengths`` tensor as the LAST argument: each
                sample's real (unpadded) input length, in the input's own
                units (samples for audio, frames for video).

        Returns:
            An ``EncoderOutput`` at this encoder's native frame rate.
        """

    @property
    def frozen(self) -> bool:
        """True if no parameter of this encoder requires gradients."""
        return not any(p.requires_grad for p in self.parameters())

    def freeze(self) -> None:
        """Stop all parameters from training and switch to eval mode."""
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "BaseEncoder":
        """Like ``nn.Module.train``, but a frozen encoder always stays in eval mode.

        Without this, calling ``.train()`` on the full model would switch a
        frozen encoder's dropout back on, even though its weights never
        update.

        Args:
            mode: True for training mode, False for eval mode.

        Returns:
            This module.
        """
        super().train(mode and not self.frozen)
        return self
