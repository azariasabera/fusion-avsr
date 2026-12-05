"""Frozen wav2vec2 audio encoder."""

from __future__ import annotations

import math

import torch
from transformers import Wav2Vec2Model

from fusion_avsr.data.audio_extraction import DEFAULT_SAMPLE_RATE
from fusion_avsr.encoders.base import BaseEncoder, EncoderOutput
from fusion_avsr.utils.logging import get_logger

logger = get_logger(__name__)

DEFAULT_AUDIO_MODEL = "facebook/wav2vec2-large-960h-lv60-self"


def normalize_waveforms(waveforms: torch.Tensor, lengths: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Normalize each clip to zero mean and unit variance over its real samples; padding stays zero.

    This is the input normalization the wav2vec2 lv60 checkpoints were
    trained with (``do_normalize=True`` in their feature extractor).

    Args:
        waveforms: ``(B, N)`` float tensor, zero-padded on the right.
        lengths: ``(B,)`` long tensor of real sample counts.
        eps: Added to the variance to avoid division by zero.

    Returns:
        A ``(B, N)`` float tensor.
    """
    sample_mask = torch.arange(waveforms.shape[1], device=waveforms.device)[None, :] < lengths[:, None]
    mask = sample_mask.to(waveforms.dtype)
    counts = lengths.to(waveforms.dtype)[:, None]
    mean = (waveforms * mask).sum(dim=1, keepdim=True) / counts
    var = (((waveforms - mean) * mask) ** 2).sum(dim=1, keepdim=True) / counts
    return (waveforms - mean) / torch.sqrt(var + eps) * mask


class AudioEncoder(BaseEncoder):
    """Frozen wav2vec2 encoder: 16kHz waveform in, last hidden state out (~50 frames/s)."""

    def __init__(self, model_name: str = DEFAULT_AUDIO_MODEL) -> None:
        """Load the pretrained wav2vec2 model and freeze it.

        Args:
            model_name: Hugging Face model id of a wav2vec2 checkpoint.
        """
        super().__init__()
        self.model = Wav2Vec2Model.from_pretrained(model_name)
        self.freeze()
        logger.info(
            "AudioEncoder: %s, output_dim=%d, frame_rate_hz=%.2f",
            model_name, self.output_dim, self.frame_rate_hz,
        )

    @property
    def output_dim(self) -> int:
        """Hidden size of the wav2vec2 transformer (1024 for the large model)."""
        return self.model.config.hidden_size

    @property
    def frame_rate_hz(self) -> float:
        """16000 Hz divided by the total stride of the conv feature extractor."""
        return DEFAULT_SAMPLE_RATE / math.prod(self.model.config.conv_stride)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> EncoderOutput:
        """Encode a batch of 16kHz waveforms.

        Args:
            x: ``(B, N)`` float waveforms at 16kHz, zero-padded on the right.
            lengths: ``(B,)`` long tensor of real sample counts.

        Returns:
            ``EncoderOutput`` with features ``(B, T, output_dim)`` and a
            ``(B, T)`` mask. Each clip's valid frame count comes from
            wav2vec2's own conv length formula, so it is exact.
        """
        sample_mask = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
        waveforms = normalize_waveforms(x, lengths)

        with torch.set_grad_enabled(not self.frozen and torch.is_grad_enabled()):
            features = self.model(waveforms, attention_mask=sample_mask.long()).last_hidden_state

        frame_lengths = self.model._get_feat_extract_output_lengths(lengths)
        mask = torch.arange(features.shape[1], device=x.device)[None, :] < frame_lengths[:, None]
        return EncoderOutput(features=features, mask=mask)
