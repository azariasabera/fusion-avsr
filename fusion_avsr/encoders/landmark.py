"""Trainable landmark encoder for whole LRS3 clips, warm-started from GRID pretraining.

Also holds the per-clip input preparation (video + landmark ``.pkl`` ->
LRLP patches and aligned coordinates) and the batch padding, so the main
AVSR dataset can call them directly.

Pixel normalization: patches get ``standardize_per_sample`` only (zero
mean, unit variance over the clip). GRID pretraining applied a
dataset-level ``normalize_frames`` first, but per-sample standardization
cancels any dataset-level affine normalization exactly, so no LRS3 pixel
statistics are needed and the inputs match what the checkpoint saw.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import List, Optional, Tuple, Union

import torch

from fusion_avsr.encoders.base import BaseEncoder, EncoderOutput
from fusion_avsr.models.landmark.encoder import LandmarkEncoder as LandmarkModel
from fusion_avsr.models.landmark.lrlp import align_to_nose_tip, compute_clip_scale, extract_lrlp_sequence
from fusion_avsr.models.landmark.normalization import standardize_per_sample
from fusion_avsr.models.landmark.pretrain import ENCODER_OUTPUT_CHANNELS
from fusion_avsr.utils.logging import get_logger
from fusion_avsr.utils.video import decode_all_frames

logger = get_logger(__name__)

PathLike = Union[str, Path]

VIDEO_FRAME_RATE_HZ = 25.0
# Learning rate that was stable for this encoder during GRID pretraining;
# the training script gives the landmark encoder its own param group at this LR.
LANDMARK_ENCODER_LR = 2e-5


def prepare_landmark_inputs(video_path: PathLike, landmark_path: PathLike) -> Tuple[torch.Tensor, torch.Tensor]:
    """Turn one whole clip into landmark-encoder inputs.

    Args:
        video_path: The clip's raw (wide, not mouth-cropped) video.
        landmark_path: The clip's ``.pkl`` list of per-frame ``(68, 2)``
            landmarks (or ``None`` for frames with no detection).

    Returns:
        A tuple ``(patches, coords)``: ``(38, T, 32, 32)`` standardized
        patches and ``(38, 2, T)`` nose-tip-aligned, mouth-width-scaled
        coordinates. If the video and landmark frame counts differ, both
        are cut to the shorter one.
    """
    from torchcodec.decoders import VideoDecoder

    with open(landmark_path, "rb") as f:
        landmarks = pickle.load(f)
    frames = decode_all_frames(VideoDecoder(str(video_path), dimension_order="NHWC"))

    num_frames = min(len(frames), len(landmarks))
    if len(frames) != len(landmarks):
        logger.warning(
            "%s: %d video frames vs %d landmark frames, using the first %d",
            video_path, len(frames), len(landmarks), num_frames,
        )
    frames, landmarks = frames[:num_frames], landmarks[:num_frames]

    patches, raw_coords, _valid_mask = extract_lrlp_sequence(frames, landmarks)
    coords = align_to_nose_tip(raw_coords, landmarks) / compute_clip_scale(landmarks)  # (K, T, 2)

    patches_tensor = torch.from_numpy(standardize_per_sample(patches)).float()
    coords_tensor = torch.from_numpy(coords).float().permute(0, 2, 1)  # (K, 2, T)
    return patches_tensor, coords_tensor


def pad_landmark_batch(
    samples: List[Tuple[torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-pad a list of ``prepare_landmark_inputs`` outputs into one batch.

    Args:
        samples: List of ``(patches (K, T, 32, 32), coords (K, 2, T))``.

    Returns:
        A tuple ``(patches, coords, lengths)``: ``(B, K, T_max, 32, 32)``,
        ``(B, K, 2, T_max)``, and ``(B,)`` long real frame counts.
    """
    lengths = torch.tensor([patches.shape[1] for patches, _ in samples], dtype=torch.long)
    max_frames = int(lengths.max())
    num_landmarks, _, height, width = samples[0][0].shape

    padded_patches = torch.zeros(len(samples), num_landmarks, max_frames, height, width)
    padded_coords = torch.zeros(len(samples), num_landmarks, 2, max_frames)
    for i, (patches, coords) in enumerate(samples):
        padded_patches[i, :, :patches.shape[1]] = patches
        padded_coords[i, :, :, :coords.shape[2]] = coords
    return padded_patches, padded_coords, lengths


class LandmarkEncoder(BaseEncoder):
    """Landmark stream: LMFE + LCFE + semantic embedding + ASST-GCN, 512-dim features at 25 frames/s. Trainable."""

    def __init__(self, checkpoint_path: Optional[PathLike] = None) -> None:
        """Build the encoder, optionally loading GRID-pretrained weights.

        Args:
            checkpoint_path: A ``best_<timestamp>.pth`` from
                ``scripts/pretrain_landmark_grid.py``. Only its ``encoder.*``
                weights are loaded; the MS-TCN and word classifier are
                dropped. If ``None``, the encoder starts from random weights.
        """
        super().__init__()
        self.model = LandmarkModel(output_dim=None)

        if checkpoint_path is None:
            logger.warning("LandmarkEncoder: no checkpoint given, starting from random weights")
        else:
            state = torch.load(checkpoint_path, map_location="cpu")["model_state_dict"]
            prefix = "encoder."
            encoder_state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
            self.model.load_state_dict(encoder_state)
            logger.info("LandmarkEncoder: loaded GRID-pretrained weights from %s", checkpoint_path)

    @property
    def output_dim(self) -> int:
        """512: LMFE (256) + LCFE (256), pooled over landmarks by the ASST-GCN."""
        return ENCODER_OUTPUT_CHANNELS

    @property
    def frame_rate_hz(self) -> float:
        """One feature per video frame: 25 frames/s."""
        return VIDEO_FRAME_RATE_HZ

    def forward(self, patches: torch.Tensor, coords: torch.Tensor, lengths: torch.Tensor) -> EncoderOutput:
        """Encode a padded batch of clips.

        Args:
            patches: ``(B, 38, T, 32, 32)`` from ``pad_landmark_batch``.
            coords: ``(B, 38, 2, T)`` from ``pad_landmark_batch``.
            lengths: ``(B,)`` real frame counts from ``pad_landmark_batch``.

        Returns:
            ``EncoderOutput`` with features ``(B, T, 512)`` and a ``(B, T)``
            mask built from ``lengths``.
        """
        mask = torch.arange(patches.shape[2], device=patches.device)[None, :] < lengths[:, None].to(patches.device)
        features = self.model(patches, coords, mask)
        return EncoderOutput(features=features, mask=mask)
