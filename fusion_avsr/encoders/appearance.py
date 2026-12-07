"""Frozen auto-AVSR appearance (lip-reading) encoder, plus its mouth-crop input preparation.

The mouth crop is auto-AVSR's own (``VideoProcess`` in
``external/auto_avsr/preparation/detectors/retinaface/video_process.py``),
copied here line for line: each frame is aligned to auto-AVSR's mean face
using the clip's 68-point landmarks, then a 96x96 patch is cut around the
mouth. This is the crop the checkpoint was trained on, applied to our raw
224x224 LRS3 frames (whose landmarks live in the same pixel space). It
replaces the earlier naive 224->96 resize, which kept far too much of the
face. It is copied rather than imported because that file imports
scikit-image at the top (for helpers the crop never uses), and the CPU
environment's scikit-image is binary-incompatible with its numpy 2.

After cropping, the checkpoint's own eval transform is applied: scale to
[0, 1], centre-crop to 88x88, grayscale, normalize with mean 0.421 / std 0.165.

The encoder keeps only the checkpoint's front-end (3D-conv ResNet), projection
and 12-layer Conformer encoder -- the decoder and CTC head are dropped. Output:
768-dim features, one per video frame (25 frames/s).

Batches are zero-padded; the Conformer is masked, but the front-end's temporal
convolution still sees a clip's padding at its last two frames. For exact
features (e.g. when caching), encode one clip at a time.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
import torchvision
from torch import nn

from fusion_avsr.data.paths import REPO_ROOT
from fusion_avsr.encoders.base import BaseEncoder, EncoderOutput
from fusion_avsr.utils.logging import get_logger
from fusion_avsr.utils.video import decode_all_frames

logger = get_logger(__name__)

PathLike = Union[str, Path]

AUTO_AVSR_ROOT = REPO_ROOT / "external" / "auto_avsr"
MEAN_FACE_PATH = AUTO_AVSR_ROOT / "preparation" / "detectors" / "retinaface" / "20words_mean_face.npy"

VIDEO_FRAME_RATE_HZ = 25.0
APPEARANCE_DIM = 768
CROP_SIZE = 88
PIXEL_MEAN = 0.421
PIXEL_STD = 0.165
CHECKPOINT_PREFIXES = ("frontend.", "proj_encoder.", "encoder.")

# auto-AVSR VideoProcess settings (its defaults).
MOUTH_CROP_SIZE = 96
MIN_FRAMES = 12  # VideoProcess's window_margin: shorter clips are rejected
SMOOTHING_HALF_WINDOW = 6  # landmarks are averaged over +-6 frames
ALIGNED_FACE_SIZE = 256
STABLE_POINTS = (28, 33, 36, 39, 42, 45, 48, 54)  # nose, eye corners, mouth corners
MOUTH_SLICE = slice(48, 68)
CENTER_BIAS_THRESHOLD = 5


def _interpolate_landmarks(landmarks: Sequence[Optional[np.ndarray]]) -> Optional[List[np.ndarray]]:
    """Fill missing (``None``) frames: linear interpolation inside gaps, nearest detection at the ends.

    Args:
        landmarks: One clip's per-frame ``(68, 2)`` landmarks or ``None``.

    Returns:
        A list of ``(68, 2)`` arrays, or ``None`` if no frame has a detection.
    """
    landmarks = list(landmarks)
    valid = [i for i, lm in enumerate(landmarks) if lm is not None]
    if not valid:
        return None
    for start, stop in zip(valid[:-1], valid[1:]):
        for i in range(1, stop - start):
            landmarks[start + i] = landmarks[start] + i / (stop - start) * (landmarks[stop] - landmarks[start])
    landmarks[:valid[0]] = [landmarks[valid[0]]] * valid[0]
    landmarks[valid[-1]:] = [landmarks[valid[-1]]] * (len(landmarks) - valid[-1])
    return landmarks


def _crop_frame(frame: np.ndarray, landmarks: np.ndarray, stable_reference: np.ndarray) -> np.ndarray:
    """Align one frame to the mean face and cut the 96x96 patch centred on the mouth.

    Args:
        frame: ``(H, W, 3)`` uint8 RGB frame.
        landmarks: ``(68, 2)`` (smoothed) landmarks for this frame.
        stable_reference: The mean face's ``STABLE_POINTS``, ``(8, 2)``.

    Returns:
        A ``(96, 96, 3)`` uint8 crop.

    Raises:
        OverflowError: If the aligned mouth centre is too far from the
            aligned frame's centre (same check as auto-AVSR's ``cut_patch``).
    """
    transform = cv2.estimateAffinePartial2D(
        landmarks[list(STABLE_POINTS)], stable_reference, method=cv2.LMEDS,
    )[0]
    aligned = cv2.warpAffine(
        frame, transform, dsize=(ALIGNED_FACE_SIZE, ALIGNED_FACE_SIZE),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    aligned_landmarks = landmarks @ transform[:, :2].T + transform[:, 2]

    half = MOUTH_CROP_SIZE // 2
    center_x, center_y = aligned_landmarks[MOUTH_SLICE].mean(axis=0)
    if abs(center_y - aligned.shape[0] / 2) > half + CENTER_BIAS_THRESHOLD:
        raise OverflowError("too much bias in height")
    if abs(center_x - aligned.shape[1] / 2) > half + CENTER_BIAS_THRESHOLD:
        raise OverflowError("too much bias in width")
    y_min = int(round(np.clip(center_y - half, 0, aligned.shape[0])))
    y_max = int(round(np.clip(center_y + half, 0, aligned.shape[0])))
    x_min = int(round(np.clip(center_x - half, 0, aligned.shape[1])))
    x_max = int(round(np.clip(center_x + half, 0, aligned.shape[1])))
    return np.copy(aligned[y_min:y_max, x_min:x_max])


_EVAL_TRANSFORM = nn.Sequential(
    torchvision.transforms.CenterCrop(CROP_SIZE),
    torchvision.transforms.Grayscale(),
    torchvision.transforms.Normalize(PIXEL_MEAN, PIXEL_STD),
)


def crop_mouth(video_path: PathLike, landmark_path: PathLike) -> torch.Tensor:
    """Decode one clip and cut auto-AVSR's 96x96 RGB mouth crop from every frame.

    Args:
        video_path: The clip's raw video (224x224 for LRS3).
        landmark_path: The clip's ``.pkl`` list of per-frame ``(68, 2)``
            landmarks (``None`` for frames with no detection), in the same
            pixel space as the video.

    Returns:
        A ``(T, 96, 96, 3)`` uint8 tensor. If the video and landmark frame
        counts differ, both are cut to the shorter one.

    Raises:
        ValueError: If no frame has landmarks, or the clip has fewer
            than 12 frames (auto-AVSR rejects those too).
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

    filled = _interpolate_landmarks(landmarks[:num_frames])
    if filled is None or len(filled) < MIN_FRAMES:
        message = f"{video_path}: cannot crop (no landmarks, or fewer than {MIN_FRAMES} frames)"
        logger.error(message)
        raise ValueError(message)

    stable_reference = np.load(MEAN_FACE_PATH)[list(STABLE_POINTS)]
    crops = []
    for t in range(num_frames):
        half_window = min(SMOOTHING_HALF_WINDOW, t, num_frames - 1 - t)
        smoothed = np.mean(filled[t - half_window:t + half_window + 1], axis=0)
        smoothed += filled[t].mean(axis=0) - smoothed.mean(axis=0)
        crops.append(_crop_frame(frames[t], smoothed, stable_reference))
    return torch.from_numpy(np.stack(crops))


def prepare_appearance_inputs(video_path: PathLike, landmark_path: PathLike) -> torch.Tensor:
    """Turn one clip into appearance-encoder input: mouth crop + the checkpoint's eval transform.

    Args:
        video_path: The clip's raw video.
        landmark_path: The clip's landmark ``.pkl``.

    Returns:
        A ``(T, 1, 88, 88)`` float tensor.
    """
    return crops_to_input(crop_mouth(video_path, landmark_path))


def crops_to_input(crops: torch.Tensor) -> torch.Tensor:
    """Apply the checkpoint's eval transform to mouth crops.

    Args:
        crops: ``(T, 96, 96, 3)`` uint8 tensor from ``crop_mouth``.

    Returns:
        A ``(T, 1, 88, 88)`` float tensor.
    """
    video = crops.permute(0, 3, 1, 2).float() / 255.0  # (T, 3, 96, 96)
    return _EVAL_TRANSFORM(video)


def pad_appearance_batch(samples: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-pad a list of ``prepare_appearance_inputs`` outputs into one batch.

    Args:
        samples: List of ``(T, 1, 88, 88)`` tensors.

    Returns:
        A tuple ``(video, lengths)``: ``(B, T_max, 1, 88, 88)`` and ``(B,)``
        long real frame counts.
    """
    lengths = torch.tensor([len(sample) for sample in samples], dtype=torch.long)
    padded = torch.zeros(len(samples), int(lengths.max()), *samples[0].shape[1:])
    for i, sample in enumerate(samples):
        padded[i, :len(sample)] = sample
    return padded, lengths


class AppearanceEncoder(BaseEncoder):
    """Frozen auto-AVSR visual encoder: 88x88 grayscale mouth crops in, 768-dim features at 25 frames/s out."""

    def __init__(self, checkpoint_path: PathLike) -> None:
        """Build the front-end + Conformer encoder and load the checkpoint's weights for them.

        Args:
            checkpoint_path: An auto-AVSR VSR checkpoint (raw state-dict
                ``.pth``, e.g. ``vsr_trlrs3vox2_base.pth`` from their model zoo).

        Raises:
            RuntimeError: If the checkpoint is missing any front-end /
                projection / encoder weight, or has unexpected ones.
        """
        super().__init__()
        if str(AUTO_AVSR_ROOT) not in sys.path:
            sys.path.insert(0, str(AUTO_AVSR_ROOT))
        from espnet.nets.pytorch_backend.encoder.conformer_encoder import ConformerEncoder
        from espnet.nets.pytorch_backend.frontend.resnet import video_resnet

        # Same modules and sizes as auto-AVSR's E2E(modality="video").
        self.frontend = video_resnet()
        self.proj_encoder = nn.Linear(512, APPEARANCE_DIM)
        self.encoder = ConformerEncoder(
            attention_dim=APPEARANCE_DIM,
            attention_heads=12,
            linear_units=3072,
            num_blocks=12,
            cnn_module_kernel=31,
        )

        state = torch.load(checkpoint_path, map_location="cpu")
        state = {k: v for k, v in state.items() if k.startswith(CHECKPOINT_PREFIXES)}
        self.load_state_dict(state, strict=True)
        self.freeze()
        logger.info("AppearanceEncoder: loaded %s, output_dim=%d", checkpoint_path, self.output_dim)

    @property
    def output_dim(self) -> int:
        """768: the Conformer encoder's width."""
        return APPEARANCE_DIM

    @property
    def frame_rate_hz(self) -> float:
        """One feature per video frame: 25 frames/s (the front-end keeps T)."""
        return VIDEO_FRAME_RATE_HZ

    def forward(self, video: torch.Tensor, lengths: torch.Tensor) -> EncoderOutput:
        """Encode a padded batch of mouth-crop clips.

        Args:
            video: ``(B, T, 1, 88, 88)`` from ``pad_appearance_batch``.
            lengths: ``(B,)`` real frame counts.

        Returns:
            ``EncoderOutput`` with features ``(B, T, 768)`` and a ``(B, T)`` mask.
        """
        mask = torch.arange(video.shape[1], device=video.device)[None, :] < lengths[:, None].to(video.device)
        with torch.set_grad_enabled(not self.frozen and torch.is_grad_enabled()):
            x = self.proj_encoder(self.frontend(video))
            features, _ = self.encoder(x, mask.unsqueeze(1))
        return EncoderOutput(features=features, mask=mask)
