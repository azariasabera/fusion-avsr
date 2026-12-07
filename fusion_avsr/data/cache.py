"""Feature cache for the frozen encoders: what gets stored, in which noise variants, and how to read it back.

The audio (wav2vec2) and appearance (auto-AVSR) encoders are frozen, so their
outputs are computed once (``scripts/build_cache.py``, on CPU) and read back
during training. Noise is the centre of the experiment, so every clip is
stored in several variants:

- audio: ``v0`` clean + noisy mixes (train/val: 3 per clip, spread evenly over
  3 seen noise categories x 6 SNRs; test: the full grid of 4 categories,
  including the held-out ``noise`` one, x 6 SNRs = 25 variants);
- appearance: ``v0`` clean + mildly corrupted mouth crops (train/val: 2 per
  clip; test: a fixed set of mild/strong blur and occlusion).

Training picks one audio and one appearance variant per clip per step.

Storage, per shard directory (~1000 clips):
  ``index.json``          one entry per clip: sample_id, transcript, T, frame
                          offset, and the metadata of every variant
  ``<field>.npy``         all clips' arrays concatenated along time, e.g.
                          ``audio.v2.npy`` (sum T, 1024) float16,
                          ``appearance.v0.npy`` (sum T, 768) float16
  ``DONE``                written last; a shard without it is incomplete
Every field is one row per video frame (25 per second), so one offset per
clip works for all fields. ``.npy`` files are opened memory-mapped, so a
reader touches only the clips it asks for.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Union

import cv2
import numpy as np
import pandas as pd

from fusion_avsr.data.noise_augmentation import DEFAULT_HELD_OUT_CATEGORY, NOISE_CATEGORIES, SNR_BUCKETS
from fusion_avsr.utils.logging import get_logger

logger = get_logger(__name__)

PathLike = Union[str, Path]

CACHE_VERSION = "1"
DEFAULT_SEED = 42
NOISY_SNRS_DB = tuple(b for b in SNR_BUCKETS if b != "clean")  # 20, 15, 10, 5, 0, -5
SEEN_CATEGORIES = tuple(c for c in NOISE_CATEGORIES if c != DEFAULT_HELD_OUT_CATEGORY)
APPEARANCE_KINDS = ("blur", "occlusion", "brightness")
# Test-time visual conditions: (kind, severity in [0, 1]).
TEST_APPEARANCE_VARIANTS = (("clean", 0.0), ("blur", 0.3), ("blur", 1.0), ("occlusion", 0.3), ("occlusion", 1.0))


def stable_seed(*parts: object) -> int:
    """A seed derived from ``parts`` that is the same on every machine and run (unlike ``hash()``)."""
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(digest[:8], 16)


def snr_class(snr_bucket: Union[str, int]) -> int:
    """Index of an SNR bucket: 0 = clean, 1 = 20 dB, ..., 6 = -5 dB (the reliability head's label)."""
    return SNR_BUCKETS.index(snr_bucket)


def split_train_val(
    manifest: pd.DataFrame, val_fraction: float, seed: int = DEFAULT_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split LRS3 trainval into train/val by video id (a video's clips never end up on both sides).

    Args:
        manifest: The LRS3 trainval manifest.
        val_fraction: Fraction of videos held out for validation.
        seed: Seed for choosing the validation videos.

    Returns:
        ``(train, val)`` manifests, each sorted by ``sample_id``.
    """
    video_ids = manifest["video_path"].map(lambda p: Path(p).parent.name)
    unique_videos = sorted(video_ids.unique())
    rng = random.Random(seed)
    val_videos = set(rng.sample(unique_videos, k=max(1, round(val_fraction * len(unique_videos)))))
    is_val = video_ids.isin(val_videos)
    train = manifest[~is_val].sort_values("sample_id").reset_index(drop=True)
    val = manifest[is_val].sort_values("sample_id").reset_index(drop=True)
    return train, val


def plan_audio_variants(split: str, clip_index: int, num_noisy: int, seed: int = DEFAULT_SEED) -> List[dict]:
    """The audio variants stored for one clip.

    Train/val: ``v0`` clean, then ``num_noisy`` (category, SNR) cells taken
    in turn from a fixed shuffled list of the 3 x 6 seen cells, so across
    clips every cell gets (almost) the same number of examples. Test: clean
    plus every (category, SNR) pair, held-out category included.

    Args:
        split: ``"train"``, ``"val"`` or ``"test"``.
        clip_index: The clip's position in its split (sorted by sample_id).
        num_noisy: Noisy variants per clip (ignored for test).
        seed: Base seed.

    Returns:
        A list of dicts ``{k, category, snr_db, snr_class}``; ``k`` is the
        variant id, ``category``/``snr_db`` are ``None`` for the clean one.
    """
    variants = [{"k": 0, "category": None, "snr_db": None, "snr_class": snr_class("clean")}]
    if split == "test":
        cells = [(c, s) for c in NOISE_CATEGORIES for s in NOISY_SNRS_DB]
    else:
        all_cells = [(c, s) for c in SEEN_CATEGORIES for s in NOISY_SNRS_DB]
        random.Random(stable_seed(seed, split, "audio_cells")).shuffle(all_cells)
        cells = [all_cells[(clip_index * num_noisy + j) % len(all_cells)] for j in range(num_noisy)]
    for k, (category, snr_db) in enumerate(cells, start=1):
        variants.append({"k": k, "category": category, "snr_db": snr_db, "snr_class": snr_class(snr_db)})
    return variants


def plan_appearance_variants(split: str, clip_index: int, num_corrupted: int, seed: int = DEFAULT_SEED) -> List[dict]:
    """The appearance variants stored for one clip.

    Train/val: ``v0`` clean, then ``num_corrupted`` corruptions whose kinds
    cycle through ``APPEARANCE_KINDS`` across clips, each with a random mild
    severity in [0, 0.5]. Test: the fixed ``TEST_APPEARANCE_VARIANTS``.

    Args:
        split: ``"train"``, ``"val"`` or ``"test"``.
        clip_index: The clip's position in its split.
        num_corrupted: Corrupted variants per clip (ignored for test).
        seed: Base seed.

    Returns:
        A list of dicts ``{k, kind, severity, seed}``.
    """
    if split == "test":
        pairs = list(TEST_APPEARANCE_VARIANTS)
    else:
        rng = random.Random(stable_seed(seed, split, clip_index, "appearance"))
        pairs = [("clean", 0.0)] + [
            (APPEARANCE_KINDS[(clip_index * num_corrupted + j) % len(APPEARANCE_KINDS)], round(rng.uniform(0.0, 0.5), 3))
            for j in range(num_corrupted)
        ]
    return [
        {"k": k, "kind": kind, "severity": severity, "seed": stable_seed(seed, split, clip_index, "appearance", k)}
        for k, (kind, severity) in enumerate(pairs)
    ]


def corrupt_crops(crops: np.ndarray, kind: str, severity: float, seed: int) -> np.ndarray:
    """Degrade a clip's mouth crops (same corruption on every frame).

    Args:
        crops: ``(T, 96, 96, 3)`` uint8 mouth crops.
        kind: ``"clean"``, ``"blur"`` (Gaussian, sigma 1..3 px),
            ``"occlusion"`` (a gray rectangle covering 10..35 % of the crop)
            or ``"brightness"`` (contrast x0.6..1.4, shift up to +-40 levels).
        severity: 0 = mildest, 1 = strongest setting of that kind.
        seed: Seed for the random parts (rectangle position, shift sign).

    Returns:
        A ``(T, 96, 96, 3)`` uint8 array.
    """
    if kind == "clean":
        return crops.copy()
    rng = np.random.default_rng(seed)
    if kind == "blur":
        sigma = 1.0 + 2.0 * severity
        return np.stack([cv2.GaussianBlur(frame, (0, 0), sigma) for frame in crops])
    if kind == "occlusion":
        _, height, width, _ = crops.shape
        area = (0.10 + 0.25 * severity) * height * width
        box_h = int(min(height, round(np.sqrt(area * rng.uniform(0.6, 1.6)))))
        box_w = int(min(width, round(area / box_h)))
        y0 = int(rng.integers(0, height - box_h + 1))
        x0 = int(rng.integers(0, width - box_w + 1))
        out = crops.copy()
        out[:, y0:y0 + box_h, x0:x0 + box_w] = 128
        return out
    if kind == "brightness":
        contrast = 1.0 + rng.choice([-1.0, 1.0]) * 0.4 * max(severity, 0.25)
        shift = rng.choice([-1.0, 1.0]) * 40.0 * max(severity, 0.25)
        return np.clip(crops.astype(np.float32) * contrast + shift, 0, 255).astype(np.uint8)
    raise ValueError(f"Unknown corruption kind {kind!r}")


def pool_to_video_rate(features: np.ndarray, num_frames: int) -> np.ndarray:
    """Average wav2vec2's 50 Hz frames in pairs (-> 25 Hz) and fit them to exactly ``num_frames`` video frames.

    wav2vec2's frame count is about twice the video's, give or take one or
    two, so after pooling the sequence is cut, or its last frame repeated,
    to match the video.

    Args:
        features: ``(T_50, D)`` wav2vec2 features.
        num_frames: The clip's number of video frames.

    Returns:
        A ``(num_frames, D)`` array.
    """
    if len(features) % 2:
        features = np.concatenate([features, features[-1:]], axis=0)
    pooled = features.reshape(-1, 2, features.shape[1]).mean(axis=1)
    if len(pooled) >= num_frames:
        return pooled[:num_frames]
    padding = np.repeat(pooled[-1:], num_frames - len(pooled), axis=0)
    return np.concatenate([pooled, padding], axis=0)


class ShardWriter:
    """Collects clips in memory, then writes one shard directory (fields as ``.npy``, ``index.json``, ``DONE``)."""

    def __init__(self, shard_dir: PathLike) -> None:
        """Args:
            shard_dir: Directory to write; created if needed.
        """
        self.shard_dir = Path(shard_dir)
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        self._fields: Dict[str, List[np.ndarray]] = {}
        self._clips: List[dict] = []
        self._num_frames = 0

    def add_clip(self, fields: Dict[str, np.ndarray], info: dict) -> None:
        """Add one clip.

        Args:
            fields: Field name -> array whose first axis is the clip's T
                (the same T for every field).
            info: JSON-serialisable per-clip metadata (sample_id,
                transcript, variant plans, ...). ``T`` and ``offset`` are
                added here.

        Raises:
            ValueError: If the fields disagree on T, or differ from the
                fields of earlier clips.
        """
        lengths = {len(array) for array in fields.values()}
        if len(lengths) != 1:
            raise ValueError(f"{info.get('sample_id')}: fields have different lengths {lengths}")
        if self._clips and set(fields) != set(self._fields):
            raise ValueError(f"{info.get('sample_id')}: fields {sorted(fields)} differ from earlier clips")
        num_frames = lengths.pop()
        for name, array in fields.items():
            self._fields.setdefault(name, []).append(array)
        self._clips.append({**info, "T": num_frames, "offset": self._num_frames})
        self._num_frames += num_frames

    def close(self, skipped: Sequence[dict] = ()) -> None:
        """Write every field, then ``index.json``, then ``DONE``.

        Args:
            skipped: Clips that could not be processed, ``{sample_id, reason}``.
        """
        for name, arrays in self._fields.items():
            np.save(self.shard_dir / f"{name}.npy", np.concatenate(arrays, axis=0))
        index = {"version": CACHE_VERSION, "fields": sorted(self._fields), "clips": self._clips, "skipped": list(skipped)}
        with open(self.shard_dir / "index.json", "w", encoding="utf-8") as f:
            json.dump(index, f)
        (self.shard_dir / "DONE").touch()
        logger.info("Wrote shard %s: %d clips, %d frames, %d skipped",
                    self.shard_dir, len(self._clips), self._num_frames, len(skipped))


class ShardReader:
    """Reads clips back from one finished shard directory (fields are memory-mapped)."""

    def __init__(self, shard_dir: PathLike) -> None:
        """Args:
            shard_dir: A directory written by ``ShardWriter``.

        Raises:
            FileNotFoundError: If the shard has no ``DONE`` marker.
            ValueError: If the shard was written by a different cache version.
        """
        self.shard_dir = Path(shard_dir)
        if not (self.shard_dir / "DONE").exists():
            raise FileNotFoundError(f"{self.shard_dir} is incomplete (no DONE marker)")
        with open(self.shard_dir / "index.json", encoding="utf-8") as f:
            index = json.load(f)
        if index["version"] != CACHE_VERSION:
            raise ValueError(f"{self.shard_dir}: cache version {index['version']}, code expects {CACHE_VERSION}")
        self.clips: List[dict] = index["clips"]
        self.fields: List[str] = index["fields"]
        self._arrays: Dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.clips)

    def get(self, i: int, fields: Sequence[str]) -> Dict[str, np.ndarray]:
        """Return clip ``i``'s arrays for the given fields, each ``(T, ...)``."""
        clip = self.clips[i]
        out = {}
        for name in fields:
            if name not in self._arrays:
                self._arrays[name] = np.load(self.shard_dir / f"{name}.npy", mmap_mode="r")
            out[name] = np.asarray(self._arrays[name][clip["offset"]:clip["offset"] + clip["T"]])
        return out
